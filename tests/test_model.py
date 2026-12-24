"""Checks of the model. Run from the repository root with:  python -m pytest tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rfi import equations_itu as eq
from rfi import scenario as sc

KU = sc.VICTIM_BANDS["Ku-band"]
MODERATE = sc.INTERFERENCE_SCENARIOS["Moderate"]
MOON_KM = 384400.0


def test_antenna_pattern_never_rises_and_never_jumps():
    for f_ghz in (2, 8, 14, 32, 40):
        for d_m in (0.3, 1.2, 2.0, 5.0):
            g_max, hpbw = sc._compute_antenna_params(f_ghz, d_m)
            g = eq.compute_off_axis_gain_db(g_max, np.linspace(0, 180, 180001), hpbw)
            step = np.diff(g)
            # S.465's two formulas differ by 0.03 dB where they meet, at 48 deg
            assert step.max() <= 0.031 and step.min() > -0.6, (f_ghz, d_m, step.min(), step.max())
            assert g[0] == g_max and g[-1] == -10


def test_antenna_side_lobes_follow_s465():
    g_max, hpbw = sc._compute_antenna_params(14, 1.2)
    assert np.isclose(eq.compute_off_axis_gain_db(g_max, 10.0, hpbw), 32 - 25 * np.log10(10.0))
    assert np.isclose(eq.compute_off_axis_gain_db(g_max, hpbw / 2, hpbw), g_max - 3)
    assert eq.compute_off_axis_gain_db(g_max, -3.0, hpbw) == eq.compute_off_axis_gain_db(g_max, 3.0, hpbw)


def test_epfd_from_first_principles():
    # 20 dBW at 36,000 km into the peak of the beam, 1 MHz: EIRP / (4 pi d^2)
    expected = 10 * np.log10(100.0 / (4 * np.pi * 3.6e7 ** 2))
    assert np.isclose(eq.compute_epfd_dbw_m2_mhz(20, 36000, 43, 43, 1.0), expected)
    assert np.isclose(eq.compute_epfd_dbw_m2_mhz(20, 36000, 33, 43, 10.0), expected - 20)


def test_epfd_agrees_with_received_power():
    # interference power = EPFD x effective area of the dish
    r = sc.run_multi_entry_rfi_scenario(KU, MODERATE, time_sim_samples=0)
    area = 10 * np.log10(0.65 * np.pi * 1.2 ** 2 / 4)
    assert np.isclose(r["EPFD (dBW/m2/MHz)"] + area, r["I_Aggregate (dBW)"], atol=0.01)


def test_loss_matches_closed_form():
    # loss = 10 log10(1 + I/N), and I/N falls as f^2 inside the main lobe
    k = 12 * (0.5 * 1.2 / (70 * 0.2998)) ** 2
    for name, x0 in (("Weak", -9.6), ("Moderate", 0.4), ("Strong", 10.4)):
        for f in (2.0, 8.0, 14.0, 26.0, 40.0):
            r = sc.run_multi_entry_rfi_scenario({**KU, "f_ghz": f}, sc.INTERFERENCE_SCENARIOS[name], time_sim_samples=0)
            assert np.isclose(r["SNR Loss (dB)"], 10 * np.log10(1 + 10 ** ((x0 - k * f ** 2) / 10)), atol=0.05)


def test_percent_is_a_share_of_the_linear_snr():
    r = sc.run_multi_entry_rfi_scenario({**KU, "d_km": MOON_KM}, MODERATE, time_sim_samples=0)
    assert 0 <= r["SNR Loss (%)"] <= 100
    assert np.isclose(1 - r["SNR Loss (%)"] / 100, 10 ** (-r["SNR Loss (dB)"] / 10))


def test_link_distance_matters_only_if_the_interferer_moves():
    def loss(d_km, mode):
        return sc.run_multi_entry_rfi_scenario({**KU, "d_km": d_km}, sc.place_interferers(MODERATE, d_km, mode),
                                               time_sim_samples=0)["SNR Loss (dB)"]
    assert np.isclose(loss(36000.0, "fixed"), loss(MOON_KM, "fixed"))
    assert loss(MOON_KM, "with_target") < 0.05 * loss(36000.0, "with_target")


def test_monte_carlo_repeats_and_pointing_is_two_sided():
    a = sc.run_multi_entry_rfi_scenario(KU, MODERATE, 20000)["SNR Loss Samples"]
    assert np.array_equal(a, sc.run_multi_entry_rfi_scenario(KU, MODERATE, 20000)["SNR Loss Samples"])
    assert not np.array_equal(a, sc.run_multi_entry_rfi_scenario(KU, MODERATE, 20000, seed=1)["SNR Loss Samples"])
    # no interferer: only the pointing loss is left, between 0 and 12 x 0.3^2 dB, mean one third of that
    p = sc.run_multi_entry_rfi_scenario(KU, [], 20000)["SNR Loss Samples"]
    assert p.min() >= 0 and p.max() <= 1.08 + 1e-9 and np.isclose(p.mean(), 0.36, atol=0.01)


def test_each_interferer_keeps_its_own_duty_cycle():
    quiet = {**MODERATE[0], "EIRP_int_dbw": 30.0, "sigma_db": 0.0, "duty_cycle": 0.0}
    steady = {**MODERATE[0], "sigma_db": 0.0}
    both = sc.run_multi_entry_rfi_scenario(KU, [steady, quiet], 2000)["SNR Loss Samples"]
    alone = sc.run_multi_entry_rfi_scenario(KU, [steady], 2000)["SNR Loss Samples"]
    assert np.allclose(np.sort(both), np.sort(alone), atol=1e-6)
