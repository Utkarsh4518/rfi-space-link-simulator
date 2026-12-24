import numpy as np
from typing import Dict, Any, List

from rfi.equations_itu import (
    compute_thermal_noise_dbw,
    free_space_path_loss_db,
    compute_interference_power_dbw,
    compute_aggregate_interference_dbw,
    compute_carrier_to_interference_db,
    compute_snr_with_interference_db,
    compute_off_axis_gain_db,
    compute_epfd_dbw_m2_mhz,
    generate_log_normal_interference_samples_dbw,
    compute_time_fraction_exceeded,
)

# --------------------------------Constants--------------------------------

DEFAULT_BW_HZ = 1e6
DEFAULT_L_OTHER_DB = 0.0
DKM_GEO = 36000.0

# Pointing error is random in either direction, up to this fraction of the half-power beamwidth
MAX_POINTING_ERROR_HPBW = 0.3
DEFAULT_SEED = 0

# --------------------------------Common System--------------------------------

COMMON_SYSTEM = {
    "EIRP_dbw": 40.0,
    "T_sys_k": 300.0,
    "D_m": 1.2,
    "eta": 0.65,
    "BW_Hz": DEFAULT_BW_HZ,
}

# --------------------------------Antenna--------------------------------

def _compute_antenna_params(f_ghz: float, D_m: float, eta: float = 0.65):
    """
    Compute antenna gain (dB) and 3 dB beamwidth (degrees)
    from frequency, diameter and efficiency.
    """
    c = 2.998e8
    wavelength = c / (f_ghz * 1e9)

    G_lin = eta * (np.pi * D_m / wavelength) ** 2
    G_db = 10.0 * np.log10(G_lin)

    # Approximate 3 dB beamwidth (degrees)
    theta_3db = 70.0 * wavelength / D_m   #HPBW implementation

    return G_db, theta_3db

# --------------------------------Validation--------------------------------

def _validate_band_params(band_params: Dict[str, Any]) -> None:
    required = ("f_ghz", "d_km", "T_sys_k", "EIRP_dbw", "D_m")
    missing = [k for k in required if k not in band_params]
    if missing:
        raise ValueError(f"band_params missing required keys: {missing}")

def _validate_interferer(i_params: Dict[str, Any]) -> None:
    required = ("EIRP_int_dbw", "d_km", "theta_off_axis_deg")
    missing = [k for k in required if k not in i_params]
    if missing:
        raise ValueError(f"interferer_list entry missing required keys: {missing}")

# --------------------------------Core Scenario--------------------------------

def place_interferers(interferer_list, d_km, interferer_range="fixed"):
    """Interferers for a link of length d_km.

    "fixed":       each interferer stays at its own distance (GEO in the built-in scenarios).
    "with_target": each interferer sits at the same distance as the target.

    With "fixed", the SNR loss does not depend on the link distance: it is 10 log10(1 + I/N),
    and neither I nor N changes.
    """
    if interferer_range == "fixed":
        return [dict(i) for i in interferer_list]
    if interferer_range == "with_target":
        return [{**i, "d_km": d_km} for i in interferer_list]
    raise ValueError('interferer_range must be "fixed" or "with_target"')


def run_multi_entry_rfi_scenario(
    band_params: Dict[str, Any],
    interferer_list: List[Dict[str, Any]],
    time_sim_samples: int = 1000,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Core RFI scenario.

    The single-value results assume perfect pointing: the dish looks straight at the target, and
    each interferer arrives at its nominal off-axis angle.

    The Monte Carlo samples add two random effects:
    - each interferer's level varies log-normally with its own sigma and duty cycle;
    - the dish has a pointing error, uniform within +/- MAX_POINTING_ERROR_HPBW of the beamwidth,
      toward or away from the interferers. It changes the gain toward the interferers and also
      costs the wanted signal, so the sampled SNR loss includes the pointing loss.

    The same seed gives the same samples.
    """

    _validate_band_params(band_params)
    for ip in interferer_list:
        _validate_interferer(ip)

    f_ghz = band_params["f_ghz"]
    d_km = band_params["d_km"]
    BW_hz = band_params.get("BW_Hz", DEFAULT_BW_HZ)

    G_rx_db, theta_3db = _compute_antenna_params(f_ghz, band_params["D_m"], band_params.get("eta", 0.65))
    N_dbw = compute_thermal_noise_dbw(band_params["T_sys_k"], BW_hz)
    L_atm_db = 0.0  # free space only

    # Received carrier power
    C_dbw = (
        band_params["EIRP_dbw"]
        + G_rx_db
        - free_space_path_loss_db(f_ghz, d_km)
        - L_atm_db
        - DEFAULT_L_OTHER_DB
    )
    baseline_snr_db = C_dbw - N_dbw

    # ---------------- Interference, perfect pointing ----------------

    def interference_dbw(i_params, theta_deg):
        return compute_interference_power_dbw(
            eirp_int_dbw=i_params["EIRP_int_dbw"],
            l_fs_int_db=free_space_path_loss_db(f_ghz, i_params["d_km"]),
            l_atm_db=L_atm_db,
            g_rx_off_axis_db=compute_off_axis_gain_db(G_rx_db, theta_deg, theta_3db),
            l_misc_db=DEFAULT_L_OTHER_DB,
        )

    I_aggregate_dbw = compute_aggregate_interference_dbw(
        [interference_dbw(i, i["theta_off_axis_deg"]) for i in interferer_list]
    )
    epfd_db = compute_aggregate_interference_dbw([
        compute_epfd_dbw_m2_mhz(
            i["EIRP_int_dbw"],
            i["d_km"],
            compute_off_axis_gain_db(G_rx_db, i["theta_off_axis_deg"], theta_3db),
            G_rx_db,
            BW_hz / 1e6,
        )
        for i in interferer_list
    ])

    SNR_with_I_db = compute_snr_with_interference_db(C_dbw, N_dbw, I_aggregate_dbw)
    SNR_loss_db = baseline_snr_db - SNR_with_I_db

    # ---------------- Monte Carlo ----------------

    n = max(int(time_sim_samples), 0)
    rng = np.random.default_rng(seed)
    max_error_deg = MAX_POINTING_ERROR_HPBW * theta_3db
    error_deg = rng.uniform(-max_error_deg, max_error_deg, n)
    pointing_loss_db = 12.0 * (error_deg / theta_3db) ** 2

    i_lin = np.zeros(n)
    for i in interferer_list:
        samples_dbw = generate_log_normal_interference_samples_dbw(
            mean_dbw=interference_dbw(i, i["theta_off_axis_deg"] + error_deg),
            std_dev_db=i.get("sigma_db", 6.0),
            num_samples=n,
            duty_cycle=i.get("duty_cycle", 1.0),
            rng=rng,
        )
        i_lin += 10.0 ** (samples_dbw / 10.0)

    noise_lin = 10.0 ** (N_dbw / 10.0)
    snr_loss_samples_db = pointing_loss_db + 10.0 * np.log10(1.0 + i_lin / noise_lin)

    return {
        "Baseline SNR (dB)": baseline_snr_db,
        "I_Aggregate (dBW)": I_aggregate_dbw,
        "C/I_Aggregate (dB)": compute_carrier_to_interference_db(C_dbw, I_aggregate_dbw),
        "SNR with I_Agg (dB)": SNR_with_I_db,
        "SNR Loss (dB)": SNR_loss_db,
        # share of the (linear) signal-to-noise ratio lost to interference
        "SNR Loss (%)": (1.0 - 10.0 ** (-SNR_loss_db / 10.0)) * 100.0,
        "EPFD (dBW/m2/MHz)": epfd_db,
        "P(SNR Loss > 1 dB) (%)": compute_time_fraction_exceeded(snr_loss_samples_db, 1.0),
        "P(SNR Loss > 3 dB) (%)": compute_time_fraction_exceeded(snr_loss_samples_db, 3.0),
        "SNR Loss Samples": snr_loss_samples_db,
        "HPBW 3dB (deg)": theta_3db,
        "Max Pointing Error (deg)": max_error_deg,
        "Max Pointing Loss (dB)": 12.0 * MAX_POINTING_ERROR_HPBW ** 2,
    }

# --------------------------------Frequency Sweep--------------------------------

def run_frequency_sweep_rfi_scenario(
    base_params: Dict[str, Any],
    interferer_list: List[Dict[str, Any]],
    freq_values_ghz: np.ndarray,
):

    results = []

    for f in freq_values_ghz:
        params = base_params.copy()
        params["f_ghz"] = f

        res = run_multi_entry_rfi_scenario(params, interferer_list, time_sim_samples=0)
        results.append(res)

    return {
        "Baseline SNR (dB)": np.array([r["Baseline SNR (dB)"] for r in results]),
        "SNR Loss (dB)": np.array([r["SNR Loss (dB)"] for r in results]),
    }

# --------------------------------Heatmap--------------------------------

def run_distance_frequency_heatmap(
    base_params: Dict[str, Any],
    interferer_list: List[Dict[str, Any]],
    freq_grid: np.ndarray,
    distance_grid: np.ndarray,
    interferer_range: str = "fixed",
):
    """SNR loss in per cent (of the linear SNR), one row per distance. See place_interferers."""

    Z = np.zeros((len(distance_grid), len(freq_grid)))

    for i, d in enumerate(distance_grid):
        interferers = place_interferers(interferer_list, d, interferer_range)
        for j, f in enumerate(freq_grid):

            params = base_params.copy()
            params["f_ghz"] = f
            params["d_km"] = d

            res = run_multi_entry_rfi_scenario(params, interferers, time_sim_samples=0)

            Z[i, j] = res["SNR Loss (%)"]

    return Z

# --------------------------------Bands--------------------------------

VICTIM_BANDS = {
    "S-band": {"f_ghz": 3.0, "d_km": DKM_GEO, **COMMON_SYSTEM},
    "X-band": {"f_ghz": 8.4, "d_km": DKM_GEO, **COMMON_SYSTEM},
    "Ku-band": {"f_ghz": 14.0, "d_km": DKM_GEO, **COMMON_SYSTEM},
    "K-band": {"f_ghz": 22.0, "d_km": DKM_GEO, **COMMON_SYSTEM},
    "Ka-band": {"f_ghz": 32.0, "d_km": DKM_GEO, **COMMON_SYSTEM},
}

# --------------------------------Interference Scenarios--------------------------------


INTERFERENCE_SCENARIOS = {
    "Weak": [{
        "EIRP_int_dbw": 10.0,
        "d_km": DKM_GEO,
        "theta_off_axis_deg": 0.5,
        "sigma_db": 6.0,
        "duty_cycle": 1.0,
    }],
    "Moderate": [{
        "EIRP_int_dbw": 20.0,
        "d_km": DKM_GEO,
        "theta_off_axis_deg": 0.5,
        "sigma_db": 6.0,
        "duty_cycle": 1.0,
    }],
    "Strong": [{
        "EIRP_int_dbw": 30.0,
        "d_km": DKM_GEO,
        "theta_off_axis_deg": 0.5,
        "sigma_db": 6.0,
        "duty_cycle": 1.0,
    }],
}

# --------------------------------Frequency Points--------------------------------

FREQUENCY_SWEEP_POINTS = {
    "S-band": np.array([2.0, 4.0]),
    "X-band": np.array([8.0, 10.0]),
    "Ku-band": np.array([12.0, 14.0, 16.0]),
    "K-band": np.array([18.0, 20.0, 22.0, 24.0]),
    "Ka-band": np.array([26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0]),
}