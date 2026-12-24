# Analysis and Modeling of Radio-Frequency Interference for Space Communication Links

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rfi-space-link-simulator.streamlit.app/)

A Python simulation framework for quantifying Radio Frequency Interference (RFI) on satellite communication links, built on the ITU-R models for free-space loss (P.525) and earth-station side lobes (S.465).

> **Research Project** — Hamburg University of Technology (TUHH), WinSem 2025-26  
> **Author:** Utkarsh Maurya ([utkarsh.maurya@tuhh.de](mailto:utkarsh.maurya@tuhh.de))

---

## Introduction

The increasing density of satellite constellations and terrestrial wireless systems has elevated the risk of radio-frequency interference (RFI) to space communication links. The deployment of large Non-Geostationary Satellite Orbit (NGSO) constellations such as Starlink has intensified aggregate interference scenarios affecting a wide range of space communication services.

Existing RFI studies are often limited to individual frequency bands or specific system configurations. They do not offer a consistent basis for comparing how interference translates into link margin attenuation across multiple space communication bands. This project addresses this gap by developing a unified, ITU-R-aligned modeling framework applicable to the **S-, X-, Ku-, K-, and Ka-bands**, enabling direct comparison under identical interference assumptions.

These bands exhibit distinct physical characteristics: higher-frequency bands support larger bandwidths and higher data rates, while lower-frequency bands offer greater robustness against atmospheric attenuation, rain fading, and pointing errors. A unified framework therefore enables evaluation of how interference impacts systems with fundamentally different propagation and implementation trade-offs.

| Band | Frequency Range |
|------|----------------|
| S-band | 2 – 4 GHz |
| X-band | 8 – 12 GHz |
| Ku-band | 12 – 18 GHz |
| K-band | 18 – 27 GHz |
| Ka-band | 27 – 40 GHz |

---

## ITU-R Standards Implemented

| Standard | Purpose |
|----------|---------|
| **ITU-R P.525** | Free-space path loss |
| **ITU-R S.465** | Side-lobe envelope of the receiving ground antenna (defined for 2–31 GHz; extrapolated above) |

The main lobe is the usual parabola, `Gmax − 12 (θ/θ₃dB)²`. The model is free space only: no atmosphere, rain, terrain or clutter.

---

## Key Features

- **Multi-band analysis** across S (3 GHz), X (8.4 GHz), Ku (14 GHz), K (22 GHz), and Ka (32 GHz) bands
- **Frequency-sweep mode** for continuous SNR-loss evaluation within a band
- **Distance × Frequency heatmap** generation for two-dimensional vulnerability mapping
- **Interplanetary scenarios** — GEO (36 000 km), Moon (~384 400 km), and Mars (~56 million km)
- **Interferer position** — fixed at GEO, or at the same distance as the target
- **Statistical interference modeling** — log-normal samples with configurable duty cycle, plus a random pointing error of up to 30% of the half-power beamwidth in either direction; seeded, so results repeat
- **Metrics computed:**
  - Baseline and degraded SNR
  - Carrier-to-Interference ratio (C/I)
  - Equivalent Power Flux Density (EPFD)
  - Time-fraction exceedance probabilities (P > 1 dB, P > 3 dB)

---

## Key Results

### Baseline Link Performance

The baseline SNR remains nearly constant across the full 2–40 GHz frequency range. This occurs because the increase in antenna gain with frequency is balanced by the corresponding increase in free-space path loss, leaving the received carrier power approximately unchanged.

### Interference Sensitivity vs. Frequency

Across all three interference scenarios (weak, moderate, strong), SNR degradation **decreases as frequency increases**. The cause is antenna directivity: for a fixed dish, higher frequencies produce narrower beams, which suppress off-axis interference more.

SNR loss in dB, 1.2 m dish, interferer 0.5° off axis at GEO distance:

| Scenario | S (3 GHz) | X (8.4 GHz) | Ku (14 GHz) | K (22 GHz) | Ka (32 GHz) |
|----------|------|------|------|------|------|
| Weak | 0.44 | 0.39 | 0.29 | 0.16 | 0.05 |
| Moderate | 3.15 | 2.85 | 2.30 | 1.35 | 0.44 |
| Strong | 10.67 | 10.12 | 9.03 | 6.67 | 3.18 |

For this geometry the model has an exact equation, with `f` in GHz and `X` the interference-to-noise ratio for an interferer on the beam axis:

```
ΔSNR(f) = 10 · log10( 1 + 10^((X − 0.0098 f²) / 10) )
```

| Scenario | X (dB) |
|----------|------|
| Weak | −9.6 |
| Moderate | 0.4 |
| Strong | 10.4 |

### Distance-Dependent Behaviour

SNR loss is `10 log10(1 + I/N)`, so it depends on the interferer's distance, not on the link distance:
- **Interferer fixed at GEO:** the SNR loss is the same for GEO, Moon and Mars links. A longer link lowers the baseline SNR, not the loss.
- **Interferer as far away as the target** (used in the notebook's Moon and Mars plots): the loss falls quickly. Under strong interference it is at most 0.4 dB at the Moon's distance (~384 400 km), and negligible at Mars (~56 million km).

---

## Conclusions

1. **Interference sensitivity is shaped by antenna directivity.** For a fixed dish size and off-axis angle, higher-frequency systems are better protected because their beams are narrower.
2. **SNR degradation decreases smoothly with frequency**, following the exact equation above.
3. **Distance protects a link only if the interferer is far away too.** An interferer that stays near the Earth causes the same SNR loss whatever the link distance.
4. **The interference-to-noise ratio** (Iagg − N) is the key quantity governing SNR degradation.

These results follow from the model's assumptions (free space, one interferer, chosen power levels); they are not measurements.

---

## Corrections

The first version (up to 14 August 2026) contained errors. Its published numbers should not be used.

| What was wrong | Now |
|----------------|-----|
| The off-axis angle always included a margin away from the beam, which hid interference (Moderate at 14 GHz: 1.08 dB) | Nominal angle for single results (2.30 dB); random pointing error in either direction in the Monte Carlo, which also costs the wanted signal |
| The published curve `a · e^(−b·f)` had been fitted against the bar number in the plot, not the frequency | Exact equation in GHz |
| The antenna pattern was ITU-R S.1528, which describes satellite antennas, and it dipped to 74 dB below peak before jumping back to 30 dB | Main lobe joined to the ITU-R S.465 earth-station envelope |
| EPFD used path loss and absolute gain, so its formula and unit were wrong; the values were 1.3 dB too low | Spreading loss and gain relative to peak |
| "SNR loss in %" divided one dB value by another, and the notebook heatmap converted to per cent twice | Share of the linear SNR |
| Text said that a longer link reduces the loss, and that strong interference costs more than 1 dB at the Moon's distance | See *Distance-Dependent Behaviour* |
| ITU-R S.1325, SA.609 and SA.1157 were listed but not used | Removed from the list |
| Monte Carlo results changed on every run, and several interferers shared one averaged σ and duty cycle | Seeded; each interferer keeps its own |

---

## Project Structure

The workflow flows: **`Project_Equations.tex`** → **`rfi/equations_itu.py`** → **`rfi/scenario.py`** → **`notebooks/`**

```
rfi-space-link-simulator/
├── app.py                           # Streamlit app
├── Project_Equations.tex            # LaTeX source of all model equations
├── rfi/
│   ├── __init__.py                  # Package exports
│   ├── equations_itu.py             # ITU-R equation implementations
│   └── scenario.py                  # Scenario engine, band configs, sweep runner
├── notebooks/
│   └── RFI-FreqSweep Analysis.ipynb # Frequency-sweep analysis and plots
├── tests/
│   └── test_model.py                # Checks of the model
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/Utkarsh4518/rfi-space-link-simulator.git
cd rfi-space-link-simulator
pip install -r requirements.txt
```

---

## Usage

### Run the app, the tests and the notebook

```bash
streamlit run app.py
pip install pytest && python -m pytest tests
pip install jupyter && jupyter notebook notebooks/
```

### Run a single-band scenario

```python
from rfi.scenario import run_multi_entry_rfi_scenario, VICTIM_BANDS, INTERFERENCE_SCENARIOS

result = run_multi_entry_rfi_scenario(
    band_params=VICTIM_BANDS["Ka-band"],
    interferer_list=INTERFERENCE_SCENARIOS["Moderate"],
    time_sim_samples=5000,
)

print(f"Baseline SNR : {result['Baseline SNR (dB)']:.2f} dB")
print(f"SNR Loss      : {result['SNR Loss (dB)']:.2f} dB")
print(f"P(loss > 1 dB): {result['P(SNR Loss > 1 dB) (%)']:.1f}%")
```

### Run a frequency sweep

```python
from rfi.scenario import run_frequency_sweep_rfi_scenario, VICTIM_BANDS, INTERFERENCE_SCENARIOS, FREQUENCY_SWEEP_POINTS

result = run_frequency_sweep_rfi_scenario(
    base_params=VICTIM_BANDS["Ka-band"],
    interferer_list=INTERFERENCE_SCENARIOS["Strong"],
    freq_values_ghz=FREQUENCY_SWEEP_POINTS["Ka-band"],
)

print(result["SNR Loss (dB)"])
```

---

## Interference Scenarios

Three pre-configured scenarios model increasing threat levels:

| Parameter | Weak | Moderate | Strong |
|-----------|------|----------|--------|
| Interferer EIRP (dBW) | 10 | 20 | 30 |
| Separation distance (km) | 36 000 | 36 000 | 36 000 |
| Nominal off-axis angle (deg) | 0.5 | 0.5 | 0.5 |
| Log-normal std. dev. σ (dB) | 6 | 6 | 6 |
| Duty cycle | 1.0 | 1.0 | 1.0 |

---

## Equations Reference

All equations are formally documented in [`Project_Equations.tex`](Project_Equations.tex) with derivations and variable definitions. The LaTeX document covers:

1. Free-space path loss (P.525)
2. Received carrier power (link budget)
3. Off-axis antenna gain (main lobe and S.465)
4. Single-entry and aggregate interference
5. Thermal noise and SNR (baseline + degraded)
6. SNR loss due to RFI
7. Equivalent Power Flux Density (EPFD)



---

## References

1. L. Zhang et al., "Evaluating the influence of satellite systems on terrestrial networks: Analyzing S-band interference," ICSI, 2025.
2. A. Karaki et al., "Investigating Ku-band up-link interference from terrestrial microwaves on satellite reception," IEEE MENACOMM, 2025.
3. E. Polo et al., "Investigating NGSO constellation-induced interference on GSO system ground stations," ESA TTC, 2025.
4. A. Bouleux, "Interference induced by NGSO constellations on GSO systems," M.S. thesis, Politecnico di Milano, 2022.

---

## Author

**Utkarsh Maurya**  
Hamburg University of Technology (TUHH)  
Hamburg, Germany  
[utkarsh.maurya@tuhh.de](mailto:utkarsh.maurya@tuhh.de)
