# Space Weather & Satellite Solar Array Telemetry Analytics

Complete, reproducible analytical pipeline and predictive modeling solution for the **Space Weather & Satellite Solar Array Telemetry Analytics** challenge (May 2024 CubeSat solar array telemetry + GOES/OMNI 5-minute space weather observations).

## Highlights
- **Data Audit & Causal Integration (`src/data_prep.py`):** Verified `1000×` mV/mA raw channel scaling, `P = V × I` physical consistency (`~1e-9 W`), purged `868` null-timestamp XLSX rows and `100%`-sentinel `E_8`/`E4_0` channels while preserving May 11 G5 storm extremes (`SYM_H = -497.0 nT`), and built a causal right-labeled 5-minute UTC grid (`7,776` rows).
- **Feature Engineering & Complexity (`src/features.py`):** Train-only FFT (`90.00 min` exact LEO orbit), `118` engineered features narrowed to `30` consensus features via Corr/VIF, Mutual Information, and LightGBM gain, with Big-$O$ and empirical ms/MB benchmarks.
- **Modeling & Statistical Validation (`src/models.py`, `src/evaluation.py`):** Strict chronological Train/Val/Test splits + 5-fold `TimeSeriesSplit` CV + May 10–13 G5 Storm OOD holdout. `MLP_Neural` leads quiet-test RMSE (`0.1844 W`, $R^2 = 0.9929$) but extrapolates OOD during the G5 storm (`0.8278 W`), whereas bounded trees (`XGBoost 0.2012 W`, `LightGBM 0.2073 W`) remain flight-safe. Validated via Diebold-Mariano HAC (`lag=18`) and 2,000× orbital block-bootstrap CIs.
- **Bonus Investigation (`src/bonus_space_weather.py`):** Exposed a naive 5-min eclipse-boundary confounding trap, controlled via `N = 432` complete orbits, checked Panel 1 vs. 2 symmetry, V/I/P consistency, and `924` BH-FDR lags (`0–48h`) → rigorous evidence-based null verdict (`+0.0029 W / +0.064%`, `p = 0.6636`).

## Repository Structure
- `notebooks/Space_Weather_Solar_Analytics.ipynb` — Full executed notebook (40 cells, all 9 figures embedded)
- `deliverables/Final_Presentation.pptx` — 14-slide aerospace/engineering presentation
- `deliverables/Technical_Decision_Log.md` — Structured 11-entry technical decision log (`D-01`–`D-11`)
- `deliverables/figures/` — 9 publication-grade 300 DPI figures (`fig01`–`fig09`)
- `src/` — Modular Python pipeline (`data_prep.py`, `features.py`, `models.py`, `evaluation.py`, `bonus_space_weather.py`, `build_notebook.py`, `build_presentation.py`, `plot_style.py`)
- `tests/test_pipeline.py` — Automated `pytest` verification suite (`7/7` passing)

## Reproduce Locally
```bash
uv sync
uv run python src/data_prep.py
uv run python src/features.py
uv run python src/models.py
uv run python src/evaluation.py
uv run python src/bonus_space_weather.py
uv run pytest -v
```
