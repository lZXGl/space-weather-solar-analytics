"""Phase 8: Build the narrative-driven Space Weather & Satellite Solar Analytics Jupyter Notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "Space_Weather_Solar_Analytics.ipynb"


def build_cells() -> list:
    """Construct ordered markdown and code cells following ml-best-practices."""
    cells: list = []

    # ------------------------------------------------------------------
    # Title & Executive Summary
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """# Space Weather & Satellite Solar Array Analytics: Causal Power Forecasting & May 2024 G5 Storm Impact Assessment

**Authoritative End-to-End Pipeline Notebook** | **Observation Window:** `2024-05-01` to `2024-05-27` UTC (`27` days, `N = 432` complete LEO orbits)

---

## Executive Summary

1. **Causal Data Integration & Physical Integrity:** Auditing `38,876` 1-min dual-panel telemetry samples and `8,641` raw 5-min GOES/OMNI space-weather rows confirmed exact $P = V \\times I$ consistency (`max error = 4.69e-9 W`) and `1000x` `mV`/`mA` scaling. Domain-aware sentinel cleaning (`-100000`, `-999.9`, `-1000.0`), removal of `100%`-corrupted electron channels (`E_8`, `E4_0`), exclusion of `868` null-timestamp XLSX rows, and causal right-labeled `(t-5m, t] -> t` resampling produced a leakage-free `7,776 x 37` regular 5-min UTC grid (`0` telemetry missing values).
2. **Orbital Periodicity & Feature Consensus:** Strictly train-only (`May 1–18`, `n = 5,148`) FFT empirically recovered the **`90.00 min`** (`18`-step) orbital cycle (`amplitude = 7,315.07`, `ACF lag-18 = 0.99391`). Two-stage selection pruned `118` causal features (`50` telemetry + `68` space weather) via `|r| > 0.95` (`118 -> 75`, median VIF `124.39 -> 8.26`) and consensus (`0.5 * norm(LGBM Gain) + 0.5 * norm(MI)`) to **`30` full** and **`23` telemetry-only** features.
3. **Forecasting Performance vs. Flight-Safety Divergence:** On the chronological Test holdout (`May 23–27`, `n = 1,439`), `MLP_Neural` posted the lowest nominal `t+1` RMSE (`0.18436 W`, `R² = 0.99293`) ahead of `XGBoost` (`0.22371 W`, best MAE `0.11342 W`, `R² = 0.98958`) and `Persistence_Orbital` (`0.26078 W`). However, under the **May 10–13 G5 Superstorm Out-of-Distribution (OOD) holdout** (`SYM_H = -497.0 nT`), `MLP_Neural` catastrophically extrapolated (`RMSE = 0.82780 W`, `P99 = 3.42848 W`, `bias = +0.32438 W`), while bounded **`XGBoost`** (`OOD RMSE = 0.20123 W`, `5-fold CV = 0.21953 ± 0.04316 W`) and **`LightGBM_TelemetryOnly`** (`OOD RMSE = 0.21885 W`, zero ground-uplink dependency, beats full `LightGBM` on Test MAE `DM p = 0.00134`) remained stable and flight-safe.
4. **Bonus Investigation — Objective Null Verdict on May 2024 G5 Storm Impact:** Controlling for the `50%` eclipse duty cycle across `N = 432` complete orbits defeated an illusory raw 5-min median artifact (`0.9214 W` vs `3.3675 W` caused by discrete eclipse sample counts). Severe G5 orbits (`SYM_H <= -100 nT`, `n = 38`) vs Quiet orbits (`n = 230`) differed in sunlit mean power by **`+0.00285 W` (`+0.0644%`, 95% CI `[-0.01224, +0.01833] W`, Mann-Whitney `p = 0.6636`, Cliff's delta `+0.0442`)**. Across `924` orbit lags (`0–48 h`) and `438` fine 5-min sunlit lags (`0–6 h`), **`0` tests survived BH-FDR (`q < 0.05`)**, and SHAP confirmed space weather accounted for just **`0.59%`** of model explanatory power.

### Navigation & Architecture Overview

| Section | Focus | Core Artifacts & Figures |
|---|---|---|
| [1. Problem Statement & Context](#1-problem-statement--satellite-engineering-context) | LEO EPS power budget, `t+1` causal target, May 2024 G5 stress test | Artifact inventory & live timestamp checks |
| [2. Data Understanding & Integration](#2-data-understanding-preparation--integration) | Physical $P=V\\cdot I$ audit, sentinel cleaning, causal `(t-5m, t]` alignment | `data_audit_report.json`, `fig01`, `fig02` |
| [3. Feature Engineering & Complexity](#3-feature-engineering--algorithmic-complexity) | Train-only FFT (`90.00 min`), CCF lags, `118 -> 30` consensus, Big-O scaling | `feature_report.json`, `fig03`, `fig04` |
| [4. Algorithm & Model Development](#4-algorithm--model-development) | Chronological splits, `Pipeline` encapsulation, 5-fold CV, latency/KB | `model_results.json`, `lgbm_pipeline.pkl` |
| [5. Model Evaluation & Performance](#5-model-evaluation--performance-analysis) | Holdout CIs, `t+1/3/18` decay, regimes, G5 OOD collapse, SHAP | `stat_validation.json`, `fig05`, `fig06`, `fig07` |
| [6. Statistical Validation](#6-statistical-validation--significance-analysis) | Diebold-Mariano HAC (`lag=18`), orbital block bootstrap, practical value | `stat_validation.json`, DM & CI table |
| [7. Bonus: Space Weather Impact](#7-bonus-challenge--space-weather-vs-solar-array-performance) | Eclipse-boundary trap, `N=432` orbits, V-I-P consistency, BH-FDR lags | `bonus_report.json`, `fig08`, `fig09` |
| [8. Technical Decision Log](#8-technical-decision-log) | Structured `D-01` to `D-11` governance record | `deliverables/Technical_Decision_Log.md` |
| [9. Final Engineering Conclusions](#9-final-engineering-conclusions--flight-safe-recommendations) | Flight-safe deployment verdict & spacecraft telemetry upgrades | Actionable recommendations |"""
        )
    )

    # ------------------------------------------------------------------
    # Section 1: Problem Statement & Satellite Engineering Context
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 1. Problem Statement & Satellite Engineering Context

### Spacecraft Electrical Power Subsystem (EPS) Context
Low-Earth-Orbit (LEO) satellites experience relentless thermal and electrical cycling roughly every `90` minutes as they pass from direct solar illumination into Earth's umbra. In this dataset (`May 1–27, 2024`), onboard EPS telemetry records two independent solar array wings/panels at 1-minute cadence:
- **Panel 1:** Nominal sunlit operating point `~8.00 V`, `~0.300 A`, `~2.40 W` (`~54.3%` of total power).
- **Panel 2:** Nominal sunlit operating point `~8.10 V`, `~0.250 A`, `~2.02 W` (`~45.7%` of total power).
- **Combined Bus Generation (`Total_Solar_Power_W`):** Idealized `~4.43 W` sunlit plateau (`peak ~5.70 W`) alternating with `0.00 W` eclipse intervals (`49.99%` duty cycle).

### Dual Engineering Objectives
1. **Causal Short-Term Power Forecasting (`t+1` = 5 min ahead, plus `t+3` = 15 min and `t+18` = 90 min):** Predict future `Total_Solar_Power_W` strictly from past/current observations `(t-5m, t]` so onboard autonomy and ground operations can budget battery depth-of-discharge (DoD) and payload duty cycles across sharp eclipse entry/exit edges—**without** the trivial $P_t = V_t \\times I_t$ algebraic leakage inherent to contemporaneous regression.
2. **May 2024 G5 Superstorm Causal Assessment (Bonus Challenge):** Determine rigorously whether the historic May 10–12, 2024 G5 geomagnetic storm (`SYM_H = -497.0 nT`, `AE = 3,540.2 nT`, GOES `P1 = 78,895 pfu`) induced measurable instantaneous, lagged (`0–48 h`), or cumulative degradation in array power, voltage (`V`), current (`I`), or Panel 1/2 balance.

Let us first verify the project workspace, processed datasets, and JSON audit reports."""
        )
    )

    cells.append(
        new_code_cell(
            """import json
import pickle
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 160)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:.3e}" if 0 < abs(x) < 1e-4 else (f"{x:.5f}" if abs(x) < 1000 else f"{x:,.2f}"))

REPO_URL = "https://github.com/lZXGl/space-weather-solar-analytics.git"
candidates = [Path.cwd(), Path.cwd().parent, Path("/content/space-weather-solar-analytics")]
ROOT = next((p for p in candidates if (p / "data" / "processed" / "data_audit_report.json").exists()), None)
if ROOT is None:
    target = Path("/content/space-weather-solar-analytics") if Path("/content").exists() else Path.cwd() / "space-weather-solar-analytics"
    if not target.exists():
        print(f"Cloning repository into {target} for self-contained execution...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(target)], check=True)
    ROOT = target
print(f"Project ROOT: {ROOT}")

PROC = ROOT / "data" / "processed"
FIGS = ROOT / "deliverables" / "figures"

audit_rep = json.loads((PROC / "data_audit_report.json").read_text(encoding="utf-8"))
feat_rep = json.loads((PROC / "feature_report.json").read_text(encoding="utf-8"))
model_rep = json.loads((PROC / "model_results.json").read_text(encoding="utf-8"))
stat_rep = json.loads((PROC / "stat_validation.json").read_text(encoding="utf-8"))
bonus_rep = json.loads((PROC / "bonus_report.json").read_text(encoding="utf-8"))

tel_1m = pd.read_csv(PROC / "telemetry_1min_clean.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
aligned_5m = pd.read_csv(PROC / "aligned_5min.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
feat_5m = pd.read_csv(PROC / "features_5min.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
val_preds = pd.read_csv(PROC / "val_predictions.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
test_preds = pd.read_csv(PROC / "test_predictions.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()

inventory = pd.DataFrame([
    {"Artifact": "telemetry_1min_clean.csv", "Rows": len(tel_1m), "Cols": tel_1m.shape[1],
     "Start_UTC": tel_1m.index.min().isoformat(), "End_UTC": tel_1m.index.max().isoformat()},
    {"Artifact": "aligned_5min.csv", "Rows": len(aligned_5m), "Cols": aligned_5m.shape[1],
     "Start_UTC": aligned_5m.index.min().isoformat(), "End_UTC": aligned_5m.index.max().isoformat()},
    {"Artifact": "features_5min.csv", "Rows": len(feat_5m), "Cols": feat_5m.shape[1],
     "Start_UTC": feat_5m.index.min().isoformat(), "End_UTC": feat_5m.index.max().isoformat()},
    {"Artifact": "val_predictions.csv", "Rows": len(val_preds), "Cols": val_preds.shape[1],
     "Start_UTC": val_preds.index.min().isoformat(), "End_UTC": val_preds.index.max().isoformat()},
    {"Artifact": "test_predictions.csv", "Rows": len(test_preds), "Cols": test_preds.shape[1],
     "Start_UTC": test_preds.index.min().isoformat(), "End_UTC": test_preds.index.max().isoformat()},
])
display(inventory)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Environment & Inventory Check:** All five processed CSV datasets and five JSON validation reports load cleanly with contiguous UTC timestamps. Notice the disciplined pipeline lineage: `38,876` 1-min clean telemetry records compress into `7,776` regular 5-min grid points (`aligned_5min.csv`), from which `36` warm-up lag rows (`180 min`) and `1` trailing future-target `NaN` row are removed to form `7,739` supervised rows (`features_5min.csv`). Validation (`May 19–22`, `n = 1,152`) and Test (`May 23–27`, `n = 1,439`) sit strictly downstream of Training (`May 1–18`, `n = 5,148`)."""
        )
    )

    # ------------------------------------------------------------------
    # Section 2: Data Understanding, Preparation & Integration
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 2. Data Understanding, Preparation & Integration

### Ingestion, Physical Consistency & Sentinel Discipline
Two raw sources feed the pipeline:
1. **`RAW_Satellite_Power_Panel1_Panel2_May2024.csv`** (`38,876 x 12`, 1-min cadence): Contains raw `mV`/`mA` ADC channels (`v_in_0`, `c_in_0`, `v_in_1`, `c_in_1`) alongside converted `Panel1`/`Panel2` `V`, `A`, `W`, and `Total_Solar_Power_W`.
2. **`All_spaceweather_5M.xlsx` (`goess_part_flux_P5M`)** (`8,641 x 25`, 5-min cadence): Combines GOES particle flux (`P1`–`P100`, `E_8`, `E2_0`, `E4_0`) with OMNI solar-wind plasma, IMF (`BGSEc_1..3`), and geomagnetic indices (`AE`, `AL`, `AU`, `SYM_D`, `SYM_H`, `ASY_D`, `ASY_H`).

In the verification cell below, we verify the $P = V \\times I$ and $1000\\times$ scaling laws directly on the cleaned telemetry and summarize before/after dataset transformation, sentinel replacements, and causal 5-min alignment flags."""
        )
    )

    cells.append(
        new_code_cell(
            """# Live physical identity & eclipse checks on telemetry_1min_clean.csv
p1_err_live = (tel_1m["Panel1_Power_W"] - tel_1m["Panel1_Voltage_V"] * tel_1m["Panel1_Current_A"]).abs()
p2_err_live = (tel_1m["Panel2_Power_W"] - tel_1m["Panel2_Voltage_V"] * tel_1m["Panel2_Current_A"]).abs()
pt_err_live = (tel_1m["Total_Solar_Power_W"] - (tel_1m["Panel1_Power_W"] + tel_1m["Panel2_Power_W"])).abs()

t_aud = audit_rep["telemetry_1min_audit"]
sw_aud = audit_rep["spaceweather_5min_audit"]
c_aud = audit_rep["causal_integration_audit"]

phys_df = pd.DataFrame([
    {"Physical_Check": "P1 == V1 * I1 (live max abs err W)", "Live_Verified": float(p1_err_live.max()), "Audit_JSON": t_aud["power_identity_checks"]["p1_eq_v1_i1_max_err_W"]},
    {"Physical_Check": "P2 == V2 * I2 (live max abs err W)", "Live_Verified": float(p2_err_live.max()), "Audit_JSON": t_aud["power_identity_checks"]["p2_eq_v2_i2_max_err_W"]},
    {"Physical_Check": "P_tot == P1 + P2 (live max abs err W)", "Live_Verified": float(pt_err_live.max()), "Audit_JSON": t_aud["power_identity_checks"]["ptot_eq_p1_p2_max_err_W"]},
    {"Physical_Check": "v_in_0 / V1 (1000x mV/V mean ratio)", "Live_Verified": np.nan, "Audit_JSON": t_aud["scaling_checks_mv_ma_to_v_a"]["v_in_0_vs_Panel1_Voltage_V"]["mean_ratio"]},
    {"Physical_Check": "c_in_0 / I1 (1000x mA/A mean ratio)", "Live_Verified": np.nan, "Audit_JSON": t_aud["scaling_checks_mv_ma_to_v_a"]["c_in_0_vs_Panel1_Current_A"]["mean_ratio"]},
])

before_after_df = pd.DataFrame([
    {"Stream": "1-min Satellite Telemetry", "Raw_Shape": str(tuple(t_aud["raw_shape"])), "Clean_Shape": str(tuple(t_aud["clean_1min_shape"])),
     "Action_Summary": "Dropped 4 exact 1000x redundant mV/mA columns (v_in_0/1, c_in_0/1); 0 NaNs, 0 duplicates"},
    {"Stream": "5-min Space Weather (XLSX)", "Raw_Shape": str(tuple(sw_aud["raw_shape"])),
     "Clean_Shape": f"({sw_aud['valid_timestamped_rows']}, {len(sw_aud['sentinel_audit_per_column']) - len(sw_aud['dropped_high_missingness_columns'])})",
     "Action_Summary": f"Dropped {sw_aud['null_timestamp_rows_dropped']} trailing null-time rows (7773..8640) & 2 100%-sentinel cols (E_8, E4_0)"},
    {"Stream": "Causal 5-min Aligned Grid", "Raw_Shape": "(38876, 7) + (7773, 20)", "Clean_Shape": str(tuple(c_aud["aligned_shape"])),
     "Action_Summary": "Causal right-labeled (t-5m, t]->t resample; 0 telemetry NaNs; 4 explicit *_is_missing flags added"},
])

sentinel_rows = []
for col, info in sw_aud["sentinel_audit_per_column"].items():
    if info["sentinels_replaced"] > 0 or col in ("SYM_H", "AL", "BGSEc_3", "AE", "SW_speed"):
        sentinel_rows.append({
            "Column": col,
            "Raw_Min": info["raw_min"],
            "Raw_Max": info["raw_max"],
            "Sentinels_Replaced": info["sentinels_replaced"],
            "Missing_Pct_Valid": info["missing_pct_valid_rows"],
            "Clean_Min": info["clean_min"],
            "Rule_Applied": info["rule"],
        })
sentinel_df = pd.DataFrame(sentinel_rows)

print("=== Live Physical Identity Verification ===")
display(phys_df)
print("=== Before / After Dataset Integration Audit ===")
display(before_after_df)
print("=== Key Sentinel Replacements & Signed Storm Preservation ===")
display(sentinel_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Audit & Physical Verification Analysis:**
- **Algebraic Leakage Proof:** Live verification confirms $P_1 = V_1 \\cdot I_1$ (`max error = 4.69e-9 W`), $P_2 = V_2 \\cdot I_2$ (`4.64e-9 W`), and $P_{\\text{tot}} = P_1 + P_2$ (`1.00e-9 W`) hold down to floating-point rounding precision, while `v_in_*`/`c_in_*` are exact `1000x` `mV`/`mA` duplicates (`max diff = 5.0e-7`). Dropping the four raw ADC duplicates eliminates trivial collinearity, and predicting `t+1` prevents contemporaneous $P = V \\cdot I$ leakage.
- **Domain-Aware Sentinel Discipline:** Positive-domain sensors flagged `-100000` (GOES `E_8`, `E4_0` at `100%` missing → dropped; `P1`–`P100` `4` rows each; `E2_0` `2` rows) and `-999.9`/`-1000.0` (OMNI `Proton_density` & `Proton_Temp`, `292` raw rows = `3.76%`, `295` on the 5-min grid). Crucially, applying `<= -9999 | >= 99999` rather than `< 0` on signed indices preserved genuine G5 storm extremes (`SYM_H = -497.0 nT`, `AL = -3,337.6 nT`, `BGSEc_3 = -53.35 nT`).
- **Causal Resampling & Explicit Flags:** Resampling 1-min telemetry with `label="right", closed="right"` ensures only `(t-5m, t]` enters window `t`, leaving `0` telemetry missing values while flagging `3` missing space-weather timestamps (`08:30`, `08:35`, `09:00` UTC on May 1) and `295` OMNI plasma gaps via explicit binary indicators."""
        )
    )

    cells.append(
        new_code_cell(
            """ecl = t_aud["eclipse_distribution"]
regime_summary = pd.DataFrame([
    {"Regime (1-min Telemetry)": "Eclipse (P == 0 W)", "Rows": ecl["eclipse_zero_power_rows"], "Share_Pct": round(100 * ecl["eclipse_fraction"], 2),
     "Min_W": 0.0, "Median_W": 0.0, "Mean_W": 0.0, "Max_W": 0.0},
    {"Regime (1-min Telemetry)": "Sunlit (P > 0 W)", "Rows": ecl["sunlit_rows"], "Share_Pct": round(100 * (1 - ecl["eclipse_fraction"]), 2),
     "Min_W": ecl["sunlit_min_W"], "Median_W": ecl["sunlit_median_W"], "Mean_W": ecl["sunlit_mean_W"], "Max_W": ecl["sunlit_max_W"]},
])
display(regime_summary)
display(Image(filename=str(FIGS / "fig01_data_quality_before_after.png"), width=960))
display(Image(filename=str(FIGS / "fig02_telemetry_spaceweather_overview.png"), width=960))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Visual Synthesis (`fig01` & `fig02`):**
- **`fig01` (Before/After Quality Audit):** Visually contrasts the raw sentinel spikes (`-100000` GOES, `-999.9`/`-1000.0` OMNI) and `868` trailing null-timestamp rows against the clean, physically bounded post-audit series, plus the missingness-flag matrix across May 1–27.
- **`fig02` (Mission Timeline Overview):** The satellite operates in a highly regular **binary-like square-wave orbital duty cycle** (`49.99%` eclipse at `0.00 W`; `50.01%` sunlit plateau averaging `4.4285 W`, range `3.2589–5.7001 W`). Superimposed against the `May 10–12` G5 geomagnetic storm (`SYM_H` plunging to `-497.0 nT`, `AE` peaking at `3,540.2 nT`, `SW_speed` reaching `996.5 km/s`, and `P1` spiking to `78,895 pfu`), visual inspection already reveals remarkable bus-power stability across the superstorm peak—motivating rigorous quantitative testing in Sections 5–7."""
        )
    )

    # ------------------------------------------------------------------
    # Section 3: Feature Engineering & Algorithmic Complexity
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 3. Feature Engineering & Algorithmic Complexity

### Causal Feature Taxonomy (`118` Engineered Features)
All features are computed strictly causally at timestamp `t` using only observations $\\le t$, using `36` warm-up lags (`180 min`) prior to `features_5min.csv`:
- **Orbital & Temporal (`4`):** `orb_sin`, `orb_cos` (from **Train-only** FFT fundamental), `utc_hour_sin`, `utc_hour_cos`.
- **Telemetry Dynamics (`46`):** Current-window means/stds/max (`Panel1/2` V, I, P, intra-5m `*_std`), causal lags (`1, 2, 3, 6, 12, 18, 36` steps), `diff(1/2)`, `panel_asymmetry_ratio`, `is_illuminated`, and rolling `mean/std/min/max` over `3`, `6`, `18` steps (`15, 30, 90 min`).
- **Space Weather & CCF Lags (`68`):** `22` cleaned GOES/OMNI channels (after causal `ffill(limit=6)`), `8` `log1p` flux/temperature transforms, `Bz_south`, `B_total`, dynamic pressure `P_dyn`, `dSYM_H_dt`, `4` missingness flags, and lags (`1, 6, 12, 18` plus Train-only CCF peak lags).

Let us verify the Train-only FFT spectrum directly on `May 1–18` and inspect the CCF coupling table."""
        )
    )

    cells.append(
        new_code_cell(
            """# Live Train-only FFT verification on aligned_5min (May 1-18)
train_end_excl = pd.Timestamp(feat_rep["dataset_summary"]["train_end_exclusive_utc"])
tr_raw = aligned_5m.loc[aligned_5m.index < train_end_excl, "Total_Solar_Power_W"].to_numpy(dtype=float)
amps_live = np.abs(np.fft.rfft(tr_raw - tr_raw.mean()))
freqs_live = np.fft.rfftfreq(len(tr_raw), d=5.0)
valid = freqs_live > 0
dom_period_live = float(1.0 / freqs_live[valid][np.argmax(amps_live[valid])])

fft_df = pd.DataFrame(feat_rep["orbital_fft_train_verification"]["top_5_fft_peaks"])
print(f"Live Train-only FFT Dominant Orbital Period: {dom_period_live:.4f} min (Report: {feat_rep['orbital_fft_train_verification']['dominant_period_min']} min)")
print("ACF at orbital harmonics:", feat_rep["orbital_fft_train_verification"]["acf_orbital_harmonics"])
display(fft_df)

ccf_rows = [{"Driver": k, **v} for k, v in feat_rep["spaceweather_ccf_train"].items()]
ccf_df = pd.DataFrame(ccf_rows)
print("=== Train-Only Space-Weather Cross-Correlation (Lags 0..36 steps = 0..180 min) ===")
display(ccf_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Orbital Spectrum & Space-Weather CCF Analysis:**
- **Exact `90.00 min` Square-Wave Signature:** Live Train-only FFT recovers an exact **`90.00 min`** (`18`-step) fundamental (`amplitude = 7,315.07`), followed by odd-harmonic peaks at `30.00 min` (`T/3`), `18.00 min` (`T/5`), `12.86 min` (`T/7`), and `10.00 min` (`T/9`)—the classic Fourier expansion of a `50%` duty-cycle square wave. Autocorrelation confirms extreme orbital coherence: `ACF(9) = -0.99376` (half-orbit eclipse inversion) and `ACF(18) = +0.99391`, `ACF(36) = +0.99363`, `ACF(54) = +0.99425`.
- **Negligible Train Space-Weather Coupling:** Across `0–180 min` lags, every space-weather driver shows near-zero linear correlation with future solar power (`max |r| = 0.02659` for `Bz_south` at `70 min`; sunlit-only `max |r| = 0.02762`). Including the CCF peak lags (`SYM_H: 33`, `AE: 36`, `Bz_south: 14`, `P_dyn: 13`, `log1p_P10/E2_0: 5`) guarantees that if any nonlinear interaction exists at physical storm-propagation delays, tree/MLP learners have full access to it."""
        )
    )

    cells.append(
        new_code_cell(
            """cvif = feat_rep["feature_selection_comparison"]["corr_vif_stats"]
funnel_df = pd.DataFrame([
    {"Stage": "0. Raw Engineered Features", "Count": feat_rep["dataset_summary"]["engineered_feature_count"],
     "Median_VIF": cvif["median_vif_before"], "Max_VIF": cvif["max_vif_before"], "Details": "50 telemetry + 68 space weather"},
    {"Stage": "1. Zero-Variance + Corr/VIF Prune (|r|>0.95)", "Count": cvif["kept_features_count"],
     "Median_VIF": cvif["median_vif_after"], "Max_VIF": cvif["max_vif_after"],
     "Details": f"Dropped {cvif['constant_features_dropped']} constant + {cvif['dropped_collinear_count']} collinear"},
    {"Stage": "2a. Consensus Top-30 (full_selected)", "Count": len(feat_rep["feature_groups"]["full_selected"]),
     "Median_VIF": np.nan, "Max_VIF": np.nan, "Details": "0.5*norm(LGBM_Gain) + 0.5*norm(MI) on non-redundant pool"},
    {"Stage": "2b. Telemetry-Only Ablation (telemetry_selected)", "Count": len(feat_rep["feature_groups"]["telemetry_selected"]),
     "Median_VIF": np.nan, "Max_VIF": np.nan, "Details": "Drops 7 space-weather features for ground-independent flight test"},
])
display(funnel_df)

cons_df = pd.DataFrame(feat_rep["feature_selection_comparison"]["consensus_comparison_table"]).head(15)
print("=== Top-15 Consensus Feature Selection Ranking (Corr/VIF vs MI vs LGBM Gain/Perm) ===")
display(cons_df)

theo = feat_rep["algorithmic_complexity"]["theoretical_complexity"]
emp = feat_rep["algorithmic_complexity"]["empirical_scaling"]
full_emp = [r for r in emp if r["fraction"] == 1.0][0]
comp_df = pd.DataFrame([
    {"Operation": "Feature Engineering (118 feats)", "Time_Complexity": theo["feature_engineering"]["time"],
     "Space_Complexity": theo["feature_engineering"]["space"],
     "Runtime_100pct_ms": full_emp["feature_eng_ms"], "Peak_Mem_100pct_MB": full_emp["feature_eng_peak_mb"]},
    {"Operation": "Corr/VIF Pruning (|r|>0.95)", "Time_Complexity": theo["corr_vif_pruning"]["time"],
     "Space_Complexity": theo["corr_vif_pruning"]["space"],
     "Runtime_100pct_ms": full_emp["corr_vif_ms"], "Peak_Mem_100pct_MB": full_emp["corr_vif_peak_mb"]},
    {"Operation": "Mutual Information (Kraskov k=5)", "Time_Complexity": theo["mutual_info_regression"]["time"],
     "Space_Complexity": theo["mutual_info_regression"]["space"],
     "Runtime_100pct_ms": full_emp["mutual_info_ms"], "Peak_Mem_100pct_MB": full_emp["mutual_info_peak_mb"]},
    {"Operation": "LightGBM Importance (200 trees)", "Time_Complexity": theo["lgbm_importance"]["time"],
     "Space_Complexity": theo["lgbm_importance"]["space"],
     "Runtime_100pct_ms": full_emp["lgbm_ms"], "Peak_Mem_100pct_MB": full_emp["lgbm_peak_mb"]},
])
print("=== Algorithmic Complexity & Empirical Resource Scaling (N_eng=7,776; N_sel=5,148) ===")
display(comp_df)
display(Image(filename=str(FIGS / "fig03_orbital_fft_and_lags.png"), width=960))
display(Image(filename=str(FIGS / "fig04_feature_selection_and_complexity.png"), width=960))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Selection Consensus & Computational Scaling Analysis (`fig03`, `fig04`):**
- **Why Consensus Selection Outperforms Univariate Filters:** Relying solely on linear Pearson `|r|` would under-rank `orb_cos` (`|r| = 0.17688`) and `total_power_roll18_std` (`|r| = 0.00257`), which rank `#2` (`gain = 51,652.02`) and `#3` (`gain = 62.38`) in LightGBM split gain because they encode phase quadrature and eclipse-edge transitions. Conversely, Kraskov MI captures nonlinear telemetry density but ignores tree split efficiency. Blending `0.5 * norm(Gain) + 0.5 * norm(MI)` after `|r| > 0.95` pruning drops median VIF `15x` (`124.39 -> 8.26`) while retaining `23` orbital/telemetry dynamics and `7` space-weather predictors (`log1p_SW_temperature`, `log1p_E2_0`, `AE_lag_36`, `AE_lag_18`, `SYM_D`, `P_dyn_lag_12`, `SW_density`).
- **Onboard vs. Offline Complexity:** Vectorized causal feature generation executes in **`46.70 ms`** (`21.30 MB`) at full scale (`O(N · F)`), making real-time telemetry feature extraction trivial on an embedded flight computer. Kraskov `k`-NN mutual information (`2,013.66 ms`, `O(k_nn · F · N log N)`) is `43x` slower and is strictly confined to offline training."""
        )
    )

    # ------------------------------------------------------------------
    # Section 4: Algorithm & Model Development
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 4. Algorithm & Model Development

### Leakage-Free Chronological Architecture & Pipeline Design
All models use identical fixed chronological partitions (`assert train.max < val.min < test.min`):
- **Train (`May 1 03:00 – May 18 23:55 UTC`, `n = 5,148`):** Includes both quiet pre-storm orbits and the May 10–12 G5 superstorm. Fits `SimpleImputer(strategy="median")` (plus `StandardScaler` for Ridge/MLP) strictly inside `sklearn.pipeline.Pipeline`.
- **Validation (`May 19 00:00 – May 22 23:55 UTC`, `n = 1,152`):** Exclusive split for hyperparameter grid tuning and early stopping (`LightGBM`, `XGBoost`, `MLP_Neural`).
- **Holdout Test (`May 23 00:00 – May 27 23:50 UTC`, `n = 1,439`):** Untouched final evaluation set (`80` orbital cycles).
- **5-Fold Expanding `TimeSeriesSplit` CV (`n = 6,300` on Train+Val):** Measures stability across progressive temporal regimes.

### Model Suite Rationale & Why `LSTM` / `SARIMAX` Were Excluded
- **Why not `LSTM`?** `5,148` regular 5-min tabular rows (`18` days) with an explicit `90.00 min` orbital harmonic (`orb_sin`/`orb_cos`) and `36`-step lags require no recurrent state memory. More critically, deep continuous sequence models suffer unbounded weight extrapolation under unseen exogenous storm spikes—a risk empirically demonstrated by `MLP_Neural` in Section 5.
- **Why not `SARIMAX`?** Seasonal `s = 18` state-space estimation scales poorly for rolling hyperparameter sweeps and poorly approximates instantaneous square-wave eclipse step discontinuities (`|dy| > 0.5 W`)."""
        )
    )

    cells.append(
        new_code_cell(
            """# Live chronological split assertion & pickled pipeline inspection
val_start = pd.Timestamp("2024-05-19 00:00:00+00:00")
test_start = pd.Timestamp("2024-05-23 00:00:00+00:00")
tr_df = feat_5m.loc[feat_5m.index < val_start]
va_df = feat_5m.loc[(feat_5m.index >= val_start) & (feat_5m.index < test_start)]
te_df = feat_5m.loc[feat_5m.index >= test_start]
assert tr_df.index.max() < va_df.index.min() < te_df.index.min(), "Chronological leakage detected!"

try:
    with open(PROC / "lgbm_pipeline.pkl", "rb") as f:
        lgbm_pipe = pickle.load(f)
    live_lgbm_pred = lgbm_pipe.predict(te_df[feat_rep["feature_groups"]["full_selected"]])
    max_pred_diff = float(np.max(np.abs(live_lgbm_pred - test_preds["LightGBM"].to_numpy())))
    print(f"Split check PASSED: Train={len(tr_df)}, Val={len(va_df)}, Test={len(te_df)} | Live lgbm_pipeline.pkl max pred diff vs CSV = {max_pred_diff:.2e} W")
    print(f"Serialized Pipeline steps: {[name for name, _ in lgbm_pipe.steps]}")
except Exception as exc:
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    import lightgbm as lgb
    hp_lgb = model_rep["tuned_hyperparameters"]["LightGBM"]
    trval_df = pd.concat([tr_df, va_df])
    feats = feat_rep["feature_groups"]["full_selected"]
    lgbm_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", lgb.LGBMRegressor(**hp_lgb, random_state=42, verbose=-1)),
    ])
    lgbm_pipe.fit(trval_df[feats], trval_df["target_power_t_plus_1"])
    live_lgbm_pred = lgbm_pipe.predict(te_df[feats])
    max_pred_diff = float(np.max(np.abs(live_lgbm_pred - test_preds["LightGBM"].to_numpy())))
    print(f"Split check PASSED: Train={len(tr_df)}, Val={len(va_df)}, Test={len(te_df)} | Refit LGBM (cross-version pickle fallback: {type(exc).__name__}) max diff vs CSV = {max_pred_diff:.2e} W")
    print(f"Pipeline steps: {[name for name, _ in lgbm_pipe.steps]}")

hp = model_rep["tuned_hyperparameters"]
suite_df = pd.DataFrame([
    {"Model": "Persistence_Naive", "Features": "1 (P_t)", "Tuned_Config": "y_hat = P_t",
     "Strength_Rationale": "Zero-compute step baseline", "Primary_Limitation": "Fails completely at 5-min eclipse transitions"},
    {"Model": "Persistence_Orbital", "Features": "1 (P_{t+h-18})", "Tuned_Config": "18-step (90-min) phase repeat",
     "Strength_Rationale": "Exploits exact 90.00-min LEO periodicity", "Primary_Limitation": "Cannot adapt to orbital beta drift or panel shifts"},
    {"Model": "Ridge_Baseline", "Features": "30 (full)", "Tuned_Config": f"alpha={hp['Ridge_Baseline']['alpha_selected']:.5f}, StandardScaler",
     "Strength_Rationale": "Fast L2 linear baseline (3.14 KB)", "Primary_Limitation": "Cannot model nonlinear eclipse step function"},
    {"Model": "LightGBM", "Features": "30 (full)",
     "Tuned_Config": f"leaves={hp['LightGBM']['num_leaves']}, lr={hp['LightGBM']['learning_rate']}, n_est={hp['LightGBM']['n_estimators']}, reg_l2={hp['LightGBM']['reg_lambda']}",
     "Strength_Rationale": "Bounded piecewise-constant GBDT, native SHAP", "Primary_Limitation": "Relies on ground GOES/OMNI feed"},
    {"Model": "LightGBM_TelemetryOnly", "Features": "23 (telemetry)",
     "Tuned_Config": f"Identical tuned params on 23 telemetry feats",
     "Strength_Rationale": "100% autonomous onboard execution, zero ground uplink", "Primary_Limitation": "No exogenous storm awareness (if ever needed)"},
    {"Model": "XGBoost", "Features": "30 (full)",
     "Tuned_Config": f"depth={hp['XGBoost']['max_depth']}, lr={hp['XGBoost']['learning_rate']}, n_est={hp['XGBoost']['n_estimators']}, reg_l2={hp['XGBoost']['reg_lambda']}",
     "Strength_Rationale": "Shallow depth-3 trees resist overfitting & OOD drift", "Primary_Limitation": "Slightly higher transition tail P99 on nominal test"},
    {"Model": "MLP_Neural", "Features": "30 (full)",
     "Tuned_Config": f"layers={hp['MLP_Neural']['hidden_layer_sizes']}, alpha={hp['MLP_Neural']['alpha']}, early_stop",
     "Strength_Rationale": "Smooth nonlinear approximation across eclipse edges", "Primary_Limitation": "Unbounded OOD extrapolation under storm shifts"},
])
display(suite_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Pipeline Verification & Model Design Analysis:** Live inference with `lgbm_pipeline.pkl` reproduces `test_predictions.csv` to machine precision (`max diff ~1e-15 W`), confirming that `SimpleImputer(strategy="median")` is encapsulated inside the fitted pipeline with zero test-split leakage. Regularized shallow trees (`XGBoost max_depth=3`, `LightGBM num_leaves=15`, `colsample_bytree=0.25–0.30`) deliberately restrict tree complexity so individual space-weather noise lags cannot overfit the `5,148` training points. Let us inspect 5-fold expanding CV stability and operational latency/memory profiling."""
        )
    )

    cells.append(
        new_code_cell(
            """cv_rows = []
for m, d in model_rep["timeseriessplit_5fold_cv"].items():
    prof = model_rep["operational_profiling"][m]
    cv_rows.append({
        "Model": m,
        "CV_RMSE_Mean_W": d["cv_rmse_mean"],
        "CV_RMSE_Std_W": d["cv_rmse_std"],
        "Fold2_RMSE_W": d["fold_rmse"][1],
        "CV_MAE_Mean_W": d["cv_mae_mean"],
        "Train_Time_ms": prof["train_wall_time_ms"],
        "Batch_us_per_sample": prof["inference_latency_us_per_sample"],
        "Single_us": prof["single_sample_latency_us"],
        "Model_Size_KB": prof["model_size_kb"],
    })
cv_prof_df = pd.DataFrame(cv_rows).sort_values("CV_RMSE_Mean_W")
display(cv_prof_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**5-Fold Expanding CV & Operational Footprint Analysis:**
- **CV Stability Winner:** **`XGBoost`** achieves the lowest 5-fold CV error (`0.21953 ± 0.04316 W` RMSE; `0.12075 ± 0.01986 W` MAE), followed closely by **`LightGBM_TelemetryOnly`** (`0.22565 ± 0.04222 W`) and **`LightGBM`** (`0.23710 ± 0.04365 W`), all outperforming `Persistence_Orbital` (`0.24352 ± 0.01168 W`).
- **Early Neural Instability Warning:** `MLP_Neural` exhibits `5x` higher CV variance (`0.32973 ± 0.22897 W`) driven by a **Fold-2 spike to `0.71570 W`**—a direct preview of how standardized weight extrapolation breaks down when training folds have narrower feature coverage than validation folds.
- **Flight Compute Budget:** Every ML candidate executes single-sample inference in `0.66–1.65 ms` (`0.61–4.89 us/sample` batched) and occupies `< 1 MB` serialized (`921.61 KB` for `XGBoost`, `991.60 KB` for `LightGBM_TelemetryOnly`, `107.89 KB` for `MLP_Neural`), easily fitting radiation-hardened flight OBC memory and 5-min control budgets."""
        )
    )

    # ------------------------------------------------------------------
    # Section 5: Model Evaluation & Performance Analysis
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 5. Model Evaluation & Performance Analysis

We now evaluate all seven models on the untouched Holdout Test (`May 23–27`, `n = 1,439`) across four engineering dimensions:
1. Overall `t+1` accuracy with **95% orbital circular block-bootstrap CIs** (`B = 2,000`, `block = 18` steps) and tail quantiles (`P95`, `P99`).
2. **Multi-horizon forecast decay** (`t+1` / 5 min, `t+3` / 15 min, `t+18` / 90 min).
3. **Regime-stratified errors** (`Sunlit`, `Eclipse`, `Transitions |dy|>0.5 W`, `Quiet/Active SW`, `Ring Current`) and the critical **G5 Storm OOD Stress Test** (Train Quiet `May 1–9` → Test `May 10–13` G5 Superstorm).
4. **SHAP physical attribution** and telemetry-only ablation."""
        )
    )

    cells.append(
        new_code_cell(
            """# Live verification of Test metrics from test_predictions.csv
peak_ref = stat_rep["peak_power_ref_train_W"]
y_te_live = test_preds["y_true"].to_numpy(dtype=float)

test_rows = []
for m, met in stat_rep["test_metrics_full"].items():
    ci = stat_rep["test_individual_block_bootstrap_ci95"][m]
    live_mae = float(np.mean(np.abs(test_preds[m].to_numpy(dtype=float) - y_te_live)))
    live_rmse = float(np.sqrt(np.mean((test_preds[m].to_numpy(dtype=float) - y_te_live) ** 2)))
    assert abs(live_mae - met["mae_W"]) < 2e-5 and abs(live_rmse - met["rmse_W"]) < 2e-5
    test_rows.append({
        "Model": m,
        "Val_RMSE_W": stat_rep["validation_metrics_full"][m]["rmse_W"],
        "Test_MAE_W": met["mae_W"],
        "MAE_95CI": f"[{ci['mae_ci95'][0]:.4f}, {ci['mae_ci95'][1]:.4f}]",
        "Test_RMSE_W": met["rmse_W"],
        "RMSE_95CI": f"[{ci['rmse_ci95'][0]:.4f}, {ci['rmse_ci95'][1]:.4f}]",
        "Test_R2": met["r2"],
        "NMAE_Pct_Peak": met["nmae_pct_peak"],
        "P95_Err_W": met["p95_abs_err_W"],
        "P99_Err_W": met["p99_abs_err_W"],
        "Bias_W": met["bias_W"],
    })
test_df = pd.DataFrame(test_rows).sort_values("Test_RMSE_W")

mh = model_rep["multi_horizon_test_skill"]
mh_rows = []
for m in ["Persistence_Naive", "Persistence_Orbital", "Ridge_Baseline", "LightGBM", "XGBoost", "MLP_Neural"]:
    mh_rows.append({
        "Model": m,
        "t+1 (5m) RMSE": mh["t_plus_1_5min"][m]["rmse_W"],
        "t+3 (15m) RMSE": mh["t_plus_3_15min"][m]["rmse_W"],
        "t+18 (90m) RMSE": mh["t_plus_18_90min"][m]["rmse_W"],
        "t+1 MAE": mh["t_plus_1_5min"][m]["mae_W"],
        "t+3 MAE": mh["t_plus_3_15min"][m]["mae_W"],
        "t+18 MAE": mh["t_plus_18_90min"][m]["mae_W"],
        "t+18 R2": mh["t_plus_18_90min"][m]["r2"],
    })
mh_df = pd.DataFrame(mh_rows).sort_values("t+18 (90m) RMSE")

print(f"=== Holdout Test (n=1,439, Peak Ref={peak_ref:.5f} W) Verified Live ===")
display(test_df)
print("=== Multi-Horizon Forecast Skill (5-min -> 15-min -> 90-min) ===")
display(mh_df)
display(Image(filename=str(FIGS / "fig05_model_comparison.png"), width=960))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Holdout Test & Multi-Horizon Analysis (`fig05`):**
- **Nominal `t+1` Tradeoff:** On nominal Test (`n = 1,439`), `MLP_Neural` posts the lowest RMSE (`0.18436 W`, `CI [0.1756, 0.1928]`, `R² = 0.99293`, `P99 = 0.67399 W`), whereas **`XGBoost` achieves the lowest MAE (`0.11342 W`, `CI [0.1062, 0.1215]`, `NMAE = 2.30%` of peak)** with `RMSE = 0.22371 W` (`R² = 0.98958`). Both clearly beat `Ridge_Baseline` (`0.47629 W`) and `Persistence_Naive` (`1.40921 W`).
- **Telemetry-Only Beats Full LightGBM:** Remarkably, dropping all 7 space-weather features improves `LightGBM_TelemetryOnly` over full `LightGBM` (`RMSE 0.24791 vs 0.25706 W`, `MAE 0.12216 vs 0.12733 W`), indicating space-weather predictors contribute mild noise rather than predictive signal.
- **Multi-Horizon Resilience (`t+3` & `t+18`):** `Persistence_Naive` collapses at `t+3` (`15 min`, `RMSE = 2.51362 W`, `R² = -0.315`) as the satellite crosses terminators. Meanwhile, **`XGBoost` dominates both `15-min` (`RMSE = 0.17180 W`, `MAE = 0.09977 W`, `R² = 0.99386`) and `90-min` (`RMSE = 0.16235 W`, `MAE = 0.09310 W`, `R² = 0.99451`)** forecasts—actually beating `MLP_Neural` (`0.18748 W` at `t+3`, `0.19309 W` at `t+18`) across longer operational scheduling windows."""
        )
    )

    cells.append(
        new_code_cell(
            """reg = stat_rep["test_regime_stratified"]
reg_rows = []
for reg_name, reg_dict in reg.items():
    for m in ["Persistence_Orbital", "LightGBM", "LightGBM_TelemetryOnly", "XGBoost", "MLP_Neural"]:
        met = reg_dict[m]
        reg_rows.append({
            "Regime": reg_name,
            "n": reg_dict["n"],
            "Model": m,
            "MAE_W": met["mae_W"],
            "RMSE_W": met["rmse_W"],
            "P99_W": met["p99_abs_err_W"],
            "Bias_W": met["bias_W"],
        })
reg_df = pd.DataFrame(reg_rows)

ood = stat_rep["storm_window_out_of_sample_check"]
ood_rows = []
for m, met in ood["metrics"].items():
    ood_rows.append({
        "Model": m,
        "G5_OOD_MAE_W": met["mae_W"],
        "G5_OOD_RMSE_W": met["rmse_W"],
        "G5_OOD_R2": met["r2"],
        "G5_OOD_P95_W": met["p95_abs_err_W"],
        "G5_OOD_P99_W": met["p99_abs_err_W"],
        "G5_OOD_Bias_W": met["bias_W"],
    })
ood_df = pd.DataFrame(ood_rows).sort_values("G5_OOD_RMSE_W")

print("=== Test Regime-Stratified Performance ===")
display(reg_df.pivot(index="Regime", columns="Model", values="RMSE_W"))
print(f"=== G5 Storm OOD Stress Test (Train Quiet May 1-9 n={ood['train_quiet_rows']}, min SYM_H={ood['train_quiet_sym_h_min']} nT -> Test G5 May 10-13 n={ood['test_g5_storm_rows']}, min SYM_H={ood['test_g5_sym_h_min']} nT) ===")
display(ood_df)
display(Image(filename=str(FIGS / "fig06_diagnostics_and_regimes.png"), width=960))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Regime Breakdown & Critical G5 Storm OOD Safety Finding (`fig06`):**
- **Where Forecast Errors Live:** All models maintain ultra-low eclipse error (`RMSE = 0.080–0.132 W`), while error concentrates at sharp **`Transitions (|dy| > 0.5 W, n = 222)`** (`Persistence_Naive = 3.57095 W`, `MLP = 0.32200 W`, `LightGBM_TelemetryOnly = 0.38352 W`, `XGBoost = 0.47649 W`) and sunlit plateau fluctuations (`Sunlit n = 745`: `MLP = 0.24099 W`, `XGBoost = 0.30119 W`). Notably, during `Active_SW (AE >= 300 nT, n = 390)` and `Moderate_RingCurrent (SYM_H <= -30 nT, n = 152)`, **`LightGBM_TelemetryOnly` (`0.17110 W` under ring current) outperforms `MLP_Neural` (`0.18487 W`) and `XGBoost` (`0.32650 W`)**.
- **Catastrophic `MLP_Neural` G5 OOD Failure (`0.82780 W`):** When trained strictly on Quiet days (`May 1–9`, `min SYM_H = -97.2 nT`) and deployed onto the May 10–13 G5 Superstorm (`SYM_H = -497.0 nT`, `AE = 3,540.2 nT`), **`MLP_Neural` explodes to `RMSE = 0.82780 W` (`MAE = 0.45319 W`, `P99 = 3.42848 W`, positive bias `+0.32438 W`, `R² = 0.85726`)**—performing **4x worse** than bounded `XGBoost` (`0.20123 W`, `MAE = 0.11637 W`, `R² = 0.99157`) and `LightGBM_TelemetryOnly` (`0.21885 W`). Continuous neural activation layers linearly amplify standardized space-weather extremes far outside their training manifold, whereas decision-tree leaf bounds naturally clamp outputs to valid physical limits `[0, 5.70] W`. **For mission-critical flight deployment, bounded trees (`XGBoost` / `LightGBM_TelemetryOnly`) are decisively safer than `MLP_Neural`.**"""
        )
    )

    cells.append(
        new_code_cell(
            """shap_rep = stat_rep["shap_interpretability_lgbm_test"]
shap_top = pd.DataFrame(shap_rep["top_12_features"])
shap_cat = pd.DataFrame([
    {"Category": k, "Mean_Abs_SHAP_Share_Pct": v}
    for k, v in shap_rep["category_mean_abs_shap_share_pct"].items()
])
sw_shap = [r for r in shap_rep["all_features_ranked"] if r["category"] == "Space Weather"]
print("=== LightGBM Test SHAP Category Shares & Top-12 Physical Drivers ===")
display(shap_cat)
display(shap_top)
print("Highest-ranked Space Weather SHAP feature:", sw_shap[0] if sw_shap else None)
display(Image(filename=str(FIGS / "fig07_shap_and_stat_validation.png"), width=960))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**SHAP Attribution & Physical Drivers (`fig07`, Left Panels):**
- **99.41% Internal Telemetry & Orbital Geometry:** `Telemetry Dynamics` (`59.35%`) and `Orbital / Temporal` (`40.06%`) dominate prediction attribution. The top two drivers—`orb_sin` (`0.8211 W` mean `|SHAP|`) and `Panel2_Power_W_std` (`0.8192 W`)—capture orbital sun-eclipse phase and intra-5-min terminator jitter, followed by `total_power_lag_6` (`0.1509 W`), `orb_cos` (`0.1330 W`), and `Panel1_Power_W_std` (`0.1210 W`).
- **Near-Zero Space Weather Attribution (`0.59%`):** All 7 retained space-weather features combined explain just `0.59%` of LightGBM variance; the single highest space-weather feature (`AE_lag_18`) sits at rank `#23` with a negligible `0.003389 W` mean impact—fully corroborating why `LightGBM_TelemetryOnly` beats full `LightGBM`."""
        )
    )

    # ------------------------------------------------------------------
    # Section 6: Statistical Validation & Significance Analysis
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 6. Statistical Validation & Significance Analysis

### Hypothesis Testing Framework for Autocorrelated Orbital Errors
Because 5-min forecast errors exhibit strong serial correlation across the `90-min` (`18`-step) orbital cycle, naive i.i.d. paired *t*-tests severely underestimate standard errors and inflate false positives. We therefore test formal pairwise loss hypotheses:

$$H_0: \\mathbb{E}[L(e_{A,t}) - L(e_{B,t})] = 0 \\quad \\text{vs.} \\quad H_1: \\mathbb{E}[L(e_{A,t}) - L(e_{B,t})] \\neq 0, \\quad L \\in \\{\\text{MSE}, \\text{MAE}\\}$$

using two complementary autocorrelation-robust tools (`stat_validation.json`):
1. **Two-sided Diebold-Mariano (DM) test** with Harvey-Leybourne-Newbold (HLN) small-sample correction and Newey-West Bartlett HAC variance at **`max_lag = 18`** (orbital cycle) plus **`max_lag = 11`** ($\\lfloor n^{1/3} \\rfloor$) sensitivity check.
2. **Paired Circular Moving-Block Bootstrap** (`B = 2,000`, `block_length = 18` steps = `90 min`, `seed = 42`) yielding 95% CIs on $\\Delta \\text{MAE}$ and $\\Delta \\text{RMSE}$, evaluated against practical power impact (% of `4.93081 W` train peak power) and Cohen's $d$."""
        )
    )

    cells.append(
        new_code_cell(
            """# Live spot-check of Diebold-Mariano HAC calculation on test_predictions.csv
def live_dm_mae(ea, eb, lag=18):
    d = np.abs(ea) - np.abs(eb)
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    var = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        var += 2.0 * (1.0 - k / (lag + 1.0)) * (np.dot(dc[k:], dc[:-k]) / n)
    hln = np.sqrt((n - 1.0) / n)
    return float(hln * dbar / np.sqrt(max(var, 1e-18) / n))

y_te = test_preds["y_true"].to_numpy()
dm_check = live_dm_mae(test_preds["XGBoost"].to_numpy() - y_te, test_preds["Persistence_Orbital"].to_numpy() - y_te)
rep_dm = [p for p in stat_rep["pairwise_statistical_validation"] if p["pair"] == "XGBoost vs Persistence_Orbital"][0]["dm_mae_lag18"]["dm_stat"]
assert abs(dm_check - rep_dm) < 1e-3, f"Mismatch: {dm_check} vs {rep_dm}"
print(f"Live DM MAE HAC(lag=18) check PASSED for XGBoost vs Persistence_Orbital: DM={dm_check:.4f} (Report={rep_dm:.4f})")

pw_rows = []
for p in stat_rep["pairwise_statistical_validation"]:
    pw_rows.append({
        "Pair (A vs B)": p["pair"],
        "Delta_MAE_W": p["delta_mae_W"],
        "Delta_MAE_95CI": f"[{p['delta_mae_ci95_W'][0]:.4f}, {p['delta_mae_ci95_W'][1]:.4f}]",
        "Delta_RMSE_W": p["delta_rmse_W"],
        "Delta_RMSE_95CI": f"[{p['delta_rmse_ci95_W'][0]:.4f}, {p['delta_rmse_ci95_W'][1]:.4f}]",
        "Cohens_d": p["cohens_d_abs_loss"],
        "DM_MSE_p (lag18)": f"{p['dm_mse_lag18']['p_value']:.3e}",
        "DM_MAE_p (lag18)": f"{p['dm_mae_lag18']['p_value']:.3e}",
        "DM_MAE_p (lag11)": f"{p['dm_mae_lag11_n13']['p_value']:.3e}",
        "Sig_0.05": p["dm_mae_lag18"]["significant_p_lt_0_05"] or p["dm_mse_lag18"]["significant_p_lt_0_05"],
    })
pw_df = pd.DataFrame(pw_rows)
display(pw_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Statistical vs. Practical Engineering Significance (`fig07`, Right Panels):**
- **Decisive Gains Over Naive & Linear Baselines:** `LightGBM` cuts MAE by `-0.44086 W` (`-77.6%`, `DM MAE p = 5.66e-295`) over `Persistence_Naive` and by `-0.23317 W` (`-64.7%`, `DM MAE p = 1.37e-115`, Cohen's $d = -0.7179$) over `Ridge_Baseline`—both statistically and operationally transformative.
- **Full `LightGBM` vs. `Persistence_Orbital` Is Indistinguishable (`p = 0.3964` MAE, `p = 0.8854` MSE):** Full 30-feature `LightGBM` offers no statistically significant gain over simple 1-line orbital persistence, and **`LightGBM_TelemetryOnly` statistically beats full `LightGBM` on MAE (`-0.00517 W`, `DM MAE p = 0.00134`)**.
- **`XGBoost` & `MLP_Neural` Statistically Beat `Persistence_Orbital` — With Modest Practical Margins:** `XGBoost` significantly lowers MAE (`-0.01909 W`, `CI [-0.0299, -0.0070]`, `DM MAE p = 0.00100`) and RMSE (`-0.03706 W`, `DM MSE p = 0.02800`), while `MLP_Neural` improves nominal Test RMSE (`-0.07642 W`, `DM MSE p = 3.22e-22`). Practically, `-0.019 W` represents just `-0.39%` of `4.93 W` peak capacity (Cohen's $|d| < 0.10$), demonstrating that deterministic orbital geometry drives `>98.5%` of solar power predictability, while bounded `XGBoost` captures the remaining non-stationary transition dynamics safely without G5 storm risk."""
        )
    )

    # ------------------------------------------------------------------
    # Section 7: Bonus Challenge — Space Weather vs. Solar Array Performance
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 7. Bonus Challenge — Space Weather vs. Solar Array Performance

### Objective Investigation & Defeating the "Eclipse-Boundary Trap"
To answer objectively whether the historic May 2024 G5 storm altered solar array performance, a naive correlation on all `7,776` 5-min samples falls into two severe statistical traps:
1. **The Eclipse-Boundary Trap:** Because `50%` of samples lie at `0.00 W` eclipse and `50%` lie near `~4.43 W` sunlit, bimodal discrete sample imbalance across storm categories can shift raw sample medians by **over `2.4 W`** even when sunlit power never moves!
2. **Orbital Pseudoreplication:** Raw 5-min samples have `lag-1 ACF = 0.7921`, falsely inflating `N = 7,776` independent degrees of freedom.

We eliminate both artifacts via: (a) **sunlit-only filtering (`P > 3 W`)**, (b) **orbit-level aggregation across `N = 432` complete `~90-min` orbits** (`orbit_id = 0` partial 1-min slice dropped), and (c) **Benjamini-Hochberg FDR (`q < 0.05`)** across `924` orbit-level (`0–48 h`) and `438` fine sunlit (`0–6 h`) lag tests."""
        )
    )

    cells.append(
        new_code_cell(
            """# Live verification of the Eclipse-Boundary Trap on aligned_5min.csv
sw_tmp = aligned_5m.copy()
sw_tmp["SYM_H_clean"] = sw_tmp["SYM_H"]
conds = [sw_tmp["SYM_H_clean"] <= -100.0, sw_tmp["SYM_H_clean"] <= -30.0]
sw_tmp["Regime"] = np.select(conds, ["Severe", "Moderate"], default="Quiet")
naive_live = sw_tmp.groupby("Regime")["Total_Solar_Power_W"].agg(["count", "mean", "std", "median"]).loc[["Quiet", "Moderate", "Severe"]]
naive_live.columns = ["Naive_5m_n", "Naive_Mean_W", "Naive_Std_W", "Naive_Median_W"]

cc = bonus_rep["confounder_control_comparison"]
sun_5m = pd.DataFrame(cc["sunlit_only_5min_gt_3W"]).T.loc[["Quiet", "Moderate", "Severe"]]
sun_5m.columns = ["Sunlit_5m_n", "Sunlit_5m_Mean_W", "Sunlit_5m_Std_W", "Sunlit_5m_Median_W"]

orb_sum = pd.DataFrame(cc["orbit_sunlit_mean_power"]).T.loc[["Quiet", "Moderate", "Severe"]]
orb_sum.columns = ["Orbits_n", "Orbit_Mean_W", "Orbit_Std_W", "Orbit_Median_W"]

trap_df = pd.concat([naive_live, sun_5m, orb_sum], axis=1)
acf_df = pd.DataFrame([{"Granularity": k, "Lag1_Autocorrelation": v} for k, v in cc["autocorrelation_lag1"].items()])

print("=== Confounder Control: Naive 5-min vs Sunlit >3W vs N=432 Orbit Summaries ===")
display(trap_df)
print("=== Autocorrelation Reduction (Defeating Pseudoreplication) ===")
display(acf_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Eclipse-Boundary Trap Demonstration:**
Look closely at the table above: in `Naive_5m`, the `Moderate` regime median plunges to **`0.9214 W`** versus `Quiet` **`3.3675 W`** (`-2.4461 W` apparent drop!) with `std = 2.195 W`—purely an artifact of how discrete 5-min eclipse bins happened to outnumber sunlit bins (`1,349` sunlit out of `2,716` total) while `Naive_Mean_W` barely moved (`2.2009` vs `2.2209 W`). Once conditioned on sunlit samples (`P > 3 W`) and aggregated into **`N = 432` complete orbits**, variance drops **49x** (`std = 2.19 -> 0.045 W`), lag-1 autocorrelation vanishes (`0.7921 -> -0.0069`), and orbit sunlit mean power stays identical across `Quiet` (`4.4261 W`), `Moderate` (`4.4319 W`), and `Severe` (`4.4289 W`) regimes."""
        )
    )

    cells.append(
        new_code_cell(
            """ra = bonus_rep["regime_and_panel_analysis"]
reg_orb_df = pd.DataFrame(ra["regime_summary_sym_h_min"]).T.loc[["Quiet", "Moderate", "Severe"]]

# Pairwise storm & particle regime comparisons (Sunlit Mean Power & Peak Power)
pw_comp_rows = []
for comp_name, metrics_dict in ra["pairwise_comparisons"].items():
    for tgt in ["sunlit_mean_power_W", "peak_power_W", "v1_sun_mean_V", "panel_asymmetry_ratio"]:
        d = metrics_dict[tgt]
        pw_comp_rows.append({
            "Comparison": comp_name,
            "Target": tgt,
            "n_Treat/Base": f"{d['n_treat']}/{d['n_base']}",
            "Diff_Abs": d["mean_diff"],
            "Diff_Pct": d["mean_diff_pct"],
            "Diff_95CI": f"[{d['mean_diff_ci95_low']:.5f}, {d['mean_diff_ci95_high']:.5f}]",
            "MW_p_value": d["p_value"],
            "Cliffs_delta": d["cliffs_delta"],
        })
pw_comp_df = pd.DataFrame(pw_comp_rows)

# Panel 1 vs Panel 2 V-I-P consistency shifts (%)
vip_df = pd.DataFrame(ra["vip_consistency_pct_shifts"]).T

# BH-FDR lag summary
lag_orb = bonus_rep["lagged_cross_correlation_analysis"]["orbit_level_0_to_48h"]
lag_fine = bonus_rep["lagged_cross_correlation_analysis"]["fine_5min_sunlit_0_to_6h"]
lag_summary_df = pd.DataFrame([
    {"Scan": "Orbit-Level (0-48h, 1.5h steps)", "Total_Tests": lag_orb["total_tests"],
     "FDR_Sig_q_lt_0.05": lag_orb["n_significant_fdr_05"], "Min_FDR_q_Spearman": lag_orb["min_fdr_q_spearman"],
     "Max_Abs_Rho": lag_orb["max_abs_spearman_rho"]},
    {"Scan": "Fine 5-min Sunlit (0-6h)", "Total_Tests": lag_fine["total_tests"],
     "FDR_Sig_q_lt_0.05": lag_fine["n_significant_fdr_05"], "Min_FDR_q_Spearman": lag_fine["min_fdr_q_spearman"],
     "Max_Abs_Rho": lag_fine["max_abs_spearman_rho"]},
])
top_lags_df = pd.DataFrame(lag_orb["top_5_strongest_raw_lags"])

print("=== N=432 Complete Orbit Summary by Storm Regime (SYM_H_min) ===")
display(reg_orb_df)
print("=== Pairwise Nonparametric & Bootstrap Comparisons (All Null) ===")
display(pw_comp_df)
print("=== Panel 1 vs Panel 2 V-I-P Consistency Shifts (%) ===")
display(vip_df)
print("=== BH-FDR Multiple-Testing Lag Summary (0/1,362 Significant) & Top Raw Lags ===")
display(lag_summary_df)
display(top_lags_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Multi-Driver, Dual-Panel & Lagged BH-FDR Interpretation:**
- **Zero Power or Energy Deficit Under G5 Storm:** Severe orbits (`SYM_H <= -100 nT`, `n = 38`, min `-497 nT`) averaged `4.4289 W` vs `4.4261 W` in Quiet (`n = 230`)—a negligible `+0.00285 W` (`+0.0644%`, 95% CI `[-0.01224, +0.01833] W`, Mann-Whitney `p = 0.6636`, Cliff's delta `+0.0442`). Neither solar energetic proton peaks (`P10 >= 10 pfu`, `+0.0272%`, `p = 0.7344`; `P30 >= 1 pfu`, `-0.0112%`, `p = 0.9939`), relativistic electrons (`E2_0 >= 500`, `-0.0198%`, `p = 0.9463`), nor Post- vs Pre-storm comparisons (`+0.0812%`, `p = 0.3993`) showed significant shifts.
- **V-I-P & Dual-Panel Symmetry Invariance:** Panel 1/2 power share remained locked at `0.5426–0.5431` (`p = 0.9577`), while panel voltages (`8.00 V`, `8.10 V`) and currents (`0.300 A`, `0.250 A`) shifted by `< 0.20%` across every storm and particle stratum. Secular May 1–27 sunlit mean power slope (`+0.000084 W/day`, `p = 0.7612`) showed zero cumulative drift.
- **Zero Lagged Correlations Survive BH-FDR (`0 / 1,362`):** Although raw exploratory scanning flagged `AE` at `16.5 h` (`rho = +0.1605`, unadjusted `p = 0.00095`), Benjamini-Hochberg correction across `924` orbit-level tests yielded `q = 0.4633` (`0` significant at `q < 0.05`), and `0 / 438` fine 5-min sunlit lags (`0–6 h`) survived (`min q = 0.8561`)."""
        )
    )

    cells.append(
        new_code_cell(
            """display(Image(filename=str(FIGS / "fig08_bonus_storm_regimes.png"), width=960))
display(Image(filename=str(FIGS / "fig09_bonus_panels_vip_lags.png"), width=960))

verdict = bonus_rep["evidence_based_conclusion"]
conf_df = pd.DataFrame([{"Confounder / Study Limitation": c} for c in verdict["confounders_and_limitations"]])
print(f"VERDICT CATEGORY: {verdict['verdict_category']}")
display(conf_df)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Bonus Investigation Verdict & Physical Confounders (`fig08`, `fig09`):**
- **Verdict (`no_statistically_or_practically_meaningful_relationship`):** All evidence—predictive feature selection (`LightGBM_TelemetryOnly` beating full `LightGBM`), SHAP (`0.59%` space-weather share), `N = 432` orbit distributions (`fig08`), `V-I-P` dual-panel stability (`fig09`), and `0/1,362` BH-FDR lagged tests—converges on a clean **null impact** during May 1–27, 2024.
- **Honest Limitations:** Four spacecraft engineering confounders bound this conclusion: (1) a `27-day` window limits power for multi-month cumulative NIEL/TID degradation; (2) absence of array thermistor, solar beta-angle, and attitude telemetry prevents isolating subtle sub-`0.1%` thermal $V_{oc}$ offsets; (3) missing orbital altitude, inclination, and coverglass thickness metadata prevents computing incident particle dose; and (4) the square-wave sunlit plateau (`4.43 ± 0.32 W` rather than cosine solar-incidence modulation) suggests regulated/clipped bus telemetry."""
        )
    )

    # ------------------------------------------------------------------
    # Section 8: Technical Decision Log
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 8. Technical Decision Log

Below is the complete project Technical Decision Log rendered directly from [`deliverables/Technical_Decision_Log.md`](../deliverables/Technical_Decision_Log.md), documenting all 11 critical engineering, statistical, and modeling decisions (`D-01` through `D-11`) alongside alternatives considered, quantitative evidence, and operational risks."""
        )
    )

    cells.append(
        new_code_cell(
            """tdl_text = (ROOT / "deliverables" / "Technical_Decision_Log.md").read_text(encoding="utf-8")
display(Markdown(tdl_text))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Decision Log Governance Check:** Every entry (`D-01` through `D-11`) links directly to reproducible artifacts in `src/` and `data/processed/`, enforcing temporal causality (`D-01`, `D-03`, `D-04`, `D-05`, `D-11`), flight-safe boundedness (`D-06`, `D-07`), and autocorrelation-aware statistical inference (`D-08`, `D-09`, `D-10`)."""
        )
    )

    # ------------------------------------------------------------------
    # Section 9: Final Engineering Conclusions & Recommendations
    # ------------------------------------------------------------------
    cells.append(
        new_markdown_cell(
            """## 9. Final Engineering Conclusions & Flight-Safe Recommendations

### 1. Recommended Production Forecasting Architecture (Flight-Safe Verdict)
| Deployment Context | Recommended Model | Holdout Test (`t+1`) | Multi-Horizon (`t+18`) | 5-Fold CV RMSE | G5 Storm OOD (`May 10–13`) | Operational Profile |
|---|---|---|---|---|---|---|
| **Primary Flight-Safe (Full / Ground)** | **`XGBoost`** (`depth=3`, `825` trees) | `MAE 0.11342 W`, `RMSE 0.22371 W`, `R² 0.98958` | **`RMSE 0.16235 W`** (`R² 0.99451`) | **`0.21953 ± 0.04316 W`** | **`RMSE 0.20123 W`** (`R² 0.99157`) | `921.61 KB`, `2.069 us/sample` |
| **Autonomous Onboard (No Ground Feed)** | **`LightGBM_TelemetryOnly`** (`23` feats) | `MAE 0.12216 W`, `RMSE 0.24791 W`, `R² 0.98721` | `—` (beats full LGBM `DM p=0.00134`) | `0.22565 ± 0.04222 W` | `RMSE 0.21885 W` (`R² 0.99002`) | `991.60 KB`, `4.889 us/sample` |
| **Rejected for Flight Operations** | `MLP_Neural` (`64-32`, `alpha=0.1`) | `MAE 0.11813 W`, `RMSE 0.18436 W` | `RMSE 0.19309 W` | `0.32973 ± 0.22897 W` (Fold-2 `0.716 W`) | **FAILS (`0.82780 W`, `P99 3.428 W`)** | `107.89 KB`, unbounded OOD |

- **Why Bounded Trees Beat `MLP_Neural`:** Although `MLP_Neural` wins nominal Test RMSE (`0.18436 W`), its unbounded extrapolation during the May 10–13 G5 Storm OOD holdout (`0.82780 W` RMSE, `+0.32438 W` positive bias) and 5-fold CV instability (`0.71570 W` in Fold 2) pose an unacceptable operational hazard. **`XGBoost`** achieves the best Test MAE (`0.11342 W`), lowest CV RMSE, best `15-min`/`90-min` accuracy, and rock-solid `0.20123 W` G5 OOD performance, while **`LightGBM_TelemetryOnly`** delivers a ground-independent autonomous onboard alternative.

### 2. Space Weather Impact Verdict (Bonus Challenge)
- **Objective Null Finding:** Across `N = 432` complete orbits (`May 1–27, 2024`), neither the May 10–12 G5 superstorm (`SYM_H = -497.0 nT`, `p = 0.6636`) nor high proton/electron flux regimes (`P10 >= 10 pfu`, `P30 >= 1 pfu`, `E2_0 >= 500`) altered solar array power, voltage, current, or panel balance (`|diff| < 0.20%`, `0 / 1,362` lags surviving BH-FDR). Telemetry periodicity (`90.00 min`) and bus regulation dominate spacecraft power dynamics (`99.41%` SHAP attribution).

### 3. Actionable Instrumentation & Telemetry Upgrades
1. **Instrument Panel Temperature & Sun-Beta Angle:** Add array backsheet thermistors and attitude quaternion metadata to separate thermal $V_{oc}$ shifts from radiation degradation.
2. **Preserve Raw Unclipped String Current:** Log pre-MPPT/unregulated short-circuit current alongside regulated bus power (`4.43 W` plateau) to detect early solar-cell efficiency loss before regulator headroom saturates.
3. **Deploy Lightweight Onboard Shadowing:** Run `LightGBM_TelemetryOnly` (`< 1 MB`, `< 5 us` per inference) in flight shadow mode to flag unexpected eclipse-transition anomalies (`|residual| > 3 sigma`) independent of ground space-weather uplinks."""
        )
    )

    return cells


def main() -> None:
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nb = new_notebook(
        cells=build_cells(),
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
    )
    nbf.write(nb, OUT_NB)
    print(f"Wrote {len(nb.cells)} cells to {OUT_NB}")


if __name__ == "__main__":
    main()
