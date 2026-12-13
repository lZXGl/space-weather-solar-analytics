"""Phase 3: Causal Feature Engineering, Selection Comparison, and Algorithmic Complexity."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plot_style import PALETTE, apply_pub_style, save_fig

IN_ALIGNED = ROOT / "data" / "processed" / "aligned_5min.csv"
OUT_FEATURES = ROOT / "data" / "processed" / "features_5min.csv"
OUT_REPORT = ROOT / "data" / "processed" / "feature_report.json"
FIG_FFT_LAGS = ROOT / "deliverables" / "figures" / "fig03_orbital_fft_and_lags.png"
FIG_SEL_COMP = ROOT / "deliverables" / "figures" / "fig04_feature_selection_and_complexity.png"

TRAIN_END_EXCLUSIVE = pd.Timestamp("2024-05-19 00:00:00+00:00")
INNER_VAL_START = pd.Timestamp("2024-05-15 00:00:00+00:00")

SW_BASE_COLS = [
    "P1", "P5", "P10", "P30", "P50", "P100", "E2_0",
    "Proton_density", "Proton_Temp", "SW_density", "SW_speed", "SW_temperature",
    "AE", "AL", "AU", "SYM_D", "SYM_H", "ASY_D", "ASY_H",
    "BGSEc_1", "BGSEc_2", "BGSEc_3",
]
SW_FLAG_COLS = [
    "sw_grid_gap_is_missing", "goes_proton_is_missing",
    "goes_e2_is_missing", "omni_plasma_is_missing",
]
FLUX_LOG_COLS = ["P1", "P5", "P10", "P30", "P50", "P100", "E2_0", "SW_temperature"]
CCF_DRIVERS = ["SYM_H", "AE", "Bz_south", "log1p_P10", "log1p_E2_0", "SW_speed", "P_dyn"]
MAX_WARMUP_LAG = 36


def verify_orbital_fft_train(train_df: pd.DataFrame) -> dict:
    """Compute FFT spectrum and ACF strictly on training window to verify orbital period."""
    p = train_df["Total_Solar_Power_W"].to_numpy(dtype=float)
    p_detrend = p - np.mean(p)
    amps = np.abs(np.fft.rfft(p_detrend))
    freqs_cpm = np.fft.rfftfreq(len(p), d=5.0)
    # Exclude DC component (idx 0)
    valid = freqs_cpm > 0
    periods_min = np.where(valid, 1.0 / np.where(valid, freqs_cpm, 1.0), np.inf)
    order = np.argsort(amps[valid])[::-1]
    top_peaks = [
        {
            "rank": i + 1,
            "period_min": round(float(periods_min[valid][idx]), 4),
            "freq_cpm": round(float(freqs_cpm[valid][idx]), 6),
            "amplitude": round(float(amps[valid][idx]), 2),
        }
        for i, idx in enumerate(order[:5])
    ]
    # Autocorrelation for lags 1..54 (5 to 270 min)
    s = pd.Series(p)
    acf = {int(k): round(float(s.autocorr(lag=k)), 5) for k in range(1, 55)}
    return {
        "dominant_period_min": top_peaks[0]["period_min"],
        "top_5_fft_peaks": top_peaks,
        "periods_min": periods_min[valid].tolist(),
        "amplitudes": amps[valid].tolist(),
        "acf_lags_1_to_54": acf,
    }


def compute_train_ccf(df_sw_causal: pd.DataFrame, target_series: pd.Series, train_mask: pd.Series) -> dict:
    """Compute training-only CCF across lags 0..36 for physical space-weather drivers."""
    tr_y = target_series.loc[train_mask]
    tr_sun = tr_y > 3.0
    ccf_results = {}
    for col in CCF_DRIVERS:
        s_tr = df_sw_causal.loc[train_mask, col]
        all_corrs = [float(tr_y.corr(s_tr.shift(lag))) for lag in range(0, MAX_WARMUP_LAG + 1)]
        sun_corrs = [float(tr_y[tr_sun].corr(s_tr.shift(lag)[tr_sun])) for lag in range(0, MAX_WARMUP_LAG + 1)]
        best_lag = int(np.nanargmax(np.abs(all_corrs)))
        best_sun_lag = int(np.nanargmax(np.abs(sun_corrs)))
        ccf_results[col] = {
            "best_lag_steps": best_lag,
            "best_lag_min": best_lag * 5,
            "max_abs_corr_all": round(float(abs(all_corrs[best_lag])), 5),
            "corr_at_best_lag": round(float(all_corrs[best_lag]), 5),
            "best_sunlit_lag_steps": best_sun_lag,
            "max_abs_corr_sunlit": round(float(abs(sun_corrs[best_sun_lag])), 5),
            "corrs_0_to_36": [round(c, 5) if np.isfinite(c) else 0.0 for c in all_corrs],
        }
    return ccf_results


def build_causal_sw_base(df: pd.DataFrame) -> pd.DataFrame:
    """Apply causal ffill(limit=6) and compute physical space-weather transforms."""
    sw = df[SW_BASE_COLS].ffill(limit=6).copy()
    for c in FLUX_LOG_COLS:
        sw[f"log1p_{c}"] = np.log1p(sw[c].clip(lower=0.0))
    sw["Bz_south"] = np.maximum(0.0, -sw["BGSEc_3"])
    sw["B_total"] = np.sqrt(sw["BGSEc_1"] ** 2 + sw["BGSEc_2"] ** 2 + sw["BGSEc_3"] ** 2)
    sw["P_dyn"] = sw["SW_density"] * (sw["SW_speed"] ** 2)
    sw["dSYM_H_dt"] = sw["SYM_H"].diff(1)
    for fcol in SW_FLAG_COLS:
        sw[fcol] = df[fcol].astype(float)
    return sw


def build_features(df: pd.DataFrame, orbit_period_min: float, ccf_peaks: dict[str, int]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Construct causal orbital, telemetry, and space-weather feature matrix and target horizons."""
    cols: dict[str, pd.Series | np.ndarray] = {}
    tel_cols: list[str] = []
    sw_cols: list[str] = []

    # 1. Orbital & temporal cyclical features (using training-verified orbital period)
    t_min = (df.index - df.index[0]).total_seconds() / 60.0
    orb_angle = 2.0 * np.pi * t_min / orbit_period_min
    cols["orb_sin"] = np.sin(orb_angle)
    cols["orb_cos"] = np.cos(orb_angle)
    utc_hour = df.index.hour + df.index.minute / 60.0
    cols["utc_hour_sin"] = np.sin(2.0 * np.pi * utc_hour / 24.0)
    cols["utc_hour_cos"] = np.cos(2.0 * np.pi * utc_hour / 24.0)
    tel_cols.extend(["orb_sin", "orb_cos", "utc_hour_sin", "utc_hour_cos"])

    # 2. Current-window (t-5m, t] telemetry & causal lags/diffs/rolling stats
    cur_tel = [
        "Panel1_Voltage_V", "Panel1_Current_A", "Panel1_Power_W",
        "Panel2_Voltage_V", "Panel2_Current_A", "Panel2_Power_W",
        "Total_Solar_Power_W", "Panel1_Power_W_std", "Panel2_Power_W_std",
        "Total_Solar_Power_W_std", "Total_Solar_Power_W_max",
    ]
    for c in cur_tel:
        cols[c] = df[c]
    tel_cols.extend(cur_tel)

    for lag in [1, 2, 3, 6, 12, 18, 36]:
        name = f"total_power_lag_{lag}"
        cols[name] = df["Total_Solar_Power_W"].shift(lag)
        tel_cols.append(name)
    for lag in [1, 2, 3, 6, 18]:
        for pcol, prefix in [("Panel1_Power_W", "panel1_power"), ("Panel2_Power_W", "panel2_power")]:
            name = f"{prefix}_lag_{lag}"
            cols[name] = df[pcol].shift(lag)
            tel_cols.append(name)

    cols["total_power_diff_1"] = df["Total_Solar_Power_W"].diff(1)
    cols["total_power_diff_2"] = df["Total_Solar_Power_W"].diff(2)
    cols["panel1_power_diff_1"] = df["Panel1_Power_W"].diff(1)
    cols["panel2_power_diff_1"] = df["Panel2_Power_W"].diff(1)
    cols["panel_asymmetry_ratio"] = df["Panel1_Power_W"] / (df["Total_Solar_Power_W"] + 1e-6)
    cols["is_illuminated"] = (df["Total_Solar_Power_W"] > 0.5).astype(int)
    tel_cols.extend([
        "total_power_diff_1", "total_power_diff_2",
        "panel1_power_diff_1", "panel2_power_diff_1",
        "panel_asymmetry_ratio", "is_illuminated",
    ])

    for w in [3, 6, 18]:
        roll = df["Total_Solar_Power_W"].rolling(w)
        cols[f"total_power_roll{w}_mean"] = roll.mean()
        cols[f"total_power_roll{w}_std"] = roll.std()
        cols[f"total_power_roll{w}_min"] = roll.min()
        cols[f"total_power_roll{w}_max"] = roll.max()
        tel_cols.extend([
            f"total_power_roll{w}_mean", f"total_power_roll{w}_std",
            f"total_power_roll{w}_min", f"total_power_roll{w}_max",
        ])

    # 3. Space-weather features & CCF-guided causal lags
    sw = build_causal_sw_base(df)
    for c in sw.columns:
        cols[c] = sw[c]
        sw_cols.append(c)

    sw_lag_drivers = ["SYM_H", "AE", "Bz_south", "log1p_P10", "log1p_E2_0", "P_dyn"]
    for drv in sw_lag_drivers:
        lags = [1, 6, 12, 18]
        ccf_lag = ccf_peaks.get(drv, 0)
        if 0 < ccf_lag <= MAX_WARMUP_LAG and ccf_lag not in lags:
            lags.append(ccf_lag)
        for lag in sorted(lags):
            name = f"{drv}_lag_{lag}"
            cols[name] = sw[drv].shift(lag)
            sw_cols.append(name)

    # 4. Targets (strictly future Total_Solar_Power_W; rows after shift(-1) becomes NaN dropped)
    cols["target_power_t_plus_1"] = df["Total_Solar_Power_W"].shift(-1)
    cols["target_power_t_plus_3"] = df["Total_Solar_Power_W"].shift(-3)
    cols["target_power_t_plus_18"] = df["Total_Solar_Power_W"].shift(-18)

    # Build once (zero fragmentation) and drop 36 warm-up rows + final NaN target row
    out = pd.DataFrame(cols, index=df.index).iloc[MAX_WARMUP_LAG:-1].copy()
    groups = {
        "telemetry_only": tel_cols,
        "space_weather_only": sw_cols,
        "all_engineered": tel_cols + sw_cols,
    }
    return out, groups


def corr_vif_prune(X_df: pd.DataFrame, y: np.ndarray, corr_thresh: float = 0.95) -> tuple[list[str], dict]:
    """Prune |r| > corr_thresh collinear features on training matrix and report VIF reduction."""
    cols = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)
    stds = X.std(axis=0)
    non_const_mask = stds > 1e-12
    active_cols = [c for c, ok in zip(cols, non_const_mask) if ok]
    X_act = X[:, non_const_mask]

    # Target correlation ordering so more informative feature wins when pruning pairs
    y_cent = y - y.mean()
    y_norm = np.linalg.norm(y_cent) + 1e-12
    X_cent = X_act - X_act.mean(axis=0)
    X_norm = np.linalg.norm(X_cent, axis=0) + 1e-12
    target_corrs = np.abs((X_cent.T @ y_cent) / (X_norm * y_norm))
    order = np.argsort(target_corrs)[::-1]

    R = np.abs(np.corrcoef(X_act, rowvar=False))
    kept_idx: list[int] = []
    dropped: list[str] = []
    for idx in order:
        if any(R[idx, k] > corr_thresh for k in kept_idx):
            dropped.append(active_cols[idx])
        else:
            kept_idx.append(int(idx))

    kept_cols = [active_cols[i] for i in kept_idx]

    # Compute max & median VIF before/after using regularized correlation inverse
    def _vif_stats(mat: np.ndarray) -> tuple[float, float]:
        corr_m = np.corrcoef(mat, rowvar=False)
        inv = np.linalg.pinv(corr_m + 1e-6 * np.eye(corr_m.shape[0]))
        vifs = np.diag(inv)
        return float(np.max(vifs)), float(np.median(vifs))

    max_vif_before, med_vif_before = _vif_stats(X_act)
    max_vif_after, med_vif_after = _vif_stats(X_act[:, kept_idx])
    return kept_cols, {
        "input_features": len(cols),
        "constant_features_dropped": int((~non_const_mask).sum()),
        "kept_features_count": len(kept_cols),
        "dropped_collinear_count": len(dropped),
        "max_vif_before": round(max_vif_before, 2),
        "median_vif_before": round(med_vif_before, 2),
        "max_vif_after": round(max_vif_after, 2),
        "median_vif_after": round(med_vif_after, 2),
        "target_abs_corr": {active_cols[i]: round(float(target_corrs[i]), 5) for i in kept_idx},
    }


def evaluate_selection_methods(train_df: pd.DataFrame, all_cols: list[str]) -> dict:
    """Compare Corr/VIF pruning, Mutual Information, and LightGBM Gain/Perm on training split."""
    imp = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imp.fit_transform(train_df[all_cols]), columns=all_cols, index=train_df.index)
    y_train = train_df["target_power_t_plus_1"].to_numpy(dtype=float)

    # 1. Correlation / VIF pruning
    corr_kept, corr_stats = corr_vif_prune(X_train, y_train, corr_thresh=0.95)

    # 2. Mutual Information regression
    mi_scores = mutual_info_regression(X_train, y_train, n_neighbors=5, random_state=42)
    mi_series = pd.Series(mi_scores, index=all_cols).sort_values(ascending=False)

    # 3. LightGBM split gain (train) + permutation importance (inner val May 15-18, zero test leak)
    inner_tr_mask = train_df.index < INNER_VAL_START
    inner_val_mask = ~inner_tr_mask
    lgbm_full = LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        subsample_for_bin=5000, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgbm_full.fit(X_train, y_train)
    gain_series = pd.Series(lgbm_full.booster_.feature_importance(importance_type="gain"), index=all_cols).sort_values(ascending=False)

    lgbm_inner = LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        subsample_for_bin=5000, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgbm_inner.fit(X_train.loc[inner_tr_mask], y_train[inner_tr_mask])
    perm = permutation_importance(
        lgbm_inner, X_train.loc[inner_val_mask], y_train[inner_val_mask],
        n_repeats=5, random_state=42, n_jobs=1,
    )
    perm_series = pd.Series(perm.importances_mean, index=all_cols).sort_values(ascending=False)

    # Build consensus non-redundant Top-30 subset (ranked on corr_kept features by normalized LGBM gain + MI)
    norm_gain = gain_series / (gain_series.max() + 1e-12)
    norm_mi = mi_series / (mi_series.max() + 1e-12)
    consensus_score = (0.5 * norm_gain + 0.5 * norm_mi).loc[corr_kept].sort_values(ascending=False)
    full_selected = consensus_score.head(30).index.tolist()

    comparison_table = []
    for feat in consensus_score.head(35).index:
        comparison_table.append({
            "feature": feat,
            "consensus_score": round(float(consensus_score[feat]), 5),
            "lgbm_gain": round(float(gain_series[feat]), 2),
            "lgbm_inner_perm_mse_drop": round(float(perm_series[feat]), 6),
            "mutual_info": round(float(mi_series[feat]), 5),
            "abs_pearson_r": round(float(corr_stats["target_abs_corr"].get(feat, 0.0)), 5),
        })

    return {
        "corr_vif_stats": corr_stats,
        "selected_subsets": {
            "corr_vif_pruned": corr_kept,
            "mi_top_30": mi_series.head(30).index.tolist(),
            "lgbm_gain_top_30": gain_series.head(30).index.tolist(),
            "lgbm_perm_top_30": perm_series.head(30).index.tolist(),
            "full_selected": full_selected,
        },
        "top_20_mi": {k: round(float(v), 5) for k, v in mi_series.head(20).items()},
        "top_20_lgbm_gain": {k: round(float(v), 2) for k, v in gain_series.head(20).items()},
        "top_20_lgbm_perm": {k: round(float(v), 6) for k, v in perm_series.head(20).items()},
        "consensus_comparison_table": comparison_table,
    }


def _measure_fn(fn) -> tuple[float, float]:
    """Measure wall-clock ms and peak traced Python memory MB."""
    tracemalloc.start()
    t0 = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(elapsed_ms, 2), round(peak_bytes / (1024.0 * 1024.0), 3)


def benchmark_complexity(df_aligned: pd.DataFrame, train_df: pd.DataFrame, all_cols: list[str], orbit_period: float, ccf_peaks: dict[str, int]) -> dict:
    """Measure empirical runtime (ms) & peak memory (MB) at 25/50/75/100% dataset fractions."""
    fractions = [0.25, 0.50, 0.75, 1.00]
    imp = SimpleImputer(strategy="median")
    X_full = pd.DataFrame(imp.fit_transform(train_df[all_cols]), columns=all_cols)
    y_full = train_df["target_power_t_plus_1"].to_numpy(dtype=float)

    scaling = []
    for frac in fractions:
        n_al = int(len(df_aligned) * frac)
        n_tr = int(len(X_full) * frac)
        df_sub = df_aligned.iloc[:n_al]
        X_sub = X_full.iloc[:n_tr]
        y_sub = y_full[:n_tr]

        fe_ms, fe_mb = _measure_fn(lambda: build_features(df_sub, orbit_period, ccf_peaks))
        cv_ms, cv_mb = _measure_fn(lambda: corr_vif_prune(X_sub, y_sub, 0.95))
        mi_ms, mi_mb = _measure_fn(lambda: mutual_info_regression(X_sub, y_sub, n_neighbors=5, random_state=42))
        lgb_ms, lgb_mb = _measure_fn(
            lambda: LGBMRegressor(
                n_estimators=100, learning_rate=0.05, num_leaves=31,
                subsample_for_bin=5000, random_state=42, n_jobs=-1, verbose=-1,
            ).fit(X_sub, y_sub)
        )
        scaling.append({
            "fraction": frac,
            "n_rows_feature_eng": n_al,
            "n_rows_selection": n_tr,
            "feature_eng_ms": fe_ms,
            "feature_eng_peak_mb": fe_mb,
            "corr_vif_ms": cv_ms,
            "corr_vif_peak_mb": cv_mb,
            "mutual_info_ms": mi_ms,
            "mutual_info_peak_mb": mi_mb,
            "lgbm_ms": lgb_ms,
            "lgbm_peak_mb": lgb_mb,
        })

    theoretical = {
        "feature_engineering": {"time": "O(N * F)", "space": "O(N * F)", "note": "Vectorized shifts, diffs, rolling windows"},
        "corr_vif_pruning": {"time": "O(N * F^2 + F^3)", "space": "O(N * F + F^2)", "note": "Covariance matrix + pinv VIF"},
        "mutual_info_regression": {"time": "O(k_nn * F * N log N)", "space": "O(N * F)", "note": "Kraskov k-NN KD-tree per feature"},
        "lgbm_importance": {"time": "O(T * B * F + T * N_bins * F)", "space": "O(N * F)", "note": "Histogram-based GBDT splits"},
    }
    return {"theoretical_complexity": theoretical, "empirical_scaling": scaling}


def make_fig03(fft_info: dict, ccf_info: dict) -> None:
    """Plot Fig 03: Training-only FFT Spectrum, Power ACF, and Space-Weather CCF."""
    apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # A: Training FFT Power Spectrum
    periods = np.array(fft_info["periods_min"])
    amps = np.array(fft_info["amplitudes"])
    mask = (periods >= 15) & (periods <= 240)
    axes[0].plot(periods[mask], amps[mask], color=PALETTE["navy"], lw=1.1)
    dom_p = fft_info["dominant_period_min"]
    dom_amp = fft_info["top_5_fft_peaks"][0]["amplitude"]
    axes[0].axvline(dom_p, color=PALETTE["coral"], ls="--", lw=1.1, label=f"Dominant Orbit: {dom_p:.1f} min")
    axes[0].scatter([dom_p], [dom_amp], color=PALETTE["coral"], s=36, zorder=5)
    axes[0].set_xlabel("Period (minutes)")
    axes[0].set_ylabel("FFT Magnitude")
    axes[0].set_title("A. Train-Split Orbital FFT Spectrum")
    axes[0].legend(loc="upper right")

    # B: Training ACF up to 3 orbits (54 steps = 270 min)
    lags = sorted(fft_info["acf_lags_1_to_54"].keys())
    acf_vals = [fft_info["acf_lags_1_to_54"][k] for k in lags]
    axes[1].bar(lags, acf_vals, width=0.72, color=PALETTE["cyan"], alpha=0.85)
    for k_orb in [18, 36, 54]:
        axes[1].axvline(k_orb, color=PALETTE["amber"], ls=":", lw=1.1)
    axes[1].axhline(0, color=PALETTE["slate"], lw=0.8)
    axes[1].set_xlabel("Lag (5-min steps; 18 steps = 90 min)")
    axes[1].set_ylabel("Autocorrelation")
    axes[1].set_title("B. Solar Power ACF (90-Min Harmonics)")

    # C: Training Space-Weather CCF vs target_power_t_plus_1
    lag_grid = np.arange(0, MAX_WARMUP_LAG + 1) * 5
    colors = [PALETTE["coral"], PALETTE["cyan"], PALETTE["amber"], PALETTE["emerald"], PALETTE["slate"]]
    for col, clr in zip(["SYM_H", "AE", "Bz_south", "log1p_P10", "P_dyn"], colors):
        axes[2].plot(lag_grid, ccf_info[col]["corrs_0_to_36"], lw=1.3, color=clr, label=col)
    axes[2].axhline(0, color=PALETTE["slate"], lw=0.8)
    axes[2].set_ylim(-0.028, 0.036)
    axes[2].set_xlabel("Space-Weather Lag (minutes)")
    axes[2].set_ylabel("Pearson r with P(t+5m)")
    axes[2].set_title("C. Train-Split Space-Weather CCF")
    axes[2].legend(loc="upper right", ncol=2, fontsize=8)

    fig.tight_layout()
    save_fig(fig, FIG_FFT_LAGS)


def make_fig04(sel_info: dict, comp_info: dict) -> None:
    """Plot Fig 04: Feature selection comparison and empirical runtime/memory scaling."""
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))

    # A: Top 12 Consensus Features (log1p LightGBM Gain vs Mutual Information, normalized)
    table = sel_info["consensus_comparison_table"][:12]
    feats = [r["feature"] for r in table][::-1]
    max_log_gain = max(np.log1p(r["lgbm_gain"]) for r in table) or 1.0
    max_mi = max(r["mutual_info"] for r in table) or 1.0
    gains = [np.log1p(r["lgbm_gain"]) / max_log_gain for r in table][::-1]
    mis = [r["mutual_info"] / max_mi for r in table][::-1]
    y = np.arange(len(feats))
    axes[0, 0].barh(y + 0.18, gains, height=0.35, color=PALETTE["navy"], label="LightGBM log1p(Gain) (norm.)")
    axes[0, 0].barh(y - 0.18, mis, height=0.35, color=PALETTE["cyan"], label="Mutual Info (norm.)")
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(feats, fontsize=8.3)
    axes[0, 0].set_xlabel("Normalized Importance Score (Train Split)")
    axes[0, 0].set_title("A. Top 12 Consensus Features: Gain vs. Mutual Info")
    axes[0, 0].legend(loc="lower right")

    # B: Selection Funnel & VIF Redundancy Control
    cv = sel_info["corr_vif_stats"]
    stages = ["All\nEngineered", "Corr/VIF\n(|r| <= 0.95)", "MI / LGBM\nTop-30"]
    counts = [cv["input_features"], cv["kept_features_count"], len(sel_info["selected_subsets"]["full_selected"])]
    bars = axes[0, 1].bar(stages, counts, width=0.52, color=[PALETTE["slate"], PALETTE["cyan"], PALETTE["emerald"]])
    axes[0, 1].set_ylabel("Feature Count")
    axes[0, 1].set_ylim(0, max(counts) * 1.22)
    axes[0, 1].set_title("B. Feature Reduction & Multicollinearity Control")
    for bar, c in zip(bars, counts):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, c + 1.5, str(c), ha="center", fontweight="bold", color=PALETTE["navy"])
    vif_note = (
        f"Median VIF reduced:\n"
        f"{cv['median_vif_before']:.1f} → {cv['median_vif_after']:.1f}\n"
        f"(Dropped {cv['dropped_collinear_count']} |r|>0.95)"
    )
    axes[0, 1].text(
        0.58, 0.85, vif_note, transform=axes[0, 1].transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["bg_tint"], edgecolor=PALETTE["grid"]),
    )

    # C: Empirical Runtime Scaling (ms)
    sc = comp_info["empirical_scaling"]
    pcts = [int(r["fraction"] * 100) for r in sc]
    for key, label, clr in [
        ("feature_eng_ms", "Feature Eng. O(NF)", PALETTE["navy"]),
        ("corr_vif_ms", "Corr/VIF O(NF²+F³)", PALETTE["cyan"]),
        ("mutual_info_ms", "Mutual Info O(kFN log N)", PALETTE["amber"]),
        ("lgbm_ms", "LightGBM O(TBF)", PALETTE["coral"]),
    ]:
        axes[1, 0].plot(pcts, [r[key] for r in sc], marker="o", lw=1.6, color=clr, label=label)
    axes[1, 0].set_xlabel("Dataset Fraction (%)")
    axes[1, 0].set_ylabel("Wall-Clock Runtime (ms)")
    axes[1, 0].set_title("C. Empirical Runtime Scaling (25%–100%)")
    axes[1, 0].legend(loc="upper left")

    # D: Empirical Peak Memory Scaling (MB)
    for key, label, clr in [
        ("feature_eng_peak_mb", "Feature Eng.", PALETTE["navy"]),
        ("corr_vif_peak_mb", "Corr/VIF", PALETTE["cyan"]),
        ("mutual_info_peak_mb", "Mutual Info", PALETTE["amber"]),
        ("lgbm_peak_mb", "LightGBM (Py heap only)", PALETTE["coral"]),
    ]:
        axes[1, 1].plot(pcts, [r[key] for r in sc], marker="s", lw=1.6, color=clr, label=label)
    axes[1, 1].set_xlabel("Dataset Fraction (%)")
    axes[1, 1].set_ylabel("Peak Traced Memory (MB)")
    axes[1, 1].set_title("D. Peak Memory Scaling (tracemalloc)")
    axes[1, 1].legend(loc="upper left")

    fig.tight_layout()
    save_fig(fig, FIG_SEL_COMP)


def main() -> None:
    df = pd.read_csv(IN_ALIGNED, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    train_mask_raw = df.index < TRAIN_END_EXCLUSIVE

    # 1. Verify orbital period strictly on training split
    fft_info = verify_orbital_fft_train(df.loc[train_mask_raw])
    orbit_period = fft_info["dominant_period_min"]

    # 2. Compute training-only CCF lags on causal space weather
    sw_causal = build_causal_sw_base(df)
    target_raw = df["Total_Solar_Power_W"].shift(-1)
    ccf_info = compute_train_ccf(sw_causal, target_raw, train_mask_raw)
    ccf_peaks = {col: info["best_lag_steps"] for col, info in ccf_info.items()}

    # 3. Build full causal feature dataset
    feat_df, feature_groups = build_features(df, orbit_period, ccf_peaks)
    all_cols = feature_groups["all_engineered"]

    # Zero-leakage sanity check: no feature equals target or approaches exact correlation 1.0
    tr_slice = feat_df.loc[feat_df.index < TRAIN_END_EXCLUSIVE]
    max_feat_corr = float(tr_slice[all_cols].corrwith(tr_slice["target_power_t_plus_1"]).abs().max())
    assert max_feat_corr < 0.995, f"Potential target leakage detected: max corr={max_feat_corr}"

    # 4. Feature selection comparison strictly on May 1-18 training split
    sel_info = evaluate_selection_methods(tr_slice, all_cols)
    feature_groups.update(sel_info["selected_subsets"])
    feature_groups["telemetry_selected"] = [c for c in sel_info["selected_subsets"]["full_selected"] if c in feature_groups["telemetry_only"]]

    # 5. Algorithmic complexity scaling benchmarks
    comp_info = benchmark_complexity(df, tr_slice, all_cols, orbit_period, ccf_peaks)

    # 6. Save dataset, JSON report, and publication figures
    feat_df.to_csv(OUT_FEATURES)
    report = {
        "dataset_summary": {
            "total_rows": int(len(feat_df)),
            "train_rows_may1_18": int((feat_df.index < TRAIN_END_EXCLUSIVE).sum()),
            "test_rows_may19_27": int((feat_df.index >= TRAIN_END_EXCLUSIVE).sum()),
            "train_end_exclusive_utc": TRAIN_END_EXCLUSIVE.isoformat(),
            "warmup_rows_dropped": MAX_WARMUP_LAG,
            "trailing_target_nan_rows_dropped": 1,
            "engineered_feature_count": len(all_cols),
            "telemetry_feature_count": len(feature_groups["telemetry_only"]),
            "space_weather_feature_count": len(feature_groups["space_weather_only"]),
            "max_train_feature_target_abs_corr": round(max_feat_corr, 5),
            "remaining_nan_counts": {k: int(v) for k, v in feat_df[all_cols].isna().sum().items() if v > 0},
        },
        "feature_groups": feature_groups,
        "orbital_fft_train_verification": {
            "dominant_period_min": fft_info["dominant_period_min"],
            "top_5_fft_peaks": fft_info["top_5_fft_peaks"],
            "acf_orbital_harmonics": {str(k): fft_info["acf_lags_1_to_54"][k] for k in [1, 2, 3, 9, 18, 27, 36, 54]},
        },
        "spaceweather_ccf_train": {
            k: {kk: vv for kk, vv in v.items() if kk != "corrs_0_to_36"}
            for k, v in ccf_info.items()
        },
        "feature_selection_comparison": sel_info,
        "algorithmic_complexity": comp_info,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    make_fig03(fft_info, ccf_info)
    make_fig04(sel_info, comp_info)

    print(f"[features] Saved {feat_df.shape} -> {OUT_FEATURES}")
    print(f"[features] Train/Test rows: {report['dataset_summary']['train_rows_may1_18']} / {report['dataset_summary']['test_rows_may19_27']}")
    print(f"[features] Engineered={len(all_cols)}, Corr/VIF kept={len(sel_info['selected_subsets']['corr_vif_pruned'])}, Full selected={len(sel_info['selected_subsets']['full_selected'])}")
    print(f"[features] Dominant orbital period (train FFT): {orbit_period:.2f} min")
    print(f"[features] Report -> {OUT_REPORT}")


if __name__ == "__main__":
    main()
