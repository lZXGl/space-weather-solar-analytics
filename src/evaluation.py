"""Phase 5 & 6: Quantitative Evaluation, Regimes, SHAP, Storm Holdout, and Statistical Validation."""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import SEED, build_pipelines, orbital_persistence_pred
from src.plot_style import PALETTE, apply_pub_style, save_fig

IN_FEATURES = ROOT / "data" / "processed" / "features_5min.csv"
IN_ALIGNED = ROOT / "data" / "processed" / "aligned_5min.csv"
IN_FEATURE_REPORT = ROOT / "data" / "processed" / "feature_report.json"
IN_MODEL_RESULTS = ROOT / "data" / "processed" / "model_results.json"
IN_VAL_PREDS = ROOT / "data" / "processed" / "val_predictions.csv"
IN_TEST_PREDS = ROOT / "data" / "processed" / "test_predictions.csv"
IN_LGBM_PKL = ROOT / "data" / "processed" / "lgbm_pipeline.pkl"

OUT_STAT = ROOT / "data" / "processed" / "stat_validation.json"
FIG_COMPARE = ROOT / "deliverables" / "figures" / "fig05_model_comparison.png"
FIG_DIAG = ROOT / "deliverables" / "figures" / "fig06_diagnostics_and_regimes.png"
FIG_SHAP_STAT = ROOT / "deliverables" / "figures" / "fig07_shap_and_stat_validation.png"

MODELS = [
    "Persistence_Naive",
    "Persistence_Orbital",
    "Ridge_Baseline",
    "LightGBM",
    "LightGBM_TelemetryOnly",
    "XGBoost",
    "MLP_Neural",
]

PAIRWISE_TESTS = [
    ("LightGBM", "Ridge_Baseline"),
    ("LightGBM", "Persistence_Naive"),
    ("LightGBM", "MLP_Neural"),
    ("LightGBM", "XGBoost"),
    ("LightGBM", "LightGBM_TelemetryOnly"),
    ("LightGBM", "Persistence_Orbital"),
    ("MLP_Neural", "Persistence_Orbital"),
    ("XGBoost", "Persistence_Orbital"),
]

ORBIT_STEPS = 18
N_BOOT = 2000


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, peak_power_W: float) -> dict[str, float]:
    """Compute MAE, RMSE, R2, NMAE (% peak), P95/P99 |err|, and mean bias."""
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "n": int(len(y_true)),
        "mae_W": round(mae, 5),
        "rmse_W": round(rmse, 5),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "nmae_pct_peak": round(100.0 * mae / peak_power_W, 4),
        "p95_abs_err_W": round(float(np.percentile(abs_err, 95)), 5),
        "p99_abs_err_W": round(float(np.percentile(abs_err, 99)), 5),
        "bias_W": round(float(np.mean(err)), 5),
    }


def evaluate_regimes(df_pred: pd.DataFrame, peak_power_W: float) -> dict[str, dict]:
    """Evaluate MAE/RMSE/Bias across illumination, transition, and space-weather regimes."""
    y_true = df_pred["y_true"].to_numpy(dtype=float)
    y_prev = df_pred["Total_Solar_Power_W"].to_numpy(dtype=float)
    ae = df_pred["AE"].to_numpy(dtype=float)
    sym_h = df_pred["SYM_H"].to_numpy(dtype=float)

    masks = {
        "Sunlit (y>0.05W)": y_true > 0.05,
        "Eclipse (y<=0.05W)": y_true <= 0.05,
        "Transitions (|dy|>0.5W)": np.abs(y_true - y_prev) > 0.5,
        "Quiet_SW (AE<300 nT)": ae < 300.0,
        "Active_SW (AE>=300 nT)": ae >= 300.0,
        "Moderate_RingCurrent (SYM_H<=-30 nT)": sym_h <= -30.0,
    }
    out: dict[str, dict] = {}
    for reg_name, mask in masks.items():
        if int(mask.sum()) == 0:
            continue
        reg_res = {"n": int(mask.sum())}
        for m in MODELS:
            reg_res[m] = compute_metrics(y_true[mask], df_pred[m].to_numpy(dtype=float)[mask], peak_power_W)
        out[reg_name] = reg_res
    return out


def run_storm_holdout_check(
    feat_df: pd.DataFrame,
    aligned: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    model_results: dict,
    peak_power_W: float,
) -> dict[str, dict]:
    """Train on Quiet May 1-9 (pre-storm) and evaluate on May 10-13 G5 Superstorm."""
    storm_start = pd.Timestamp("2024-05-10 00:00:00+00:00")
    storm_end = pd.Timestamp("2024-05-14 00:00:00+00:00")
    q_tr = feat_df.loc[feat_df.index < storm_start]
    g5_te = feat_df.loc[(feat_df.index >= storm_start) & (feat_df.index < storm_end)]

    hp = model_results["tuned_hyperparameters"]
    lgbm_p = {k: hp["LightGBM"][k] for k in ("num_leaves", "max_depth", "learning_rate", "colsample_bytree", "reg_lambda")}
    xgb_p = {k: hp["XGBoost"][k] for k in ("max_depth", "colsample_bytree", "reg_lambda")}
    pipes = build_pipelines(lgbm_p, hp["LightGBM"]["n_estimators"], xgb_p, hp["XGBoost"]["n_estimators"], hp["MLP_Neural"]["alpha"])

    y_tr = q_tr["target_power_t_plus_1"].to_numpy(dtype=float)
    y_te = g5_te["target_power_t_plus_1"].to_numpy(dtype=float)

    preds = {
        "Persistence_Naive": g5_te["Total_Solar_Power_W"].to_numpy(dtype=float),
        "Persistence_Orbital": orbital_persistence_pred(g5_te.index, aligned, horizon_steps=1),
    }
    for name, (pipe, grp) in pipes.items():
        cols = feature_groups[grp]
        pipe.fit(q_tr[cols], y_tr)
        preds[name] = pipe.predict(g5_te[cols])

    return {
        "train_quiet_rows": int(len(q_tr)),
        "train_quiet_sym_h_min": round(float(q_tr["SYM_H"].min()), 2),
        "test_g5_storm_rows": int(len(g5_te)),
        "test_g5_sym_h_min": round(float(g5_te["SYM_H"].min()), 2),
        "test_g5_ae_max": round(float(g5_te["AE"].max()), 2),
        "metrics": {m: compute_metrics(y_te, preds[m], peak_power_W) for m in MODELS},
    }


def compute_shap_importance(test_df: pd.DataFrame, feature_groups: dict[str, list[str]]) -> dict:
    """Compute LightGBM TreeExplainer SHAP values on the Holdout Test set."""
    with IN_LGBM_PKL.open("rb") as f:
        pipe = pickle.load(f)
    full_cols = feature_groups["full_selected"]
    X_test_imp = pd.DataFrame(pipe.named_steps["imputer"].transform(test_df[full_cols]), columns=full_cols, index=test_df.index)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    sv = np.asarray(explainer.shap_values(X_test_imp), dtype=float)
    mean_abs = np.abs(sv).mean(axis=0)

    sw_set = set(feature_groups["space_weather_only"])
    orb_set = {"orb_sin", "orb_cos", "utc_hour_sin", "utc_hour_cos"}

    rows = []
    for feat, val in zip(full_cols, mean_abs):
        cat = "Orbital / Temporal" if feat in orb_set else ("Space Weather" if feat in sw_set else "Telemetry Dynamics")
        rows.append({"feature": feat, "mean_abs_shap_W": round(float(val), 6), "category": cat})
    rows.sort(key=lambda r: r["mean_abs_shap_W"], reverse=True)

    total_shap = sum(r["mean_abs_shap_W"] for r in rows) or 1.0
    cat_shares: dict[str, float] = {}
    for r in rows:
        cat_shares[r["category"]] = cat_shares.get(r["category"], 0.0) + r["mean_abs_shap_W"]
    cat_pct = {k: round(100.0 * v / total_shap, 2) for k, v in cat_shares.items()}

    return {
        "n_test": int(len(X_test_imp)),
        "top_12_features": rows[:12],
        "all_features_ranked": rows,
        "category_mean_abs_shap_share_pct": cat_pct,
    }


def diebold_mariano_hac(e_a: np.ndarray, e_b: np.ndarray, loss: str = "sq", max_lag: int = ORBIT_STEPS) -> dict[str, float]:
    """Two-sided Diebold-Mariano test with Newey-West Bartlett HAC variance & HLN adjustment."""
    d = (e_a ** 2 - e_b ** 2) if loss == "sq" else (np.abs(e_a) - np.abs(e_b))
    n = len(d)
    d_bar = float(np.mean(d))
    dc = d - d_bar

    gamma0 = float(np.dot(dc, dc) / n)
    hac_var = gamma0
    for k in range(1, max_lag + 1):
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / n)
        weight = 1.0 - k / (max_lag + 1.0)
        hac_var += 2.0 * weight * gamma_k
    hac_var = max(hac_var, 1e-18)

    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment for h=1
    hln = float(np.sqrt((n - 1.0) / n))
    dm_stat = hln * d_bar / np.sqrt(hac_var / n)
    p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))
    return {
        "mean_loss_diff": round(d_bar, 6),
        "dm_stat": round(float(dm_stat), 4),
        "p_value": float(p_val),
        "significant_p_lt_0_05": bool(p_val < 0.05),
        "significant_p_lt_0_01": bool(p_val < 0.01),
    }


def circular_block_indices(n: int, block_len: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Generate (n_boot, n) circular moving-block bootstrap index matrix."""
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(n_boot, n_blocks * block_len)[:, :n]


def run_statistical_validation(df_test: pd.DataFrame) -> tuple[dict[str, dict], list[dict]]:
    """Run individual model block-bootstrap CIs, pairwise DM tests, and paired bootstrap CIs."""
    n = len(df_test)
    rng = np.random.default_rng(SEED)
    boot_idx = circular_block_indices(n, block_len=ORBIT_STEPS, n_boot=N_BOOT, rng=rng)
    y_true = df_test["y_true"].to_numpy(dtype=float)

    errs = {m: df_test[m].to_numpy(dtype=float) - y_true for m in MODELS}
    abs_errs = {m: np.abs(e) for m, e in errs.items()}
    sq_errs = {m: e ** 2 for m, e in errs.items()}

    # Individual model 95% block-bootstrap CIs (for Fig 05 error bars)
    model_cis: dict[str, dict] = {}
    for m in MODELS:
        mae_b = abs_errs[m][boot_idx].mean(axis=1)
        rmse_b = np.sqrt(sq_errs[m][boot_idx].mean(axis=1))
        model_cis[m] = {
            "mae_W": round(float(abs_errs[m].mean()), 5),
            "mae_ci95": [round(float(np.percentile(mae_b, 2.5)), 5), round(float(np.percentile(mae_b, 97.5)), 5)],
            "rmse_W": round(float(np.sqrt(sq_errs[m].mean())), 5),
            "rmse_ci95": [round(float(np.percentile(rmse_b, 2.5)), 5), round(float(np.percentile(rmse_b, 97.5)), 5)],
        }

    # Pairwise DM + Paired Circular Block Bootstrap + Practical Significance
    n13_lag = int(np.floor(n ** (1.0 / 3.0)))
    pairwise_out: list[dict] = []
    for mod_a, mod_b in PAIRWISE_TESTS:
        ea, eb = errs[mod_a], errs[mod_b]
        dm_mse_orb = diebold_mariano_hac(ea, eb, loss="sq", max_lag=ORBIT_STEPS)
        dm_mae_orb = diebold_mariano_hac(ea, eb, loss="abs", max_lag=ORBIT_STEPS)
        dm_mse_n13 = diebold_mariano_hac(ea, eb, loss="sq", max_lag=n13_lag)
        dm_mae_n13 = diebold_mariano_hac(ea, eb, loss="abs", max_lag=n13_lag)

        mae_a_b = abs_errs[mod_a][boot_idx].mean(axis=1)
        mae_b_b = abs_errs[mod_b][boot_idx].mean(axis=1)
        d_mae_b = mae_a_b - mae_b_b

        rmse_a_b = np.sqrt(sq_errs[mod_a][boot_idx].mean(axis=1))
        rmse_b_b = np.sqrt(sq_errs[mod_b][boot_idx].mean(axis=1))
        d_rmse_b = rmse_a_b - rmse_b_b

        mae_a, mae_b = float(abs_errs[mod_a].mean()), float(abs_errs[mod_b].mean())
        rmse_a, rmse_b = float(np.sqrt(sq_errs[mod_a].mean())), float(np.sqrt(sq_errs[mod_b].mean()))
        d_abs = abs_errs[mod_a] - abs_errs[mod_b]
        cohen_d_abs = float(np.mean(d_abs) / (np.std(d_abs, ddof=1) + 1e-12))

        pairwise_out.append({
            "pair": f"{mod_a} vs {mod_b}",
            "model_a": mod_a,
            "model_b": mod_b,
            "delta_mae_W": round(mae_a - mae_b, 5),
            "delta_mae_ci95_W": [round(float(np.percentile(d_mae_b, 2.5)), 5), round(float(np.percentile(d_mae_b, 97.5)), 5)],
            "delta_rmse_W": round(rmse_a - rmse_b, 5),
            "delta_rmse_ci95_W": [round(float(np.percentile(d_rmse_b, 2.5)), 5), round(float(np.percentile(d_rmse_b, 97.5)), 5)],
            "rel_mae_reduction_pct": round(100.0 * (mae_b - mae_a) / mae_b, 2),
            "rel_rmse_reduction_pct": round(100.0 * (rmse_b - rmse_a) / rmse_b, 2),
            "cohens_d_abs_loss": round(cohen_d_abs, 4),
            "dm_mse_lag18": dm_mse_orb,
            "dm_mae_lag18": dm_mae_orb,
            "dm_mse_lag11_n13": dm_mse_n13,
            "dm_mae_lag11_n13": dm_mae_n13,
        })

    return model_cis, pairwise_out


def make_fig05(model_cis: dict, model_results: dict) -> None:
    """Fig 05: Model RMSE/MAE with 95% block-bootstrap CIs, Multi-Horizon Skill, and Latency/Size Trade-off."""
    apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0))

    # A: Holdout Test RMSE & MAE (ordered from best to worst RMSE)
    order = sorted(MODELS, key=lambda m: model_cis[m]["rmse_W"])
    y_pos = np.arange(len(order))
    rmses = np.array([model_cis[m]["rmse_W"] for m in order])
    maes = np.array([model_cis[m]["mae_W"] for m in order])
    rmse_err = np.array([
        [model_cis[m]["rmse_W"] - model_cis[m]["rmse_ci95"][0] for m in order],
        [model_cis[m]["rmse_ci95"][1] - model_cis[m]["rmse_W"] for m in order],
    ])
    mae_err = np.array([
        [model_cis[m]["mae_W"] - model_cis[m]["mae_ci95"][0] for m in order],
        [model_cis[m]["mae_ci95"][1] - model_cis[m]["mae_W"] for m in order],
    ])

    cap = 0.56
    rmses_plot = np.minimum(rmses, cap - 0.015)
    maes_plot = np.minimum(maes, cap - 0.015)
    rmse_err_plot = np.where(rmses[None, :] > cap, 0.0, rmse_err)
    mae_err_plot = np.where(maes[None, :] > cap, 0.0, mae_err)

    axes[0].barh(y_pos - 0.18, rmses_plot, height=0.34, xerr=rmse_err_plot, capsize=3, color=PALETTE["navy"], alpha=0.92, label="RMSE (W)")
    axes[0].barh(y_pos + 0.18, maes_plot, height=0.34, xerr=mae_err_plot, capsize=3, color=PALETTE["cyan"], alpha=0.90, label="MAE (W)")
    for i, m in enumerate(order):
        if rmses[i] > cap:
            axes[0].text(cap - 0.025, i - 0.18, f"Off-scale: {rmses[i]:.2f} W //", va="center", ha="right", fontsize=8.0, color="white", fontweight="bold")
            axes[0].text(cap - 0.025, i + 0.18, f"Off-scale: {maes[i]:.2f} W //", va="center", ha="right", fontsize=8.0, color=PALETTE["navy"], fontweight="bold")
        else:
            hi = model_cis[m]["rmse_ci95"][1]
            axes[0].text(hi + 0.012, i - 0.16, f"{rmses[i]:.3f}", va="center", fontsize=8.0, color=PALETTE["navy"], fontweight="bold")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([m.replace("_", "\n") if len(m) > 16 else m for m in order], fontsize=8.3)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, cap + 0.14)
    axes[0].set_xlabel("Holdout Test Error (W, 95% Block-Bootstrap CI)")
    axes[0].set_title("A. Test Error Comparison (5-Min Horizon)")
    axes[0].legend(loc="upper right")

    # B: Multi-horizon skill decay (t+1=5m, t+3=15m, t+18=90m)
    mh = model_results["multi_horizon_test_skill"]
    h_keys = ["t_plus_1_5min", "t_plus_3_15min", "t_plus_18_90min"]
    h_labels = ["5 min\n(t+1)", "15 min\n(t+3)", "90 min\n(t+18, 1 Orbit)"]
    x_h = np.arange(len(h_keys))
    style_map = [
        ("MLP_Neural", PALETTE["emerald"], "o", "-"),
        ("XGBoost", PALETTE["cyan"], "s", "-"),
        ("LightGBM", PALETTE["navy"], "^", "-"),
        ("Persistence_Orbital", PALETTE["amber"], "D", "--"),
        ("Ridge_Baseline", PALETTE["muted"], "v", "-."),
        ("Persistence_Naive", PALETTE["coral"], "x", ":"),
    ]
    for nm, clr, mk, ls in style_map:
        vals = [mh[hk][nm]["rmse_W"] for hk in h_keys]
        axes[1].plot(x_h, vals, marker=mk, color=clr, ls=ls, lw=1.7, ms=6, label=nm)
    axes[1].set_xticks(x_h)
    axes[1].set_xticklabels(h_labels, fontsize=8.8)
    axes[1].set_ylabel("Test RMSE (W)")
    axes[1].set_ylim(0, 0.66)
    axes[1].text(
        0.03, 0.96, "Persist_Naive (off-scale):\n1.41 W (5m), 2.51 W (15m)",
        transform=axes[1].transAxes, va="top", ha="left",
        fontsize=8.0, color=PALETTE["coral"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["bg_tint"], edgecolor=PALETTE["coral"]),
    )
    axes[1].set_title("B. Multi-Horizon Forecast Skill (5–90 Min)")
    axes[1].legend(loc="upper right", fontsize=7.6)

    # C: Operational Trade-Off (Test RMSE vs Inference Latency, bubble ~ Model Size)
    prof = model_results["operational_profiling"]
    non_naive = [m for m in MODELS if m != "Persistence_Naive"]
    for m in non_naive:
        lat = prof[m]["inference_latency_us_per_sample"]
        rmse = model_cis[m]["rmse_W"]
        kb = prof[m]["model_size_kb"]
        sz = max(45.0, min(420.0, 25.0 + kb * 0.35))
        clr = PALETTE["emerald"] if m == "MLP_Neural" else (PALETTE["cyan"] if "XGB" in m else (PALETTE["navy"] if "LGBM" in m or "LightGBM" in m else PALETTE["amber"]))
        axes[2].scatter(lat, rmse, s=sz, color=clr, alpha=0.82, edgecolors=PALETTE["navy"], lw=0.9)
    offsets = {
        "MLP_Neural": (0.28, -0.012, "left"),
        "XGBoost": (0.30, -0.015, "left"),
        "LightGBM_TelemetryOnly": (-0.05, -0.048, "center"),
        "LightGBM": (0.0, 0.032, "center"),
        "Persistence_Orbital": (0.18, 0.018, "left"),
        "Ridge_Baseline": (0.25, -0.015, "left"),
    }
    for m in non_naive:
        lat = prof[m]["inference_latency_us_per_sample"]
        rmse = model_cis[m]["rmse_W"]
        kb = prof[m]["model_size_kb"]
        dx, dy, ha_align = offsets.get(m, (0.2, 0.01, "left"))
        short = m.replace("Persistence_", "Persist_").replace("_TelemetryOnly", "_Tel")
        axes[2].text(lat + dx, rmse + dy, f"{short}\n({kb:.0f} KB)", fontsize=7.8, ha=ha_align, color=PALETTE["navy"])
    axes[2].set_xlabel("Batch Inference Latency (μs / sample)")
    axes[2].set_ylabel("Holdout Test RMSE (W)")
    axes[2].set_xlim(-0.4, 6.8)
    axes[2].set_ylim(0.14, 0.53)
    axes[2].set_title("C. Accuracy vs. Latency & Footprint")

    fig.tight_layout()
    save_fig(fig, FIG_COMPARE)


def make_fig06(df_test: pd.DataFrame, regimes: dict, storm_res: dict) -> None:
    """Fig 06: 6-Orbit Tracking Zoom, Residuals, Regime Breakdown, and G5 Storm Generalization."""
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2))

    # A: 6-orbit zoom (~9 hours = 108 steps) on Test May 25 14:00 - 23:00 (contains ingress edge!)
    z0, z1 = pd.Timestamp("2024-05-25 14:00:00+00:00"), pd.Timestamp("2024-05-25 23:00:00+00:00")
    sub = df_test.loc[(df_test.index >= z0) & (df_test.index <= z1)]
    axes[0, 0].plot(sub.index, sub["y_true"], color=PALETTE["navy"], lw=2.0, label="Actual Power (y_true)")
    axes[0, 0].plot(sub.index, sub["MLP_Neural"], color=PALETTE["emerald"], lw=1.4, label="MLP_Neural")
    axes[0, 0].plot(sub.index, sub["XGBoost"], color=PALETTE["cyan"], lw=1.2, ls="--", label="XGBoost")
    axes[0, 0].plot(sub.index, sub["LightGBM"], color=PALETTE["coral"], lw=1.1, ls=":", label="LightGBM")
    axes[0, 0].set_ylabel("Solar Power P(t+5m) [W]")
    axes[0, 0].set_title("A. 6-Orbit Holdout Tracking Zoom (May 25, 14:00–23:00 UTC)")
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0, 0].legend(loc="upper right", ncol=2, fontsize=8.0)

    # B: Residual distribution (y_pred - y_true) on Test
    bins = np.linspace(-0.75, 0.75, 45)
    for m, clr, ls in [
        ("MLP_Neural", PALETTE["emerald"], "-"),
        ("XGBoost", PALETTE["cyan"], "-"),
        ("LightGBM", PALETTE["navy"], "--"),
        ("Ridge_Baseline", PALETTE["amber"], ":"),
    ]:
        res = df_test[m].to_numpy(dtype=float) - df_test["y_true"].to_numpy(dtype=float)
        axes[0, 1].hist(np.clip(res, -0.74, 0.74), bins=bins, density=True, histtype="step", lw=1.6, ls=ls, color=clr, label=m)
    axes[0, 1].axvline(0.0, color=PALETTE["slate"], lw=0.9, ls="--")
    axes[0, 1].set_xlabel("Prediction Error (ŷ - y) [W, clipped ±0.75 W]")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_title("B. Holdout Test Residual Distribution")
    axes[0, 1].legend(loc="upper right", fontsize=8.2)

    # C: Regime-stratified Test RMSE
    reg_keys = [
        ("Sunlit (y>0.05W)", "Sunlit"),
        ("Eclipse (y<=0.05W)", "Eclipse"),
        ("Transitions (|dy|>0.5W)", "Eclipse\nTransitions"),
        ("Quiet_SW (AE<300 nT)", "Quiet SW\n(AE<300)"),
        ("Active_SW (AE>=300 nT)", "Active SW\n(AE≥300)"),
    ]
    comp_models = [
        ("MLP_Neural", PALETTE["emerald"]),
        ("XGBoost", PALETTE["cyan"]),
        ("LightGBM", PALETTE["navy"]),
        ("Persistence_Orbital", PALETTE["amber"]),
        ("Ridge_Baseline", PALETTE["muted"]),
    ]
    x_r = np.arange(len(reg_keys))
    w = 0.15
    for j, (m, clr) in enumerate(comp_models):
        vals = [regimes[rk][m]["rmse_W"] for rk, _ in reg_keys]
        axes[1, 0].bar(x_r + (j - 2) * w, vals, width=w, color=clr, label=m)
    axes[1, 0].set_xticks(x_r)
    axes[1, 0].set_xticklabels([lbl for _, lbl in reg_keys], fontsize=8.5)
    axes[1, 0].set_ylabel("Test RMSE (W)")
    axes[1, 0].set_ylim(0, 0.62)
    axes[1, 0].set_title("C. Regime-Stratified Test Error Breakdown")
    axes[1, 0].legend(loc="upper right", ncol=2, fontsize=7.8)

    # D: G5 Superstorm Generalization Check (Quiet May 1-9 Train -> May 10-13 G5 Storm Test)
    storm_models = ["XGBoost", "LightGBM", "LightGBM_TelemetryOnly", "Persistence_Orbital", "Ridge_Baseline", "MLP_Neural"]
    sm = storm_res["metrics"]
    y_s = np.arange(len(storm_models))
    rmses_s = [sm[m]["rmse_W"] for m in storm_models]
    maes_s = [sm[m]["mae_W"] for m in storm_models]
    bar_colors = [PALETTE["coral"] if m == "MLP_Neural" else (PALETTE["cyan"] if "XGB" in m else PALETTE["navy"]) for m in storm_models]
    axes[1, 1].barh(y_s - 0.17, rmses_s, height=0.33, color=bar_colors, alpha=0.90, label="G5 Storm RMSE (W)")
    axes[1, 1].barh(y_s + 0.17, maes_s, height=0.33, color=PALETTE["amber"], alpha=0.88, label="G5 Storm MAE (W)")
    for i, m in enumerate(storm_models):
        axes[1, 1].text(rmses_s[i] + 0.015, i - 0.14, f"{rmses_s[i]:.3f} W", va="center", fontsize=8.2, fontweight="bold", color=bar_colors[i])
    axes[1, 1].set_yticks(y_s)
    axes[1, 1].set_yticklabels([m.replace("_TelemetryOnly", "\n(Tel Only)") for m in storm_models], fontsize=8.3)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlim(0, max(rmses_s) * 1.20)
    axes[1, 1].set_xlabel("Out-of-Sample Error on May 10–13 G5 Storm (W)")
    axes[1, 1].set_title("D. Storm Generalization (Quiet Train → G5 Storm SYM_H=-497 nT)")
    axes[1, 1].legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, FIG_DIAG)


def make_fig07(shap_info: dict, pairwise_out: list[dict]) -> None:
    """Fig 07: LightGBM Test SHAP Top-12 Importance & Paired Block-Bootstrap/DM Forest Plot."""
    apply_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # A: Top-12 Test SHAP
    top12 = shap_info["top_12_features"][::-1]
    feats = [r["feature"] for r in top12]
    vals = [r["mean_abs_shap_W"] for r in top12]
    cat_color = {
        "Orbital / Temporal": PALETTE["navy"],
        "Telemetry Dynamics": PALETTE["cyan"],
        "Space Weather": PALETTE["coral"],
    }
    colors = [cat_color[r["category"]] for r in top12]
    y_f = np.arange(len(feats))
    ax1.barh(y_f, vals, height=0.62, color=colors, alpha=0.92)
    for i, v in enumerate(vals):
        ax1.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.0, color=PALETTE["navy"])
    ax1.set_yticks(y_f)
    ax1.set_yticklabels(feats, fontsize=8.4)
    ax1.set_xlim(0, max(vals) * 1.18)
    ax1.set_xlabel("Mean |SHAP Value| on Holdout Test (W)")
    ax1.set_title("A. LightGBM Test SHAP Top-12 Feature Drivers")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["navy"], label="Orbital / Temporal"),
        Patch(facecolor=PALETTE["cyan"], label="Telemetry Dynamics"),
        Patch(facecolor=PALETTE["coral"], label="Space Weather"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.98, 0.34), fontsize=8.2)

    shares = shap_info["category_mean_abs_shap_share_pct"]
    share_txt = (
        "Total |SHAP| Share (30 features):\n"
        f"• Orbital / Time: {shares.get('Orbital / Temporal', 0):.1f}%\n"
        f"• Telemetry Dyn.: {shares.get('Telemetry Dynamics', 0):.1f}%\n"
        f"• Space Weather: {shares.get('Space Weather', 0):.1f}%"
    )
    ax1.text(
        0.46, 0.06, share_txt, transform=ax1.transAxes, fontsize=8.4, va="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["bg_tint"], edgecolor=PALETTE["grid"]),
        color=PALETTE["navy"],
    )

    # B: Forest Plot of ΔMAE (95% Block-Bootstrap CI) + DM p-value
    plot_pairs = [
        p for p in pairwise_out
        if p["pair"] in {
            "LightGBM vs Ridge_Baseline",
            "LightGBM vs Persistence_Naive",
            "LightGBM vs Persistence_Orbital",
            "LightGBM vs MLP_Neural",
            "LightGBM vs XGBoost",
            "LightGBM vs LightGBM_TelemetryOnly",
            "MLP_Neural vs Persistence_Orbital",
        }
    ]
    y_p = np.arange(len(plot_pairs))
    for i, p in enumerate(plot_pairs):
        d = p["delta_mae_W"]
        lo, hi = p["delta_mae_ci95_W"]
        p_dm = p["dm_mae_lag18"]["p_value"]
        clr = PALETTE["emerald"] if hi < 0 else (PALETTE["coral"] if lo > 0 else PALETTE["muted"])
        ax2.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=clr, ecolor=clr, elinewidth=2.0, capsize=4, ms=6.5)
        p_str = f"p={p_dm:.1e}" if p_dm < 1e-3 else f"p={p_dm:.3f}"
        ax2.text(hi + 0.015, i, f"{d:+.4f} W ({p_str})", va="center", fontsize=8.1, color=PALETTE["navy"])
    ax2.axvline(0.0, color=PALETTE["slate"], ls="--", lw=1.0)
    ax2.set_yticks(y_p)
    ax2.set_yticklabels([p["pair"].replace("_", " ").replace(" vs ", "\nvs ") for p in plot_pairs], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.52, 0.26)
    ax2.set_xlabel("ΔMAE = MAE(A) − MAE(B) [W, < 0 favors Model A; 95% Block-Boot CI]")
    ax2.set_title("B. Statistical Validation (DM Test & 2,000x Block-Bootstrap)")

    fig.tight_layout()
    save_fig(fig, FIG_SHAP_STAT)


def main() -> None:
    feat_df = pd.read_csv(IN_FEATURES, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    aligned = pd.read_csv(IN_ALIGNED, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    feature_report = json.loads(IN_FEATURE_REPORT.read_text(encoding="utf-8"))
    model_results = json.loads(IN_MODEL_RESULTS.read_text(encoding="utf-8"))

    df_val = pd.read_csv(IN_VAL_PREDS, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df_test = pd.read_csv(IN_TEST_PREDS, parse_dates=["timestamp"]).set_index("timestamp").sort_index()

    # Peak power capacity from training split (no test leakage)
    val_start = pd.Timestamp("2024-05-19 00:00:00+00:00")
    peak_power_W = float(feat_df.loc[feat_df.index < val_start, "Total_Solar_Power_W"].max())

    val_metrics = {m: compute_metrics(df_val["y_true"].to_numpy(), df_val[m].to_numpy(), peak_power_W) for m in MODELS}
    test_metrics = {m: compute_metrics(df_test["y_true"].to_numpy(), df_test[m].to_numpy(), peak_power_W) for m in MODELS}
    test_regimes = evaluate_regimes(df_test, peak_power_W)
    val_regimes = evaluate_regimes(df_val, peak_power_W)

    storm_res = run_storm_holdout_check(feat_df, aligned, feature_report["feature_groups"], model_results, peak_power_W)
    shap_info = compute_shap_importance(feat_df.loc[df_test.index], feature_report["feature_groups"])
    model_cis, pairwise_out = run_statistical_validation(df_test)

    stat_payload = {
        "peak_power_ref_train_W": round(peak_power_W, 5),
        "bootstrap_config": {"n_resamples": N_BOOT, "block_length_steps": ORBIT_STEPS, "block_length_min": ORBIT_STEPS * 5, "seed": SEED},
        "dm_config": {"primary_hac_lag": ORBIT_STEPS, "cube_root_lag": int(np.floor(len(df_test) ** (1.0 / 3.0))), "hln_small_sample_adjusted": True},
        "validation_metrics_full": val_metrics,
        "test_metrics_full": test_metrics,
        "test_individual_block_bootstrap_ci95": model_cis,
        "test_regime_stratified": test_regimes,
        "validation_regime_stratified": val_regimes,
        "storm_window_out_of_sample_check": storm_res,
        "shap_interpretability_lgbm_test": shap_info,
        "pairwise_statistical_validation": pairwise_out,
    }
    OUT_STAT.write_text(json.dumps(stat_payload, indent=2), encoding="utf-8")

    make_fig05(model_cis, model_results)
    make_fig06(df_test, test_regimes, storm_res)
    make_fig07(shap_info, pairwise_out)

    print("[evaluation] Test Full Metrics & 95% Block-Bootstrap CIs:")
    for m in MODELS:
        tm = test_metrics[m]
        ci = model_cis[m]
        print(f"  {m:23s} | RMSE={tm['rmse_W']:.4f} {ci['rmse_ci95']} | MAE={tm['mae_W']:.4f} {ci['mae_ci95']} | NMAE={tm['nmae_pct_peak']:.2f}% | P99={tm['p99_abs_err_W']:.3f}")
    print("[evaluation] Pairwise Statistical Validation (Test N=1439, Block=18, HAC Lag=18):")
    for p in pairwise_out:
        print(f"  {p['pair']:35s} | dMAE={p['delta_mae_W']:+.4f} {p['delta_mae_ci95_W']} p_DM={p['dm_mae_lag18']['p_value']:.2e} | dRMSE={p['delta_rmse_W']:+.4f} p_DM={p['dm_mse_lag18']['p_value']:.2e}")
    print(f"[evaluation] Saved -> {OUT_STAT}")
    print(f"[evaluation] Figures -> {FIG_COMPARE.name}, {FIG_DIAG.name}, {FIG_SHAP_STAT.name}")


if __name__ == "__main__":
    main()
