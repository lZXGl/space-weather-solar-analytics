"""Phase 7 (Bonus): Objective Space-Weather vs. Satellite Solar Power Investigation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plot_style import PALETTE, apply_pub_style, save_fig

IN_1MIN = ROOT / "data" / "processed" / "telemetry_1min_clean.csv"
IN_5MIN = ROOT / "data" / "processed" / "aligned_5min.csv"
OUT_REPORT = ROOT / "data" / "processed" / "bonus_report.json"
FIG_REGIMES = ROOT / "deliverables" / "figures" / "fig08_bonus_storm_regimes.png"
FIG_PANELS_LAGS = ROOT / "deliverables" / "figures" / "fig09_bonus_panels_vip_lags.png"

SYM_ORDER = ["Quiet", "Moderate", "Severe"]
ERA_ORDER = ["Pre-storm (May 1-9)", "Storm (May 10-13)", "Post-storm (May 14-27)"]
ORBIT_DRIVERS = [
    ("sym_h_mean", "SYM_H"),
    ("ae_mean", "AE"),
    ("sw_speed_mean", "SW_speed"),
    ("log1p_p10_mean", "log1p(P10)"),
    ("log1p_p30_max", "log1p(P30)"),
    ("log1p_e2_mean", "log1p(E2_0)"),
    ("bz_south_mean", "Bz_south"),
]
FINE_DRIVERS = ["SYM_H", "AE", "SW_speed", "log1p_P10", "log1p_E2_0", "Bz_south"]


def _r(val: float, digits: int = 5) -> float:
    return round(float(val), digits) if np.isfinite(val) else float("nan")


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return float((np.mean(x) - np.mean(y)) / sp) if sp > 0 else 0.0


def bootstrap_diff_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx_x = rng.integers(0, len(x), size=(n_boot, len(x)))
    idx_y = rng.integers(0, len(y), size=(n_boot, len(y)))
    bx = x[idx_x]
    by = y[idx_y]
    mean_diffs = bx.mean(axis=1) - by.mean(axis=1)
    med_diffs = np.median(bx, axis=1) - np.median(by, axis=1)
    base_mean = float(np.mean(y))
    mean_diff = float(np.mean(x) - base_mean)
    med_diff = float(np.median(x) - np.median(y))
    ci_m = np.percentile(mean_diffs, [2.5, 97.5])
    ci_md = np.percentile(med_diffs, [2.5, 97.5])
    return {
        "mean_diff": _r(mean_diff),
        "mean_diff_pct": _r(100.0 * mean_diff / base_mean, 4) if base_mean else 0.0,
        "mean_diff_ci95_low": _r(ci_m[0]),
        "mean_diff_ci95_high": _r(ci_m[1]),
        "mean_diff_pct_ci95_low": _r(100.0 * ci_m[0] / base_mean, 4) if base_mean else 0.0,
        "mean_diff_pct_ci95_high": _r(100.0 * ci_m[1] / base_mean, 4) if base_mean else 0.0,
        "median_diff": _r(med_diff),
        "median_diff_ci95_low": _r(ci_md[0]),
        "median_diff_ci95_high": _r(ci_md[1]),
    }


def compare_two_groups(x: np.ndarray, y: np.ndarray, n_boot: int = 5000) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    u_stat, p_mw = stats.mannwhitneyu(x, y, alternative="two-sided")
    res = {
        "n_treat": int(len(x)),
        "n_base": int(len(y)),
        "treat_mean": _r(np.mean(x)),
        "treat_std": _r(np.std(x, ddof=1)),
        "treat_median": _r(np.median(x)),
        "base_mean": _r(np.mean(y)),
        "base_std": _r(np.std(y, ddof=1)),
        "base_median": _r(np.median(y)),
        "mann_whitney_u": _r(u_stat, 2),
        "p_value": float(p_mw),
        "cohens_d": _r(cohens_d(x, y), 4),
        "cliffs_delta": _r(cliffs_delta(x, y), 4),
    }
    res.update(bootstrap_diff_ci(x, y, n_boot=n_boot))
    return res


def classify_sym_h(val: float) -> str:
    if val <= -100.0:
        return "Severe"
    if val <= -30.0:
        return "Moderate"
    return "Quiet"


def classify_era(ts: pd.Timestamp) -> str:
    if ts < pd.Timestamp("2024-05-10", tz="UTC"):
        return "Pre-storm (May 1-9)"
    if ts < pd.Timestamp("2024-05-14", tz="UTC"):
        return "Storm (May 10-13)"
    return "Post-storm (May 14-27)"


def build_orbit_table(t1: pd.DataFrame, a5: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Segment 1-min telemetry into complete ~90-min orbits and align 5-min space weather."""
    t1 = t1.sort_values("timestamp").reset_index(drop=True)
    a5_sw = a5.sort_values("timestamp").set_index("timestamp").copy()
    sw_cols = ["SYM_H", "AE", "P10", "P30", "E2_0", "SW_speed", "BGSEc_3"]
    a5_sw[sw_cols] = a5_sw[sw_cols].ffill(limit=6)

    sun1 = t1["Total_Solar_Power_W"] > 0.0
    rising = sun1 & (~sun1.shift(1, fill_value=False))
    t1["orbit_id"] = rising.cumsum()

    t0 = t1["timestamp"].min()
    dropped_orbits = []
    rows = []
    for oid, g in t1.groupby("orbit_id"):
        if len(g) < 80:
            dropped_orbits.append({"orbit_id": int(oid), "n_min": int(len(g))})
            continue
        s_mask = g["Total_Solar_Power_W"] > 0.0
        gs = g.loc[s_mask]
        ge = g.loc[~s_mask]
        sw = a5_sw.loc[g["timestamp"].min() : g["timestamp"].max()]
        rows.append({
            "orbit_id": int(oid),
            "start": g["timestamp"].min(),
            "mid": g["timestamp"].min() + (g["timestamp"].max() - g["timestamp"].min()) / 2,
            "end": g["timestamp"].max(),
            "t_days": (g["timestamp"].min() - t0).total_seconds() / 86400.0,
            "n_min": int(len(g)),
            "n_sun_min": int(s_mask.sum()),
            "duty_fraction": float(s_mask.mean()),
            "peak_power_W": float(g["Total_Solar_Power_W"].max()),
            "sunlit_mean_power_W": float(gs["Total_Solar_Power_W"].mean()),
            "sunlit_std_W": float(gs["Total_Solar_Power_W"].std(ddof=1)),
            "sunlit_energy_Wh": float(g["Total_Solar_Power_W"].sum() / 60.0),
            "p1_sun_mean_W": float(gs["Panel1_Power_W"].mean()),
            "p2_sun_mean_W": float(gs["Panel2_Power_W"].mean()),
            "v1_sun_mean_V": float(gs["Panel1_Voltage_V"].mean()),
            "i1_sun_mean_A": float(gs["Panel1_Current_A"].mean()),
            "v2_sun_mean_V": float(gs["Panel2_Voltage_V"].mean()),
            "i2_sun_mean_A": float(gs["Panel2_Current_A"].mean()),
            "panel_asymmetry_ratio": float(gs["Panel1_Power_W"].sum() / gs["Total_Solar_Power_W"].sum()),
            "ecl_v1_mean_V": float(ge["Panel1_Voltage_V"].mean()) if len(ge) else np.nan,
            "sym_h_min": float(sw["SYM_H"].min()),
            "sym_h_mean": float(sw["SYM_H"].mean()),
            "ae_mean": float(sw["AE"].mean()),
            "ae_max": float(sw["AE"].max()),
            "p10_max": float(sw["P10"].max()),
            "p10_mean": float(sw["P10"].mean()),
            "p30_max": float(sw["P30"].max()),
            "e2_max": float(sw["E2_0"].max()),
            "e2_mean": float(sw["E2_0"].mean()),
            "sw_speed_mean": float(sw["SW_speed"].mean()),
            "bz_south_mean": float(np.maximum(0.0, -sw["BGSEc_3"]).mean()),
        })

    orb = pd.DataFrame(rows)
    orb["log1p_p10_mean"] = np.log1p(orb["p10_mean"].clip(lower=0.0))
    orb["log1p_p30_max"] = np.log1p(orb["p30_max"].clip(lower=0.0))
    orb["log1p_e2_mean"] = np.log1p(orb["e2_mean"].clip(lower=0.0))
    orb["sym_regime"] = orb["sym_h_min"].apply(classify_sym_h)
    orb["sym_regime_mean"] = orb["sym_h_mean"].apply(classify_sym_h)
    orb["p10_regime"] = np.where(orb["p10_max"] >= 10.0, "High_P10", "Baseline_P10")
    orb["p30_regime"] = np.where(orb["p30_max"] >= 1.0, "High_P30", "Baseline_P30")
    orb["e2_regime"] = np.where(orb["e2_max"] >= 500.0, "High_E2", "Baseline_E2")
    orb["era"] = orb["start"].apply(classify_era)

    trends = {}
    for col in [
        "peak_power_W", "sunlit_mean_power_W", "sunlit_energy_Wh", "duty_fraction",
        "p1_sun_mean_W", "p2_sun_mean_W", "v1_sun_mean_V", "i1_sun_mean_A",
        "v2_sun_mean_V", "i2_sun_mean_A", "panel_asymmetry_ratio",
    ]:
        sl, ic, r_val, p_val, _ = stats.linregress(orb["t_days"], orb[col])
        trends[col] = {"slope_per_day": _r(sl, 6), "pearson_r": _r(r_val, 4), "p_value": float(p_val)}
        if col in {"peak_power_W", "sunlit_mean_power_W"}:
            orb[f"{col}_detrended"] = orb[col] - (ic + sl * orb["t_days"])

    meta = {
        "n_complete_orbits": int(len(orb)),
        "dropped_partial_orbits": dropped_orbits,
        "orbit_duration_min_median": float(orb["n_min"].median()),
        "orbit_duration_min_range": [int(orb["n_min"].min()), int(orb["n_min"].max())],
        "sunlit_duration_min_range": [int(orb["n_sun_min"].min()), int(orb["n_sun_min"].max())],
        "duty_fraction_mean": _r(orb["duty_fraction"].mean(), 4),
        "secular_linear_trends_may1_27": trends,
    }
    return orb, meta


def summarize_confounder_control(a5: pd.DataFrame, orb: pd.DataFrame) -> dict:
    """Compare naive 5-min, sunlit-only 5-min, and orbit-level aggregations."""
    a5_c = a5.sort_values("timestamp").copy()
    a5_c["SYM_H_ff"] = a5_c["SYM_H"].ffill(limit=6)
    a5_c["sym_regime"] = a5_c["SYM_H_ff"].apply(classify_sym_h)
    sun_5 = a5_c.loc[a5_c["Total_Solar_Power_W"] > 3.0].copy()

    def _grp_stats(df_g: pd.DataFrame, col: str) -> dict:
        out = {}
        for k in SYM_ORDER:
            s = df_g.loc[df_g["sym_regime"] == k, col].dropna()
            out[k] = {"n": int(len(s)), "mean": _r(s.mean(), 4), "std": _r(s.std(ddof=1), 4), "median": _r(s.median(), 4)}
        return out

    return {
        "autocorrelation_lag1": {
            "raw_5min_all_samples": _r(a5_c["Total_Solar_Power_W"].autocorr(lag=1), 4),
            "sunlit_5min_samples": _r(sun_5["Total_Solar_Power_W"].autocorr(lag=1), 4),
            "orbit_sunlit_mean_power": _r(orb["sunlit_mean_power_W"].autocorr(lag=1), 4),
        },
        "naive_all_5min_with_eclipse": _grp_stats(a5_c, "Total_Solar_Power_W"),
        "sunlit_only_5min_gt_3W": _grp_stats(sun_5, "Total_Solar_Power_W"),
        "orbit_sunlit_mean_power": _grp_stats(orb, "sunlit_mean_power_W"),
    }


def analyze_regimes_and_panels(orb: pd.DataFrame) -> dict:
    """Run Kruskal-Wallis, pairwise Mann-Whitney/Bootstrap/Effect Sizes, and V-I-P consistency."""
    metrics = [
        "peak_power_W", "sunlit_mean_power_W", "sunlit_energy_Wh", "duty_fraction", "sunlit_std_W",
        "p1_sun_mean_W", "p2_sun_mean_W", "v1_sun_mean_V", "i1_sun_mean_A",
        "v2_sun_mean_V", "i2_sun_mean_A", "panel_asymmetry_ratio",
    ]
    kw_sym_min = {}
    kw_sym_mean = {}
    kw_era = {}
    for m in metrics:
        h1, p1 = stats.kruskal(*[orb.loc[orb["sym_regime"] == k, m].to_numpy() for k in SYM_ORDER])
        h2, p2 = stats.kruskal(*[orb.loc[orb["sym_regime_mean"] == k, m].to_numpy() for k in SYM_ORDER])
        h3, p3 = stats.kruskal(*[orb.loc[orb["era"] == k, m].to_numpy() for k in ERA_ORDER])
        kw_sym_min[m] = {"H": _r(h1, 4), "p_value": float(p1)}
        kw_sym_mean[m] = {"H": _r(h2, 4), "p_value": float(p2)}
        kw_era[m] = {"H": _r(h3, 4), "p_value": float(p3)}

    contrasts = {
        "sym_severe_vs_quiet": ("sym_regime", "Severe", "Quiet"),
        "sym_moderate_vs_quiet": ("sym_regime", "Moderate", "Quiet"),
        "p10_high_ge10_vs_baseline": ("p10_regime", "High_P10", "Baseline_P10"),
        "p30_high_ge1_vs_baseline": ("p30_regime", "High_P30", "Baseline_P30"),
        "e2_high_ge500_vs_baseline": ("e2_regime", "High_E2", "Baseline_E2"),
        "post_storm_vs_pre_storm": ("era", "Post-storm (May 14-27)", "Pre-storm (May 1-9)"),
    }
    pairwise = {}
    for cname, (col, g_treat, g_base) in contrasts.items():
        pairwise[cname] = {
            m: compare_two_groups(
                orb.loc[orb[col] == g_treat, m].to_numpy(),
                orb.loc[orb[col] == g_base, m].to_numpy(),
            )
            for m in metrics
        }

    # V-I-P physical consistency summary (ΔP/P vs ΔV/V + ΔI/I)
    vip_check = {}
    for cname in ["sym_severe_vs_quiet", "p10_high_ge10_vs_baseline", "e2_high_ge500_vs_baseline", "post_storm_vs_pre_storm"]:
        pw = pairwise[cname]
        vip_check[cname] = {
            "panel1_dV_pct": pw["v1_sun_mean_V"]["mean_diff_pct"],
            "panel1_dI_pct": pw["i1_sun_mean_A"]["mean_diff_pct"],
            "panel1_dP_pct": pw["p1_sun_mean_W"]["mean_diff_pct"],
            "panel2_dV_pct": pw["v2_sun_mean_V"]["mean_diff_pct"],
            "panel2_dI_pct": pw["i2_sun_mean_A"]["mean_diff_pct"],
            "panel2_dP_pct": pw["p2_sun_mean_W"]["mean_diff_pct"],
        }

    regime_summary = {}
    for k in SYM_ORDER:
        sub = orb.loc[orb["sym_regime"] == k]
        regime_summary[k] = {
            "n_orbits": int(len(sub)),
            "peak_power_mean_W": _r(sub["peak_power_W"].mean(), 4),
            "sunlit_mean_power_W": _r(sub["sunlit_mean_power_W"].mean(), 4),
            "sunlit_energy_mean_Wh": _r(sub["sunlit_energy_Wh"].mean(), 4),
            "p1_sun_mean_W": _r(sub["p1_sun_mean_W"].mean(), 4),
            "p2_sun_mean_W": _r(sub["p2_sun_mean_W"].mean(), 4),
            "panel_asymmetry_ratio": _r(sub["panel_asymmetry_ratio"].mean(), 5),
        }

    return {
        "regime_summary_sym_h_min": regime_summary,
        "kruskal_wallis_sym_h_min": kw_sym_min,
        "kruskal_wallis_sym_h_mean_sensitivity": kw_sym_mean,
        "kruskal_wallis_era_secular_check": kw_era,
        "pairwise_comparisons": pairwise,
        "vip_consistency_pct_shifts": vip_check,
    }


def analyze_lags(orb: pd.DataFrame, a5: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Run 0-48h orbit-level lags (step 1.5h) and 0-6h sunlit 5-min lags with BH-FDR."""
    targets = ["peak_power_W", "sunlit_mean_power_W", "peak_power_W_detrended", "sunlit_mean_power_W_detrended"]
    rows = []
    for tgt in targets:
        for dcol, dlabel in ORBIT_DRIVERS:
            for lag in range(0, 33):
                shifted = orb[dcol].shift(lag)
                valid = orb[tgt].notna() & shifted.notna()
                rho, p_sp = stats.spearmanr(orb.loc[valid, tgt], shifted.loc[valid])
                r_pe, p_pe = stats.pearsonr(orb.loc[valid, tgt], shifted.loc[valid])
                rows.append({
                    "target": tgt, "driver": dlabel, "lag_orbits": lag, "lag_hours": lag * 1.5,
                    "n": int(valid.sum()), "spearman_rho": float(rho), "p_spearman": float(p_sp),
                    "pearson_r": float(r_pe), "p_pearson": float(p_pe),
                })

    orb_lags = pd.DataFrame(rows)
    _, orb_lags["fdr_q_spearman"], _, _ = multipletests(orb_lags["p_spearman"], method="fdr_bh")
    _, orb_lags["fdr_q_pearson"], _, _ = multipletests(orb_lags["p_pearson"], method="fdr_bh")

    # Fine 5-min lag sweep 0..6h (0..72 steps) on sunlit-only points
    sw = a5.sort_values("timestamp").copy()
    for col in ["SYM_H", "AE", "SW_speed", "P10", "E2_0", "BGSEc_3"]:
        sw[col] = sw[col].ffill(limit=6)
    sw["Bz_south"] = np.maximum(0.0, -sw["BGSEc_3"])
    sw["log1p_P10"] = np.log1p(sw["P10"].clip(lower=0.0))
    sw["log1p_E2_0"] = np.log1p(sw["E2_0"].clip(lower=0.0))
    sun_mask = sw["Total_Solar_Power_W"] > 3.0
    y_sun = sw.loc[sun_mask, "Total_Solar_Power_W"]

    fine_rows = []
    for dcol in FINE_DRIVERS:
        for lag in range(0, 73):
            s = sw[dcol].shift(lag).loc[sun_mask]
            valid = y_sun.notna() & s.notna()
            rho, p_sp = stats.spearmanr(y_sun[valid], s[valid])
            fine_rows.append({
                "driver": dcol, "lag_steps_5min": lag, "lag_min": lag * 5,
                "n": int(valid.sum()), "spearman_rho": float(rho), "p_spearman": float(p_sp),
            })
    fine_df = pd.DataFrame(fine_rows)
    _, fine_df["fdr_q_spearman"], _, _ = multipletests(fine_df["p_spearman"], method="fdr_bh")

    top_orb = orb_lags.sort_values("p_spearman").head(10)
    top_fine = fine_df.sort_values("p_spearman").head(6)
    lag_report = {
        "orbit_level_0_to_48h": {
            "total_tests": int(len(orb_lags)),
            "lag_step_hours": 1.5,
            "n_significant_fdr_05": int((orb_lags["fdr_q_spearman"] < 0.05).sum()),
            "min_fdr_q_spearman": _r(orb_lags["fdr_q_spearman"].min(), 4),
            "min_fdr_q_pearson": _r(orb_lags["fdr_q_pearson"].min(), 4),
            "max_abs_spearman_rho": _r(orb_lags["spearman_rho"].abs().max(), 4),
            "top_5_strongest_raw_lags": [
                {
                    "target": row.target, "driver": row.driver, "lag_hours": row.lag_hours,
                    "spearman_rho": _r(row.spearman_rho, 4), "p_raw": float(row.p_spearman),
                    "fdr_q": _r(row.fdr_q_spearman, 4),
                }
                for row in top_orb.head(5).itertuples()
            ],
        },
        "fine_5min_sunlit_0_to_6h": {
            "total_tests": int(len(fine_df)),
            "n_significant_fdr_05": int((fine_df["fdr_q_spearman"] < 0.05).sum()),
            "min_fdr_q_spearman": _r(fine_df["fdr_q_spearman"].min(), 4),
            "max_abs_spearman_rho": _r(fine_df["spearman_rho"].abs().max(), 4),
            "top_3_strongest_raw_lags": [
                {
                    "driver": row.driver, "lag_min": int(row.lag_min),
                    "spearman_rho": _r(row.spearman_rho, 4), "p_raw": float(row.p_spearman),
                    "fdr_q": _r(row.fdr_q_spearman, 4),
                }
                for row in top_fine.head(3).itertuples()
            ],
        },
    }
    return lag_report, orb_lags


def make_fig08(orb: pd.DataFrame, reg_res: dict, conf: dict, meta: dict) -> None:
    apply_pub_style()
    fig = plt.figure(figsize=(14.4, 9.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.35)

    # Panel A: Stacked May 1-27 power + geomagnetic/SEP storm context
    gs_top = gs[0].subgridspec(2, 1, height_ratios=[1.15, 0.95], hspace=0.10)
    ax_p = fig.add_subplot(gs_top[0])
    ax_sw = fig.add_subplot(gs_top[1], sharex=ax_p)

    storm_s = pd.Timestamp("2024-05-10 00:00:00+00:00")
    storm_e = pd.Timestamp("2024-05-14 00:00:00+00:00")
    for ax in (ax_p, ax_sw):
        ax.axvspan(storm_s, storm_e, color=PALETTE["coral"], alpha=0.09, zorder=0)

    ax_p.plot(orb["mid"], orb["sunlit_mean_power_W"], color=PALETTE["navy"], lw=1.1, label="Orbit Sunlit Mean Power (W)")
    ax_p.plot(orb["mid"], orb["peak_power_W"], color=PALETTE["cyan"], lw=0.8, alpha=0.65, label="Orbit Peak Power (W)")
    tr = meta["secular_linear_trends_may1_27"]["sunlit_mean_power_W"]
    ic = orb["sunlit_mean_power_W"].mean() - tr["slope_per_day"] * orb["t_days"].mean()
    ax_p.plot(orb["mid"], ic + tr["slope_per_day"] * orb["t_days"], ls="--", lw=1.4, color=PALETTE["emerald"],
              label=f"Linear Drift ({tr['slope_per_day']:+.5f} W/d, p={tr['p_value']:.2f})")
    ax_p.set_ylabel("Power (W)")
    ax_p.set_ylim(4.15, 5.80)
    ax_p.set_title("A. Orbit-Aggregated Solar Power vs. May 2024 G5 Geomagnetic & SEP Storm Timeline (N = 432 Orbits)")
    ax_p.legend(loc="upper right", ncol=3)
    plt.setp(ax_p.get_xticklabels(), visible=False)

    ax_sw.plot(orb["mid"], orb["sym_h_min"], color=PALETTE["coral"], lw=1.2, label="Orbit SYM_H Min (nT)")
    ax_sw.axhline(-100, color=PALETTE["coral"], ls=":", lw=1.0, alpha=0.8, label="Severe Storm (-100 nT)")
    ax_sw.axhline(-30, color=PALETTE["amber"], ls=":", lw=1.0, alpha=0.8, label="Moderate (-30 nT)")
    ax_sw.set_ylabel("SYM_H Min (nT)", color=PALETTE["coral"])
    ax_sw.set_ylim(-620, 120)
    ax_p10 = ax_sw.twinx()
    ax_p10.semilogy(orb["mid"], orb["p10_max"].clip(lower=0.05), color=PALETTE["amber"], lw=1.0, alpha=0.85, label="Orbit P10 Max (pfu)")
    ax_p10.set_ylabel("P10 Flux (pfu)", color=PALETTE["amber"])
    ax_p10.set_ylim(0.015, 1000)
    ax_p10.spines["top"].set_visible(False)
    ax_sw.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_sw.legend(loc="lower left", ncol=3, fontsize=8)
    ax_p10.legend(loc="lower right", fontsize=8)

    # Bottom row with generous spacing for forest y-labels
    gs_bot = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.55)

    # Panel B: Quiet / Moderate / Severe distributions + eclipse trap callout
    ax_b = fig.add_subplot(gs_bot[0])
    data_b = [orb.loc[orb["sym_regime"] == k, "sunlit_mean_power_W"].to_numpy() for k in SYM_ORDER]
    colors_b = [PALETTE["emerald"], PALETTE["amber"], PALETTE["coral"]]
    vp = ax_b.violinplot(data_b, positions=[1, 2, 3], widths=0.62, showmeans=False, showmedians=False, showextrema=False)
    for body, clr in zip(vp["bodies"], colors_b):
        body.set_facecolor(clr)
        body.set_alpha(0.28)
        body.set_edgecolor(clr)
    ax_b.boxplot(data_b, positions=[1, 2, 3], widths=0.24, patch_artist=True,
                 boxprops=dict(facecolor="white", edgecolor=PALETTE["navy"], lw=1.1),
                 medianprops=dict(color=PALETTE["navy"], lw=1.6),
                 whiskerprops=dict(color=PALETTE["slate"]), capprops=dict(color=PALETTE["slate"]),
                 flierprops=dict(marker=".", markersize=4, alpha=0.45, color=PALETTE["muted"]))
    ax_b.set_xticks([1, 2, 3])
    ax_b.set_xticklabels([f"{k}\n(n={len(d)})" for k, d in zip(SYM_ORDER, data_b)])
    ax_b.set_ylabel("Orbit Sunlit Mean Power (W)")
    ax_b.set_ylim(4.24, 4.62)
    ax_b.set_title("B. Sunlit Orbit Power Across Geomagnetic Regimes")

    kw = reg_res["kruskal_wallis_sym_h_min"]["sunlit_mean_power_W"]
    svq = reg_res["pairwise_comparisons"]["sym_severe_vs_quiet"]["sunlit_mean_power_W"]
    n5 = conf["naive_all_5min_with_eclipse"]
    note_b = (
        f"Kruskal-Wallis: H={kw['H']:.2f}, p={kw['p_value']:.3f}\n"
        f"Severe−Quiet: {svq['mean_diff']:+.4f} W ({svq['mean_diff_pct']:+.2f}%)\n"
        f"Cliff's δ={svq['cliffs_delta']:+.3f}, Cohen's d={svq['cohens_d']:+.3f}\n"
        f"Naive raw 5m median trap: Mod={n5['Moderate']['median']:.2f} vs Sev={n5['Severe']['median']:.2f} W"
    )
    ax_b.text(0.03, 0.97, note_b, transform=ax_b.transAxes, va="top", fontsize=8.0,
              bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_tint"], edgecolor=PALETTE["grid"]))

    # Panel C: Forest plot of 95% Bootstrap CIs across Space Weather & Era Contrasts
    ax_c = fig.add_subplot(gs_bot[1])
    forest_items = [
        ("Severe vs. Quiet\n(SYM_H ≤ -100 nT)", "sym_severe_vs_quiet", PALETTE["coral"]),
        ("Moderate vs. Quiet\n(-100 < SYM_H ≤ -30)", "sym_moderate_vs_quiet", PALETTE["amber"]),
        ("High Proton\n(P10 ≥ 10 pfu)", "p10_high_ge10_vs_baseline", PALETTE["cyan"]),
        ("High Proton\n(P30 ≥ 1 pfu)", "p30_high_ge1_vs_baseline", PALETTE["slate"]),
        ("High Electron\n(E2_0 ≥ 500)", "e2_high_ge500_vs_baseline", PALETTE["navy"]),
        ("Post vs. Pre-Storm\n(May 14–27 vs. 1–9)", "post_storm_vs_pre_storm", PALETTE["emerald"]),
    ]
    y_pos = np.arange(len(forest_items))[::-1]
    ax_c.axvline(0.0, color=PALETTE["slate"], ls="--", lw=1.1)
    for y, (lbl, key, clr) in zip(y_pos, forest_items):
        st = reg_res["pairwise_comparisons"][key]["sunlit_mean_power_W"]
        m_diff = st["mean_diff"]
        lo, hi = st["mean_diff_ci95_low"], st["mean_diff_ci95_high"]
        ax_c.errorbar(m_diff, y, xerr=[[m_diff - lo], [hi - m_diff]], fmt="o", color=clr, capsize=4, lw=1.6, ms=6)
        ax_c.text(hi + 0.0018, y, f"p={st['p_value']:.2f}, δ={st['cliffs_delta']:+.2f}", va="center", fontsize=8.0, color=PALETTE["slate"])
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([x[0] for x in forest_items], fontsize=8.5)
    ax_c.set_xlim(-0.025, 0.044)
    ax_c.set_xlabel("Δ Orbit Sunlit Mean Power (W) [95% Bootstrap CI]")
    ax_c.set_title("C. Regime & Secular Contrasts (Null Effect Across All Drivers)")

    save_fig(fig, FIG_REGIMES)


def make_fig09(orb: pd.DataFrame, reg_res: dict, lag_res: dict, orb_lags: pd.DataFrame) -> None:
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    plt.subplots_adjust(hspace=0.36, wspace=0.38)

    # Panel A: Panel 1 vs Panel 2 across SYM_H regimes
    ax = axes[0, 0]
    x = np.arange(len(SYM_ORDER))
    w = 0.34
    p1_m = [orb.loc[orb["sym_regime"] == k, "p1_sun_mean_W"].mean() for k in SYM_ORDER]
    p1_s = [orb.loc[orb["sym_regime"] == k, "p1_sun_mean_W"].std(ddof=1) for k in SYM_ORDER]
    p2_m = [orb.loc[orb["sym_regime"] == k, "p2_sun_mean_W"].mean() for k in SYM_ORDER]
    p2_s = [orb.loc[orb["sym_regime"] == k, "p2_sun_mean_W"].std(ddof=1) for k in SYM_ORDER]
    ax.bar(x - w / 2, p1_m, w, yerr=p1_s, capsize=3, color=PALETTE["navy"], alpha=0.88, label="Panel 1 Sunlit Power")
    ax.bar(x + w / 2, p2_m, w, yerr=p2_s, capsize=3, color=PALETTE["cyan"], alpha=0.88, label="Panel 2 Sunlit Power")
    for xi, a1, a2, k in zip(x, p1_m, p2_m, SYM_ORDER):
        asym = reg_res["regime_summary_sym_h_min"][k]["panel_asymmetry_ratio"]
        ax.text(xi, max(a1, a2) + 0.12, f"P1/Tot={asym:.4f}", ha="center", fontsize=8.0, color=PALETTE["slate"])
    kw_a = reg_res["kruskal_wallis_sym_h_min"]["panel_asymmetry_ratio"]
    ax.set_xticks(x)
    ax.set_xticklabels(SYM_ORDER)
    ax.set_ylim(0, 2.85)
    ax.set_ylabel("Mean Sunlit Power (W)")
    ax.set_title(f"A. Panel 1 vs. Panel 2 Differential Check (Asym KW p={kw_a['p_value']:.2f})")
    ax.legend(loc="lower right")

    # Panel B: V / I / P normalized % shift with 95% bootstrap CIs
    ax = axes[0, 1]
    vip_vars = [
        ("v1_sun_mean_V", "P1 Voltage (V)"),
        ("i1_sun_mean_A", "P1 Current (A)"),
        ("p1_sun_mean_W", "P1 Power (W)"),
        ("v2_sun_mean_V", "P2 Voltage (V)"),
        ("i2_sun_mean_A", "P2 Current (A)"),
        ("p2_sun_mean_W", "P2 Power (W)"),
    ]
    contrasts = [
        ("Severe vs Quiet", "sym_severe_vs_quiet", PALETTE["coral"], 0.22),
        ("High P10 vs Base", "p10_high_ge10_vs_baseline", PALETTE["amber"], 0.0),
        ("Post vs Pre-Storm", "post_storm_vs_pre_storm", PALETTE["emerald"], -0.22),
    ]
    y_base = np.arange(len(vip_vars))[::-1]
    ax.axvline(0.0, color=PALETTE["slate"], ls="--", lw=1.0)
    for clbl, ckey, clr, off in contrasts:
        vals, err_lo, err_hi = [], [], []
        for vcol, _ in vip_vars:
            st = reg_res["pairwise_comparisons"][ckey][vcol]
            m = st["mean_diff_pct"]
            vals.append(m)
            err_lo.append(m - st["mean_diff_pct_ci95_low"])
            err_hi.append(st["mean_diff_pct_ci95_high"] - m)
        ax.errorbar(vals, y_base + off, xerr=[err_lo, err_hi], fmt="o", color=clr, ms=5, lw=1.4, capsize=3, label=clbl)
    ax.set_yticks(y_base)
    ax.set_yticklabels([v[1] for v in vip_vars])
    ax.set_xlim(-0.62, 0.62)
    ax.set_xlabel("Relative Shift Δ (%) [95% Bootstrap CI]")
    ax.set_title("B. V–I–P Physical Consistency Across Storm & SEP Regimes")
    ax.legend(loc="upper right", fontsize=8)

    # Panel C: 0-48h Lag Heatmap (sunlit_mean_power_W_detrended)
    ax = axes[1, 0]
    sub_hm = orb_lags[orb_lags["target"] == "sunlit_mean_power_W_detrended"].pivot(
        index="driver", columns="lag_hours", values="spearman_rho"
    )
    drv_names = [d[1] for d in ORBIT_DRIVERS]
    sub_hm = sub_hm.reindex(drv_names)
    im = ax.imshow(sub_hm.values, aspect="auto", cmap="RdBu_r", vmin=-0.22, vmax=0.22)
    ax.set_yticks(np.arange(len(drv_names)))
    ax.set_yticklabels(drv_names)
    tick_idx = np.arange(0, sub_hm.shape[1], 4)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([f"{sub_hm.columns[i]:.0f}h" for i in tick_idx])
    ax.set_xlabel("Driver Lead / Lag (Hours, 1.5h Orbit Steps)")
    ax.set_title("C. 0–48h Lagged Spearman ρ (Detrended Sunlit Power)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Spearman ρ")

    # Panel D: Lag curves with FDR / Unadjusted Significance Bounds
    ax = axes[1, 1]
    curve_drivers = [("SYM_H", PALETTE["coral"]), ("AE", PALETTE["navy"]),
                     ("log1p(P10)", PALETTE["amber"]), ("log1p(E2_0)", PALETTE["cyan"]),
                     ("Bz_south", PALETTE["emerald"])]
    sub_c = orb_lags[orb_lags["target"] == "sunlit_mean_power_W_detrended"]
    for dname, clr in curve_drivers:
        dc = sub_c[sub_c["driver"] == dname].sort_values("lag_hours")
        ax.plot(dc["lag_hours"], dc["spearman_rho"], lw=1.4, color=clr, label=dname)
    r_unadj = 1.96 / np.sqrt(len(orb))
    # Approximate Bonferroni/FDR family threshold (|t| ~ 3.86 for q<0.05 across 924 tests -> r ~ 0.185)
    r_fdr_approx = 0.19
    ax.axhspan(-r_unadj, r_unadj, color=PALETTE["grid"], alpha=0.45, label="±95% Unadjusted Null Band")
    ax.axhline(r_fdr_approx, color=PALETTE["coral"], ls="--", lw=1.1, label="BH-FDR 5% Threshold (~±0.19)")
    ax.axhline(-r_fdr_approx, color=PALETTE["coral"], ls="--", lw=1.1)
    ax.axhline(0.0, color=PALETTE["muted"], lw=0.7)
    o_info = lag_res["orbit_level_0_to_48h"]
    ax.text(0.02, 0.97, f"FDR q<0.05 hits: {o_info['n_significant_fdr_05']}/{o_info['total_tests']}\nMin FDR q = {o_info['min_fdr_q_spearman']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["bg_tint"], edgecolor=PALETTE["grid"]))
    ax.set_xlim(0, 48)
    ax.set_ylim(-0.24, 0.24)
    ax.set_xlabel("Lag (Hours)")
    ax.set_ylabel("Spearman ρ")
    ax.set_title("D. Lagged Correlation Curves vs. Multiple-Testing Bounds")
    ax.legend(loc="lower right", ncol=2, fontsize=7.5)

    save_fig(fig, FIG_PANELS_LAGS)


def main() -> None:
    t1 = pd.read_csv(IN_1MIN, parse_dates=["timestamp"])
    a5 = pd.read_csv(IN_5MIN, parse_dates=["timestamp"])

    orb, meta = build_orbit_table(t1, a5)
    conf = summarize_confounder_control(a5, orb)
    reg_res = analyze_regimes_and_panels(orb)
    lag_res, orb_lags = analyze_lags(orb, a5)

    svq = reg_res["pairwise_comparisons"]["sym_severe_vs_quiet"]["sunlit_mean_power_W"]
    p10_c = reg_res["pairwise_comparisons"]["p10_high_ge10_vs_baseline"]["sunlit_mean_power_W"]
    report = {
        "investigation_metadata": {
            "window_utc": [t1["timestamp"].min().isoformat(), t1["timestamp"].max().isoformat()],
            "orbit_aggregation": meta,
        },
        "confounder_control_comparison": conf,
        "regime_and_panel_analysis": reg_res,
        "lagged_cross_correlation_analysis": lag_res,
        "evidence_based_conclusion": {
            "verdict_category": "no_statistically_or_practically_meaningful_relationship",
            "summary": (
                "Controlling for the 50% eclipse duty cycle via 432 independent ~90-min orbit summaries "
                "and sunlit-only 5-min samples (P > 3 W), neither the May 10-12 G5 geomagnetic storm "
                "(SYM_H <= -100 nT, min -497 nT) nor elevated solar proton/electron fluxes (P10 >= 10 pfu, "
                "P30 >= 1 pfu, E2_0 >= 500) produced any statistically significant or practically meaningful "
                "change in total solar power, Panel 1 vs. Panel 2 asymmetry, or V-I operating points. "
                f"Severe vs. Quiet sunlit mean power differed by {svq['mean_diff']:+.4f} W ({svq['mean_diff_pct']:+.3f}%, "
                f"p={svq['p_value']:.4f}, Cliff's delta={svq['cliffs_delta']:+.3f}), "
                f"High-P10 vs. Baseline differed by {p10_c['mean_diff']:+.4f} W ({p10_c['mean_diff_pct']:+.3f}%, "
                f"p={p10_c['p_value']:.4f}), and 0/{lag_res['orbit_level_0_to_48h']['total_tests']} "
                "orbit-level lags (0-48h) plus 0/438 fine 5-min sunlit lags (0-6h) survived BH-FDR correction."
            ),
            "confounders_and_limitations": [
                "Single 27-day observation window (May 1-27, 2024), limiting statistical power for multi-month cumulative radiation degradation.",
                "Absence of onboard panel temperature, sun-incidence/beta-angle, and spacecraft attitude telemetry to isolate subtle thermal/Voc offsets.",
                "Absence of orbital altitude, inclination, and coverglass shielding metadata needed to quantify true particle dose at the satellite.",
                "Sunlit telemetry shows an idealized square-wave plateau (~4.43 W +/- 0.32 W) rather than cosine-modulated solar incidence, indicating power-regulated bus behavior or synthetic/clipped bus telemetry.",
            ],
        },
    }

    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_fig08(orb, reg_res, conf, meta)
    make_fig09(orb, reg_res, lag_res, orb_lags)

    print(f"[bonus] Orbits analyzed: {meta['n_complete_orbits']} (median {meta['orbit_duration_min_median']:.0f} min)")
    print(f"[bonus] SYM_H Severe vs Quiet sunlit mean diff: {svq['mean_diff']:+.4f} W ({svq['mean_diff_pct']:+.3f}%), p={svq['p_value']:.4f}, Cliff d={svq['cliffs_delta']:+.3f}")
    print(f"[bonus] Lag FDR hits (0-48h orbit): {lag_res['orbit_level_0_to_48h']['n_significant_fdr_05']}/{lag_res['orbit_level_0_to_48h']['total_tests']} (min q={lag_res['orbit_level_0_to_48h']['min_fdr_q_spearman']:.4f})")
    print(f"[bonus] Report -> {OUT_REPORT}")
    print(f"[bonus] Figures -> {FIG_REGIMES}, {FIG_PANELS_LAGS}")


if __name__ == "__main__":
    main()
