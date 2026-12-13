"""Automated end-to-end verification tests for data, features, models, stats, bonus, and deliverables."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "deliverables" / "figures"
PPTX_PATH = ROOT / "deliverables" / "Final_Presentation.pptx"

VAL_START = pd.Timestamp("2024-05-19 00:00:00+00:00")
TEST_START = pd.Timestamp("2024-05-23 00:00:00+00:00")

EXPECTED_FIGURES = [
    "fig01_data_quality_before_after.png",
    "fig02_telemetry_spaceweather_overview.png",
    "fig03_orbital_fft_and_lags.png",
    "fig04_feature_selection_and_complexity.png",
    "fig05_model_comparison.png",
    "fig06_diagnostics_and_regimes.png",
    "fig07_shap_and_stat_validation.png",
    "fig08_bonus_storm_regimes.png",
    "fig09_bonus_panels_vip_lags.png",
]


def _load_json(name: str) -> dict:
    path = PROC / name
    assert path.exists(), f"Missing JSON report: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Processed Data Integrity
# ---------------------------------------------------------------------------

def test_telemetry_1min_clean_integrity() -> None:
    df = pd.read_csv(PROC / "telemetry_1min_clean.csv", parse_dates=["timestamp"])
    assert len(df) == 38876
    assert df["timestamp"].is_monotonic_increasing
    assert not df["timestamp"].duplicated().any()
    assert df.isna().sum().sum() == 0

    diffs_s = df["timestamp"].diff().dropna().dt.total_seconds()
    assert (diffs_s == 60.0).all()

    num_cols = [c for c in df.columns if c != "timestamp"]
    assert (df[num_cols].to_numpy() >= 0.0).all()

    p1_err = (df["Panel1_Power_W"] - df["Panel1_Voltage_V"] * df["Panel1_Current_A"]).abs().max()
    p2_err = (df["Panel2_Power_W"] - df["Panel2_Voltage_V"] * df["Panel2_Current_A"]).abs().max()
    pt_err = (df["Total_Solar_Power_W"] - (df["Panel1_Power_W"] + df["Panel2_Power_W"])).abs().max()
    assert p1_err < 1e-6
    assert p2_err < 1e-6
    assert pt_err < 1e-6


def test_aligned_5min_grid_and_sentinel_purge() -> None:
    df = pd.read_csv(PROC / "aligned_5min.csv", parse_dates=["timestamp"])
    assert len(df) == 7776
    assert df["timestamp"].is_monotonic_increasing
    assert not df["timestamp"].duplicated().any()

    diffs_s = df["timestamp"].diff().dropna().dt.total_seconds()
    assert (diffs_s == 300.0).all()

    # Dropped 100%-sentinel columns must stay absent
    assert "E_8" not in df.columns
    assert "E4_0" not in df.columns

    # Telemetry columns must have zero missing values on the aligned grid
    tel_cols = [
        "Panel1_Voltage_V", "Panel1_Current_A", "Panel1_Power_W",
        "Panel2_Voltage_V", "Panel2_Current_A", "Panel2_Power_W",
        "Total_Solar_Power_W", "Total_Solar_Power_W_std", "Total_Solar_Power_W_max",
    ]
    assert df[tel_cols].isna().sum().sum() == 0

    # Zero GOES / OMNI sentinel values remaining anywhere
    num_df = df.select_dtypes(include=[np.number])
    vals = num_df.to_numpy(dtype=float)
    finite_vals = vals[np.isfinite(vals)]
    assert not np.any(np.isclose(finite_vals, -100000.0))
    assert not np.any(np.isclose(finite_vals, -999.9))
    assert not np.any(np.isclose(finite_vals, -1000.0))

    # Signed geomagnetic storm peaks preserved (never erroneously stripped as negative sentinels)
    assert df["SYM_H"].min() <= -490.0
    assert df["AL"].min() <= -3300.0
    assert int(df["sw_grid_gap_is_missing"].sum()) == 3


# ---------------------------------------------------------------------------
# 2. Feature & Chronological Leakage Integrity
# ---------------------------------------------------------------------------

def test_features_no_target_leakage_and_strict_splits() -> None:
    aligned = pd.read_csv(PROC / "aligned_5min.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    feat = pd.read_csv(PROC / "features_5min.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()

    assert len(feat) == 7739
    assert feat.index.is_monotonic_increasing
    assert not feat.index.duplicated().any()

    # Verify causal alignment and non-leaky future target shifts
    expected_t = aligned["Total_Solar_Power_W"].loc[feat.index]
    assert np.allclose(feat["Total_Solar_Power_W"].to_numpy(), expected_t.to_numpy(), atol=1e-9)

    for h, col in [(1, "target_power_t_plus_1"), (3, "target_power_t_plus_3"), (18, "target_power_t_plus_18")]:
        shifted = aligned["Total_Solar_Power_W"].shift(-h).loc[feat.index]
        valid = shifted.notna() & feat[col].notna()
        assert valid.sum() > 7700
        assert np.allclose(feat.loc[valid, col].to_numpy(), shifted.loc[valid].to_numpy(), atol=1e-9)
        # Target t+1 must NOT trivially equal t (eclipse transitions guarantee difference)
        if h == 1:
            assert not np.allclose(feat[col].to_numpy(), feat["Total_Solar_Power_W"].to_numpy(), atol=1e-3)

    # Exact chronological Train / Val / Test separation
    train = feat.loc[feat.index < VAL_START]
    val = feat.loc[(feat.index >= VAL_START) & (feat.index < TEST_START)]
    test = feat.loc[feat.index >= TEST_START]
    assert train.index.max() < val.index.min() < test.index.min()
    assert len(train) == 5148
    assert len(val) == 1152
    assert len(test) == 1439

    fr = _load_json("feature_report.json")
    assert fr["orbital_fft_train_verification"]["dominant_period_min"] == pytest.approx(90.0, abs=0.1)
    assert len(fr["feature_groups"]["full_selected"]) == 30
    assert len(fr["feature_groups"]["telemetry_selected"]) == 23


# ---------------------------------------------------------------------------
# 3. Model & Statistical Validation Outputs
# ---------------------------------------------------------------------------

def test_model_and_stat_validation_outputs() -> None:
    mr = _load_json("model_results.json")
    sv = _load_json("stat_validation.json")
    fr = _load_json("feature_report.json")
    feat = pd.read_csv(PROC / "features_5min.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()

    expected_models = [
        "Persistence_Naive",
        "Persistence_Orbital",
        "Ridge_Baseline",
        "LightGBM",
        "LightGBM_TelemetryOnly",
        "XGBoost",
        "MLP_Neural",
    ]

    tm = sv["test_metrics_full"]
    cis = sv["test_individual_block_bootstrap_ci95"]
    for m in expected_models:
        assert m in tm
        assert m in mr["test_metrics_t_plus_1"]
        assert m in mr["timeseriessplit_5fold_cv"]
        assert m in mr["operational_profiling"]
        assert math.isfinite(tm[m]["rmse_W"]) and tm[m]["rmse_W"] > 0.0
        assert math.isfinite(tm[m]["mae_W"]) and tm[m]["mae_W"] > 0.0
        assert math.isfinite(tm[m]["r2"])
        lo, hi = cis[m]["rmse_ci95"]
        assert lo <= cis[m]["rmse_W"] <= hi

    # All advanced models decisively beat Persistence_Naive & Ridge_Baseline
    for adv in ["LightGBM", "LightGBM_TelemetryOnly", "XGBoost", "MLP_Neural"]:
        assert tm[adv]["rmse_W"] < tm["Persistence_Naive"]["rmse_W"]
        assert tm[adv]["rmse_W"] < tm["Ridge_Baseline"]["rmse_W"]
        assert tm[adv]["mae_W"] < tm["Persistence_Naive"]["mae_W"]
        assert tm[adv]["mae_W"] < tm["Ridge_Baseline"]["mae_W"]

    # Statistical significance checks
    pairs = {p["pair"]: p for p in sv["pairwise_statistical_validation"]}
    for p in pairs.values():
        assert math.isfinite(p["dm_mse_lag18"]["p_value"])
        assert 0.0 <= p["dm_mse_lag18"]["p_value"] <= 1.0
        assert math.isfinite(p["dm_mae_lag18"]["p_value"])
        assert 0.0 <= p["dm_mae_lag18"]["p_value"] <= 1.0

    assert pairs["LightGBM vs Persistence_Naive"]["dm_mse_lag18"]["significant_p_lt_0_01"] is True
    assert pairs["LightGBM vs Ridge_Baseline"]["dm_mse_lag18"]["significant_p_lt_0_01"] is True
    assert pairs["XGBoost vs Persistence_Orbital"]["dm_mae_lag18"]["significant_p_lt_0_01"] is True
    assert pairs["MLP_Neural vs Persistence_Orbital"]["dm_mse_lag18"]["significant_p_lt_0_01"] is True

    # G5 Storm OOD stability check
    ood = sv["storm_window_out_of_sample_check"]["metrics"]
    assert ood["XGBoost"]["rmse_W"] < 0.25
    assert ood["LightGBM"]["rmse_W"] < 0.25
    assert ood["MLP_Neural"]["rmse_W"] > 0.50

    # Serialized LightGBM pipeline sanity check
    with (PROC / "lgbm_pipeline.pkl").open("rb") as f:
        lgbm_pipe = pickle.load(f)
    test_X = feat.loc[feat.index >= TEST_START, fr["feature_groups"]["full_selected"]]
    preds = lgbm_pipe.predict(test_X)
    assert len(preds) == 1439
    assert np.all(np.isfinite(preds))


# ---------------------------------------------------------------------------
# 4. Bonus Space-Weather Investigation Integrity
# ---------------------------------------------------------------------------

def test_bonus_investigation_report() -> None:
    bn = _load_json("bonus_report.json")
    assert bn["investigation_metadata"]["orbit_aggregation"]["n_complete_orbits"] == 432

    kw = bn["regime_and_panel_analysis"]["kruskal_wallis_sym_h_min"]
    for metric, res in kw.items():
        assert math.isfinite(res["H"]), f"Non-finite KW H for {metric}"
        assert 0.0 <= res["p_value"] <= 1.0, f"Invalid KW p for {metric}"

    mwu = bn["regime_and_panel_analysis"]["pairwise_comparisons"]["sym_severe_vs_quiet"]
    for metric, res in mwu.items():
        assert math.isfinite(res["mann_whitney_u"]), f"Non-finite MWU for {metric}"
        assert 0.0 <= res["p_value"] <= 1.0, f"Invalid MWU p for {metric}"

    orb_lags = bn["lagged_cross_correlation_analysis"]["orbit_level_0_to_48h"]
    fine_lags = bn["lagged_cross_correlation_analysis"]["fine_5min_sunlit_0_to_6h"]
    assert orb_lags["total_tests"] == 924
    assert orb_lags["n_significant_fdr_05"] == 0
    assert fine_lags["total_tests"] == 438
    assert fine_lags["n_significant_fdr_05"] == 0

    assert bn["evidence_based_conclusion"]["verdict_category"] == "no_statistically_or_practically_meaningful_relationship"


# ---------------------------------------------------------------------------
# 5. Deliverables: Figures & Final Presentation
# ---------------------------------------------------------------------------

def test_all_figures_exist_and_valid_png() -> None:
    native_ratios: dict[str, float] = {}
    for fname in EXPECTED_FIGURES:
        fpath = FIGS / fname
        assert fpath.exists(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 50_000, f"Figure unexpectedly small: {fpath}"
        with Image.open(fpath) as im:
            im.verify()
        with Image.open(fpath) as im:
            w, h = im.size
            assert w >= 1200 and h >= 600
            native_ratios[fname] = w / h
    assert len(native_ratios) == 9


def test_final_presentation_structure_and_integrity() -> None:
    assert PPTX_PATH.exists(), f"Missing presentation: {PPTX_PATH}"
    assert PPTX_PATH.stat().st_size > 100_000

    prs = Presentation(str(PPTX_PATH))
    emu = 914400
    assert prs.slide_width / emu == pytest.approx(13.333, abs=0.01)
    assert prs.slide_height / emu == pytest.approx(7.5, abs=0.01)
    assert len(prs.slides) == 14

    embedded_ratios = []
    for idx, slide in enumerate(prs.slides, start=1):
        texts = [
            sh.text_frame.text.strip()
            for sh in slide.shapes
            if sh.has_text_frame and sh.text_frame.text.strip()
        ]
        table_texts = [
            cell.text.strip()
            for sh in slide.shapes
            if sh.has_table
            for row in sh.table.rows
            for cell in row.cells
            if cell.text.strip()
        ]
        assert len(texts) + len(table_texts) > 0, f"Slide {idx} has no text!"

        for sh in slide.shapes:
            assert sh.left >= -100 and sh.top >= -100, f"Slide {idx} negative origin shape"
            assert (sh.left + sh.width) / emu <= 13.35, f"Slide {idx} exceeds right boundary"
            assert (sh.top + sh.height) / emu <= 7.52, f"Slide {idx} exceeds bottom boundary"
            if sh.shape_type == 13:  # Picture
                assert sh.width > 0 and sh.height > 0
                embedded_ratios.append(sh.width / sh.height)

    assert len(embedded_ratios) == 9
    for fname, emb_ratio in zip(EXPECTED_FIGURES, embedded_ratios):
        with Image.open(FIGS / fname) as im:
            nat_ratio = im.size[0] / im.size[1]
        assert emb_ratio == pytest.approx(nat_ratio, abs=0.01), f"Aspect ratio distorted for {fname}"
