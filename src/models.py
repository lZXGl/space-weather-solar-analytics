"""Phase 4: Chronological Modeling, Tuning, Cross-Validation, and Operational Profiling."""

from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IN_FEATURES = ROOT / "data" / "processed" / "features_5min.csv"
IN_ALIGNED = ROOT / "data" / "processed" / "aligned_5min.csv"
IN_REPORT = ROOT / "data" / "processed" / "feature_report.json"

OUT_RESULTS = ROOT / "data" / "processed" / "model_results.json"
OUT_TEST_PREDS = ROOT / "data" / "processed" / "test_predictions.csv"
OUT_VAL_PREDS = ROOT / "data" / "processed" / "val_predictions.csv"
OUT_LGBM_PKL = ROOT / "data" / "processed" / "lgbm_pipeline.pkl"

VAL_START = pd.Timestamp("2024-05-19 00:00:00+00:00")
TEST_START = pd.Timestamp("2024-05-23 00:00:00+00:00")
ORBIT_STEPS = 18
SEED = 42


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load engineered features, aligned telemetry, and strict chronological Train/Val/Test splits."""
    df = pd.read_csv(IN_FEATURES, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    aligned = pd.read_csv(IN_ALIGNED, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    report = json.loads(IN_REPORT.read_text(encoding="utf-8"))

    train = df.loc[df.index < VAL_START].copy()
    val = df.loc[(df.index >= VAL_START) & (df.index < TEST_START)].copy()
    test = df.loc[df.index >= TEST_START].copy()

    assert train.index.max() < val.index.min() < test.index.min(), "Split chronological overlap detected!"
    return df, aligned, train, val, test, report


def orbital_persistence_pred(index: pd.DatetimeIndex, aligned: pd.DataFrame, horizon_steps: int) -> np.ndarray:
    """Previous-orbit same-phase persistence: y_{t + h - 18} (strictly causal for h < 18)."""
    lookup_ts = index + pd.Timedelta(minutes=5 * (horizon_steps - ORBIT_STEPS))
    return aligned["Total_Solar_Power_W"].reindex(lookup_ts).to_numpy(dtype=float)


def quick_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute core regression metrics for split comparison."""
    err = y_pred - y_true
    return {
        "mae_W": round(float(mean_absolute_error(y_true, y_pred)), 5),
        "rmse_W": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 5),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "bias_W": round(float(np.mean(err)), 5),
    }


def profile_model(pipe_or_fn, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, is_baseline: bool = False) -> dict[str, float]:
    """Measure training wall-time (ms), batch/single inference latency (us/sample), and pickle size (KB)."""
    if is_baseline:
        t0 = time.perf_counter()
        _ = pipe_or_fn(X_test)
        batch_us = ((time.perf_counter() - t0) / len(X_test)) * 1e6
        return {
            "train_wall_time_ms": 0.0,
            "inference_latency_us_per_sample": round(float(batch_us), 3),
            "single_sample_latency_us": round(float(batch_us), 3),
            "model_size_kb": round(len(pickle.dumps({"type": "persistence"})) / 1024.0, 2),
        }

    from sklearn.base import clone

    fresh = clone(pipe_or_fn)
    t0 = time.perf_counter()
    fresh.fit(X_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    # Batch inference timing across 50 passes
    _ = fresh.predict(X_test)  # warm-up
    t1 = time.perf_counter()
    n_reps = 50
    for _ in range(n_reps):
        _ = fresh.predict(X_test)
    batch_us = ((time.perf_counter() - t1) / (n_reps * len(X_test))) * 1e6

    # Single-sample inference timing across 100 rows
    rows = [X_test.iloc[[i % len(X_test)]] for i in range(100)]
    t2 = time.perf_counter()
    for r in rows:
        _ = fresh.predict(r)
    single_us = ((time.perf_counter() - t2) / len(rows)) * 1e6

    size_kb = len(pickle.dumps(fresh)) / 1024.0
    return {
        "train_wall_time_ms": round(float(train_ms), 2),
        "inference_latency_us_per_sample": round(float(batch_us), 3),
        "single_sample_latency_us": round(float(single_us), 2),
        "model_size_kb": round(float(size_kb), 2),
    }


def tune_lgbm_on_val(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray) -> tuple[dict, int, float]:
    """Tune LightGBM hyperparameters cleanly on Validation split using Train-fit imputer."""
    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_va_i = imp.transform(X_va)

    best_rmse = np.inf
    best_params: dict = {}
    best_iter = 200
    grid = [
        {"num_leaves": nl, "max_depth": md, "learning_rate": lr, "colsample_bytree": cs, "reg_lambda": reg}
        for nl in (15, 31)
        for md in (4, 6, -1)
        for lr in (0.02, 0.04)
        for cs in (0.25, 0.5, 0.8)
        for reg in (1.0, 5.0)
    ]
    for cfg in grid:
        model = LGBMRegressor(
            n_estimators=2000,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.1,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
            **cfg,
        )
        model.fit(X_tr_i, y_tr, eval_X=X_va_i, eval_y=y_va, callbacks=[early_stopping(60, verbose=False)])
        rmse = float(np.sqrt(mean_squared_error(y_va, model.predict(X_va_i))))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = dict(cfg)
            best_iter = int(model.best_iteration_)
    return best_params, best_iter, best_rmse


def tune_xgb_on_val(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray) -> tuple[dict, int, float]:
    """Tune XGBoost hyperparameters cleanly on Validation split using Train-fit imputer."""
    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_va_i = imp.transform(X_va)

    best_rmse = np.inf
    best_params: dict = {}
    best_iter = 200
    grid = [
        {"max_depth": md, "colsample_bytree": cs, "reg_lambda": reg}
        for md in (3, 4, 6)
        for cs in (0.3, 0.5, 0.8)
        for reg in (1.0, 5.0)
    ]
    for cfg in grid:
        model = XGBRegressor(
            n_estimators=2000,
            learning_rate=0.02,
            subsample=0.8,
            min_child_weight=5,
            early_stopping_rounds=60,
            random_state=SEED,
            n_jobs=-1,
            **cfg,
        )
        model.fit(X_tr_i, y_tr, eval_set=[(X_va_i, y_va)], verbose=False)
        rmse = float(np.sqrt(mean_squared_error(y_va, model.predict(X_va_i))))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = dict(cfg)
            best_iter = int(model.best_iteration) + 1
    return best_params, best_iter, best_rmse


def tune_mlp_on_val(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray) -> tuple[dict, float]:
    """Tune MLPRegressor L2 alpha strictly on Validation split inside a Pipeline."""
    best_rmse = np.inf
    best_alpha = 0.1
    for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=alpha,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                max_iter=600,
                random_state=SEED,
            )),
        ])
        pipe.fit(X_tr, y_tr)
        rmse = float(np.sqrt(mean_squared_error(y_va, pipe.predict(X_va))))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
    return {"hidden_layer_sizes": [64, 32], "alpha": best_alpha}, best_rmse


def build_pipelines(lgbm_params: dict, lgbm_iter: int, xgb_params: dict, xgb_iter: int, mlp_alpha: float) -> dict[str, tuple[Pipeline, str]]:
    """Construct untrained sklearn Pipelines keyed by model name -> (Pipeline, feature_group)."""
    lgbm_kwargs = dict(
        n_estimators=lgbm_iter,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=0.1,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
        **lgbm_params,
    )
    return {
        "Ridge_Baseline": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 4, 30))),
            ]),
            "full_selected",
        ),
        "LightGBM": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", LGBMRegressor(**lgbm_kwargs)),
            ]),
            "full_selected",
        ),
        "LightGBM_TelemetryOnly": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", LGBMRegressor(**lgbm_kwargs)),
            ]),
            "telemetry_selected",
        ),
        "XGBoost": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", XGBRegressor(
                    n_estimators=xgb_iter,
                    learning_rate=0.02,
                    subsample=0.8,
                    min_child_weight=5,
                    random_state=SEED,
                    n_jobs=-1,
                    **xgb_params,
                )),
            ]),
            "full_selected",
        ),
        "MLP_Neural": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    alpha=mlp_alpha,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=20,
                    max_iter=600,
                    random_state=SEED,
                )),
            ]),
            "full_selected",
        ),
    }


def run_expanding_cv(
    train_val: pd.DataFrame,
    aligned: pd.DataFrame,
    pipelines: dict[str, tuple[Pipeline, str]],
    feature_groups: dict[str, list[str]],
    target_col: str,
) -> dict[str, dict]:
    """Run 5-fold expanding-window TimeSeriesSplit CV on Train+Val (May 1-22)."""
    from sklearn.base import clone

    tscv = TimeSeriesSplit(n_splits=5)
    y_all = train_val[target_col].to_numpy(dtype=float)
    cv_summary: dict[str, dict] = {
        name: {"fold_rmse": [], "fold_mae": []}
        for name in ["Persistence_Naive", "Persistence_Orbital", *pipelines.keys()]
    }

    for _, va_idx in tscv.split(train_val):
        va_slice = train_val.iloc[va_idx]
        y_va = y_all[va_idx]
        p_naive = va_slice["Total_Solar_Power_W"].to_numpy(dtype=float)
        p_orb = orbital_persistence_pred(va_slice.index, aligned, horizon_steps=1)
        for nm, pred in [("Persistence_Naive", p_naive), ("Persistence_Orbital", p_orb)]:
            cv_summary[nm]["fold_rmse"].append(round(float(np.sqrt(mean_squared_error(y_va, pred))), 5))
            cv_summary[nm]["fold_mae"].append(round(float(mean_absolute_error(y_va, pred)), 5))

    for tr_idx, va_idx in tscv.split(train_val):
        tr_slice = train_val.iloc[tr_idx]
        va_slice = train_val.iloc[va_idx]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        for name, (pipe, grp) in pipelines.items():
            cols = feature_groups[grp]
            m = clone(pipe).fit(tr_slice[cols], y_tr)
            pred = m.predict(va_slice[cols])
            cv_summary[name]["fold_rmse"].append(round(float(np.sqrt(mean_squared_error(y_va, pred))), 5))
            cv_summary[name]["fold_mae"].append(round(float(mean_absolute_error(y_va, pred)), 5))

    for name, d in cv_summary.items():
        d["cv_rmse_mean"] = round(float(np.mean(d["fold_rmse"])), 5)
        d["cv_rmse_std"] = round(float(np.std(d["fold_rmse"], ddof=1)), 5)
        d["cv_mae_mean"] = round(float(np.mean(d["fold_mae"])), 5)
        d["cv_mae_std"] = round(float(np.std(d["fold_mae"], ddof=1)), 5)
    return cv_summary


def run_multi_horizon_check(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    aligned: pd.DataFrame,
    full_cols: list[str],
    lgbm_params: dict,
    xgb_params: dict,
    mlp_alpha: float,
) -> dict[str, dict]:
    """Compare forecast skill across t+1 (5m), t+3 (15m), and t+18 (90m) on Holdout Test."""
    horizons = [(1, "target_power_t_plus_1"), (3, "target_power_t_plus_3"), (18, "target_power_t_plus_18")]
    out: dict[str, dict] = {}
    for h, col in horizons:
        tr_h = train.loc[train[col].notna()]
        va_h = val.loc[val[col].notna()]
        te_h = test.loc[test[col].notna()]
        y_tr = tr_h[col].to_numpy(dtype=float)
        y_va = va_h[col].to_numpy(dtype=float)
        y_te = te_h[col].to_numpy(dtype=float)

        # Tune tree stopping iterations on Validation for each horizon
        imp = SimpleImputer(strategy="median")
        X_tr_i = imp.fit_transform(tr_h[full_cols])
        X_va_i = imp.transform(va_h[full_cols])

        lgb_h = LGBMRegressor(
            n_estimators=2000, min_child_samples=20, subsample=0.8, subsample_freq=1,
            reg_alpha=0.1, random_state=SEED, n_jobs=-1, verbose=-1, **lgbm_params,
        )
        lgb_h.fit(X_tr_i, y_tr, eval_X=X_va_i, eval_y=y_va, callbacks=[early_stopping(60, verbose=False)])

        xgb_h = XGBRegressor(
            n_estimators=2000, learning_rate=0.02, subsample=0.8, min_child_weight=5,
            early_stopping_rounds=60, random_state=SEED, n_jobs=-1, **xgb_params,
        )
        xgb_h.fit(X_tr_i, y_tr, eval_set=[(X_va_i, y_va)], verbose=False)

        pipes = build_pipelines(lgbm_params, int(lgb_h.best_iteration_), xgb_params, int(xgb_h.best_iteration) + 1, mlp_alpha)
        res_h = {
            "n_test": int(len(y_te)),
            "Persistence_Naive": quick_metrics(y_te, te_h["Total_Solar_Power_W"].to_numpy(dtype=float)),
            "Persistence_Orbital": quick_metrics(y_te, orbital_persistence_pred(te_h.index, aligned, horizon_steps=h)),
        }
        for nm in ["Ridge_Baseline", "LightGBM", "XGBoost", "MLP_Neural"]:
            p = pipes[nm][0].fit(tr_h[full_cols], y_tr)
            res_h[nm] = quick_metrics(y_te, p.predict(te_h[full_cols]))
        out[f"t_plus_{h}_{h * 5}min"] = res_h
    return out


def main() -> None:
    _, aligned, train, val, test, report = load_splits()
    feature_groups = report["feature_groups"]
    full_cols = feature_groups["full_selected"]
    tel_cols = feature_groups["telemetry_selected"]
    target_col = "target_power_t_plus_1"

    y_tr = train[target_col].to_numpy(dtype=float)
    y_va = val[target_col].to_numpy(dtype=float)
    y_te = test[target_col].to_numpy(dtype=float)

    # 1. Hyperparameter tuning strictly on Validation
    lgbm_params, lgbm_iter, lgbm_val_rmse = tune_lgbm_on_val(train[full_cols], y_tr, val[full_cols], y_va)
    xgb_params, xgb_iter, xgb_val_rmse = tune_xgb_on_val(train[full_cols], y_tr, val[full_cols], y_va)
    mlp_cfg, mlp_val_rmse = tune_mlp_on_val(train[full_cols], y_tr, val[full_cols], y_va)

    # 2. Fit finalized Pipelines strictly on Train (May 1-18)
    pipelines = build_pipelines(lgbm_params, lgbm_iter, xgb_params, xgb_iter, mlp_cfg["alpha"])
    fitted: dict[str, Pipeline] = {}
    val_preds: dict[str, np.ndarray] = {
        "Persistence_Naive": val["Total_Solar_Power_W"].to_numpy(dtype=float),
        "Persistence_Orbital": orbital_persistence_pred(val.index, aligned, horizon_steps=1),
    }
    test_preds: dict[str, np.ndarray] = {
        "Persistence_Naive": test["Total_Solar_Power_W"].to_numpy(dtype=float),
        "Persistence_Orbital": orbital_persistence_pred(test.index, aligned, horizon_steps=1),
    }
    for name, (pipe, grp) in pipelines.items():
        cols = feature_groups[grp]
        pipe.fit(train[cols], y_tr)
        fitted[name] = pipe
        val_preds[name] = pipe.predict(val[cols])
        test_preds[name] = pipe.predict(test[cols])

    # Sanity check: orbital persistence matches shift(17) identically on Val & Test
    assert np.allclose(test_preds["Persistence_Orbital"], pd.concat([train, val, test])["Total_Solar_Power_W"].shift(17).loc[test.index].to_numpy())

    # 3. 5-fold expanding-window CV on Train+Val (May 1-22)
    train_val = pd.concat([train, val], axis=0)
    cv_summary = run_expanding_cv(train_val, aligned, pipelines, feature_groups, target_col)

    # 4. Operational & Computational Profiling
    profiling: dict[str, dict] = {
        "Persistence_Naive": profile_model(lambda df_: df_["Total_Solar_Power_W"].to_numpy(), train, y_tr, test, is_baseline=True),
        "Persistence_Orbital": profile_model(lambda df_: df_["total_power_lag_18"].to_numpy(), train, y_tr, test, is_baseline=True),
    }
    for name, (pipe, grp) in pipelines.items():
        cols = feature_groups[grp]
        profiling[name] = profile_model(pipe, train[cols], y_tr, test[cols], is_baseline=False)

    # 5. Multi-horizon check (t+1, t+3, t+18)
    multi_horizon = run_multi_horizon_check(
        train, val, test, aligned, full_cols, lgbm_params, xgb_params, mlp_cfg["alpha"]
    )

    # 6. Export predictions & serialized LightGBM pipeline for SHAP
    meta_cols = ["Total_Solar_Power_W", "SYM_H", "AE", "is_illuminated", "Panel1_Power_W", "Panel2_Power_W"]
    for split_df, preds_dict, out_csv in [
        (val, val_preds, OUT_VAL_PREDS),
        (test, test_preds, OUT_TEST_PREDS),
    ]:
        df_out = pd.DataFrame({"y_true": split_df[target_col].to_numpy(dtype=float)}, index=split_df.index)
        for mname, arr in preds_dict.items():
            df_out[mname] = arr
        for mcol in meta_cols:
            df_out[mcol] = split_df[mcol].to_numpy()
        df_out.to_csv(out_csv)

    with OUT_LGBM_PKL.open("wb") as f:
        pickle.dump(fitted["LightGBM"], f)

    val_summary = {m: quick_metrics(y_va, p) for m, p in val_preds.items()}
    test_summary = {m: quick_metrics(y_te, p) for m, p in test_preds.items()}
    best_val_model = min(val_summary, key=lambda k: val_summary[k]["rmse_W"])

    results = {
        "splits": {
            "train_range": [train.index.min().isoformat(), train.index.max().isoformat()],
            "val_range": [val.index.min().isoformat(), val.index.max().isoformat()],
            "test_range": [test.index.min().isoformat(), test.index.max().isoformat()],
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "train_val_cv_rows": int(len(train_val)),
        },
        "feature_counts": {"full_selected": len(full_cols), "telemetry_selected": len(tel_cols)},
        "tuned_hyperparameters": {
            "Ridge_Baseline": {"alpha_selected": float(fitted["Ridge_Baseline"].named_steps["model"].alpha_)},
            "LightGBM": {**lgbm_params, "n_estimators": lgbm_iter, "min_child_samples": 20, "subsample": 0.8, "reg_alpha": 0.1, "val_rmse": round(lgbm_val_rmse, 5)},
            "LightGBM_TelemetryOnly": {**lgbm_params, "n_estimators": lgbm_iter, "note": "Identical tuned params on telemetry_selected"},
            "XGBoost": {**xgb_params, "n_estimators": xgb_iter, "learning_rate": 0.02, "subsample": 0.8, "min_child_weight": 5, "val_rmse": round(xgb_val_rmse, 5)},
            "MLP_Neural": {**mlp_cfg, "early_stopping": True, "val_rmse": round(mlp_val_rmse, 5)},
        },
        "best_model_by_val_rmse": best_val_model,
        "validation_metrics_t_plus_1": val_summary,
        "test_metrics_t_plus_1": test_summary,
        "timeseriessplit_5fold_cv": cv_summary,
        "operational_profiling": profiling,
        "multi_horizon_test_skill": multi_horizon,
    }
    OUT_RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"[models] Best by Val RMSE: {best_val_model} (Val RMSE={val_summary[best_val_model]['rmse_W']:.4f} W)")
    for m in test_summary:
        print(
            f"  {m:23s} | Val RMSE={val_summary[m]['rmse_W']:.4f} | "
            f"Test RMSE={test_summary[m]['rmse_W']:.4f} MAE={test_summary[m]['mae_W']:.4f} R2={test_summary[m]['r2']:.4f} | "
            f"CV={cv_summary[m]['cv_rmse_mean']:.4f}+/-{cv_summary[m]['cv_rmse_std']:.4f} | "
            f"Size={profiling[m]['model_size_kb']:.1f}KB Lat={profiling[m]['inference_latency_us_per_sample']:.2f}us"
        )
    print(f"[models] Saved -> {OUT_RESULTS}, {OUT_TEST_PREDS}, {OUT_LGBM_PKL}")


if __name__ == "__main__":
    main()
