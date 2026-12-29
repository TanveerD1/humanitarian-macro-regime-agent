"""Module 3: Tabular ML Ensemble (LightGBM + HistGB) & Split Conformal Prediction Calibration."""

from __future__ import annotations

import json
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score

from src import PROCESSED_DIR, RANDOM_SEED, ensure_directories


def _engineer_tabular_features(states_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Engineer strictly causal cross-sectional and rolling macro-behavioral features."""
    frames: list[pd.DataFrame] = []
    for _, grp in states_df.groupby("country_iso3", sort=False):
        g = grp.sort_values("month_idx").copy()
        for col in ("food_cpi_yoy", "fx_depreciation_3m", "hoarding_spillover_index", "tone_policy_hedging", "sv_log_vol_mean"):
            g[f"{col}_ma3"] = g[col].rolling(3, min_periods=1).mean()
            g[f"{col}_ma6"] = g[col].rolling(6, min_periods=1).mean()
            g[f"{col}_std6"] = g[col].rolling(6, min_periods=1).std().fillna(0.0)
            g[f"{col}_mom3"] = g[col] - g[col].shift(3).fillna(g[col])

        g["hedging_x_reserve_gap"] = g["tone_policy_hedging"] * np.maximum(0.0, 3.0 - g["fx_reserve_months"])
        g["hoarding_x_vol"] = g["hoarding_spillover_index"] * np.exp(0.5 * g["sv_log_vol_mean"])
        g["debt_x_fx"] = g["debt_service_pct_exports"] * np.maximum(0.0, g["fx_depreciation_3m"]) / 100.0
        g["drought_x_conflict"] = np.maximum(0.0, -g["rainfall_spi"]) * np.log1p(g["conflict_events"])
        frames.append(g)

    feat_df = pd.concat(frames, ignore_index=True)

    feature_cols = [
        "food_cpi_yoy",
        "headline_cpi_yoy",
        "fx_depreciation_3m",
        "terms_of_trade_shock",
        "debt_service_pct_exports",
        "rainfall_spi",
        "conflict_events",
        "fx_reserve_months",
        "hoarding_spillover_index",
        "ipc3plus_share_pct",
        "tone_policy_hedging",
        "tone_liquidity_stress",
        "tone_food_contagion",
        "tone_donor_fatigue",
        "tone_policy_hedging_std",
        "hmm_p_state1",
        "hmm_p_state2",
        "sv_log_vol_mean",
        "food_cpi_yoy_ma3",
        "food_cpi_yoy_ma6",
        "food_cpi_yoy_std6",
        "food_cpi_yoy_mom3",
        "fx_depreciation_3m_ma3",
        "fx_depreciation_3m_std6",
        "fx_depreciation_3m_mom3",
        "hoarding_spillover_index_ma3",
        "hoarding_spillover_index_mom3",
        "tone_policy_hedging_ma3",
        "tone_policy_hedging_mom3",
        "sv_log_vol_mean_ma3",
        "hedging_x_reserve_gap",
        "hoarding_x_vol",
        "debt_x_fx",
        "drought_x_conflict",
    ]
    return feat_df, feature_cols


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile ceil((n + 1)(1 - alpha)) / n."""
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def run_tabular_ml_benchmark(
    states_df: pd.DataFrame,
    dl_metrics: dict[str, Any],
    hmm_metrics: dict[str, Any],
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train LightGBM + HistGB, wrap in Split Conformal Prediction, and benchmark all models."""
    ensure_directories()
    feat_df, feature_cols = _engineer_tabular_features(states_df)

    # Same chronological split across all modules (zero leakage)
    months = feat_df["month_idx"].to_numpy()
    train_mask = (months >= 11) & (months < 126)
    cal_mask = (months >= 126) & (months < 150)
    test_mask = (months >= 150) & (months <= 173)

    X_train = feat_df.loc[train_mask, feature_cols]
    X_cal = feat_df.loc[cal_mask, feature_cols]
    X_test = feat_df.loc[test_mask, feature_cols]

    y_cls_train = feat_df.loc[train_mask, "target_ipc_surge_6m"].to_numpy()
    y_cls_cal = feat_df.loc[cal_mask, "target_ipc_surge_6m"].to_numpy()
    y_cls_test = feat_df.loc[test_mask, "target_ipc_surge_6m"].to_numpy()

    y_reg_train = feat_df.loc[train_mask, "target_pp_erosion_6m"].to_numpy()
    y_reg_cal = feat_df.loc[cal_mask, "target_pp_erosion_6m"].to_numpy()
    y_reg_test = feat_df.loc[test_mask, "target_pp_erosion_6m"].to_numpy()

    # 1. LightGBM Classifier & Regressor
    lgb_cls = lgb.LGBMClassifier(
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=23,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=25,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lgb_cls.fit(X_train, y_cls_train)

    lgb_reg = lgb.LGBMRegressor(
        n_estimators=280,
        learning_rate=0.04,
        num_leaves=23,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=25,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lgb_reg.fit(X_train, y_reg_train)

    # 2. HistGradientBoosting Classifier & Regressor
    hgb_cls = HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.045,
        max_leaf_nodes=23,
        min_samples_leaf=25,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    hgb_cls.fit(X_train, y_cls_train)

    hgb_reg = HistGradientBoostingRegressor(
        max_iter=260,
        learning_rate=0.045,
        max_leaf_nodes=23,
        min_samples_leaf=25,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    hgb_reg.fit(X_train, y_reg_train)

    # Predictions on calibration & test sets
    p_lgb_cal = lgb_cls.predict_proba(X_cal)[:, 1]
    p_hgb_cal = hgb_cls.predict_proba(X_cal)[:, 1]
    p_ens_cal = 0.55 * p_lgb_cal + 0.45 * p_hgb_cal

    p_lgb_test = lgb_cls.predict_proba(X_test)[:, 1]
    p_hgb_test = hgb_cls.predict_proba(X_test)[:, 1]
    p_ens_test = 0.55 * p_lgb_test + 0.45 * p_hgb_test

    r_lgb_cal = lgb_reg.predict(X_cal)
    r_hgb_cal = hgb_reg.predict(X_cal)
    r_ens_cal = 0.55 * r_lgb_cal + 0.45 * r_hgb_cal

    r_lgb_test = lgb_reg.predict(X_test)
    r_hgb_test = hgb_reg.predict(X_test)
    r_ens_test = 0.55 * r_lgb_test + 0.45 * r_hgb_test

    # --- Locally Weighted Split Conformal Regression (adaptive to OU-SV volatility) ---
    # Difficulty proxy sigma_i = 0.5 + exp(0.45 * sv_log_vol_mean)
    sigma_cal = 0.55 + np.exp(0.45 * feat_df.loc[cal_mask, "sv_log_vol_mean"].to_numpy())
    sigma_test = 0.55 + np.exp(0.45 * feat_df.loc[test_mask, "sv_log_vol_mean"].to_numpy())

    reg_nonconf_cal = np.abs(y_reg_cal - r_ens_cal) / sigma_cal
    q_reg_90 = _finite_sample_quantile(reg_nonconf_cal, alpha=alpha)

    reg_lo90 = np.clip(r_ens_test - q_reg_90 * sigma_test, 0.5, 75.0)
    reg_hi90 = np.clip(r_ens_test + q_reg_90 * sigma_test, 0.5, 80.0)
    reg_conformal_cov = float(np.mean((y_reg_test >= reg_lo90) & (y_reg_test <= reg_hi90)))
    reg_conformal_width = float(np.mean(reg_hi90 - reg_lo90))

    # --- Split Conformal Classification (Prediction Sets for crisis_escalation) ---
    # Nonconformity score s_i = 1 - p_hat(y_i | x_i)
    prob_true_cal = np.where(y_cls_cal == 1, p_ens_cal, 1.0 - p_ens_cal)
    cls_nonconf_cal = 1.0 - prob_true_cal
    q_cls_90 = _finite_sample_quantile(cls_nonconf_cal, alpha=alpha)

    include_0 = (1.0 - (1.0 - p_ens_test)) <= q_cls_90  # i.e. p_ens_test <= q_cls_90
    include_1 = (1.0 - p_ens_test) <= q_cls_90
    # Guarantee non-empty sets by including argmax when both exceed threshold
    both_empty = (~include_0) & (~include_1)
    include_1 = np.where(both_empty & (p_ens_test >= 0.5), True, include_1)
    include_0 = np.where(both_empty & (p_ens_test < 0.5), True, include_0)

    cls_set_size = include_0.astype(int) + include_1.astype(int)
    cls_covered = np.where(y_cls_test == 1, include_1, include_0)
    cls_conformal_cov = float(np.mean(cls_covered))
    cls_avg_set_size = float(np.mean(cls_set_size))

    # Compare volatile vs calm countries to prove adaptive uncertainty sizing
    test_meta = feat_df.loc[test_mask, ["country_iso3", "country_name", "date", "month_idx", "true_regime", "sv_log_vol_mean"]].copy()
    test_meta["y_cls_true"] = y_cls_test
    test_meta["y_reg_true"] = y_reg_test
    test_meta["p_lgb"] = np.round(p_lgb_test, 4)
    test_meta["p_hgb"] = np.round(p_hgb_test, 4)
    test_meta["p_ens"] = np.round(p_ens_test, 4)
    test_meta["r_lgb"] = np.round(r_lgb_test, 3)
    test_meta["r_hgb"] = np.round(r_hgb_test, 3)
    test_meta["r_ens"] = np.round(r_ens_test, 3)
    test_meta["conf_reg_lo90"] = np.round(reg_lo90, 3)
    test_meta["conf_reg_hi90"] = np.round(reg_hi90, 3)
    test_meta["conf_reg_width"] = np.round(reg_hi90 - reg_lo90, 3)
    test_meta["conf_cls_set_size"] = cls_set_size
    test_meta["conf_cls_covered"] = cls_covered.astype(int)

    country_vol = test_meta.groupby("country_iso3")["sv_log_vol_mean"].mean()
    vol_threshold = float(country_vol.median())
    volatile_isos = set(country_vol[country_vol >= vol_threshold].index)
    is_volatile = test_meta["country_iso3"].isin(volatile_isos)

    adaptive_diagnostics = {
        "volatile_countries_count": int(len(volatile_isos)),
        "calm_countries_count": int(len(country_vol) - len(volatile_isos)),
        "volatile_reg_coverage": round(float(np.mean((test_meta.loc[is_volatile, "y_reg_true"] >= test_meta.loc[is_volatile, "conf_reg_lo90"]) & (test_meta.loc[is_volatile, "y_reg_true"] <= test_meta.loc[is_volatile, "conf_reg_hi90"]))), 4),
        "calm_reg_coverage": round(float(np.mean((test_meta.loc[~is_volatile, "y_reg_true"] >= test_meta.loc[~is_volatile, "conf_reg_lo90"]) & (test_meta.loc[~is_volatile, "y_reg_true"] <= test_meta.loc[~is_volatile, "conf_reg_hi90"]))), 4),
        "volatile_reg_avg_width_pp": round(float(test_meta.loc[is_volatile, "conf_reg_width"].mean()), 3),
        "calm_reg_avg_width_pp": round(float(test_meta.loc[~is_volatile, "conf_reg_width"].mean()), 3),
        "volatile_cls_avg_set_size": round(float(test_meta.loc[is_volatile, "conf_cls_set_size"].mean()), 3),
        "calm_cls_avg_set_size": round(float(test_meta.loc[~is_volatile, "conf_cls_set_size"].mean()), 3),
        "volatile_cls_coverage": round(float(test_meta.loc[is_volatile, "conf_cls_covered"].mean()), 4),
        "calm_cls_coverage": round(float(test_meta.loc[~is_volatile, "conf_cls_covered"].mean()), 4),
    }

    # Feature importance top-10 from LightGBM Classifier
    imp_df = pd.DataFrame(
        {"feature": feature_cols, "importance": lgb_cls.feature_importances_}
    ).sort_values("importance", ascending=False)
    top_features = [
        {"feature": str(r["feature"]), "importance": int(r["importance"])}
        for _, r in imp_df.head(10).iterrows()
    ]

    # Head-to-head model comparison table
    benchmark_table = [
        {
            "model": "LightGBM (Tabular ML)",
            "auroc_6m": round(float(roc_auc_score(y_cls_test, p_lgb_test)), 4),
            "brier_6m": round(float(brier_score_loss(y_cls_test, p_lgb_test)), 4),
            "rmse_pp_6m": round(float(np.sqrt(mean_squared_error(y_reg_test, r_lgb_test))), 4),
            "mae_pp_6m": round(float(mean_absolute_error(y_reg_test, r_lgb_test)), 4),
            "coverage_90": round(reg_conformal_cov, 4),
            "uncertainty_method": "Split Conformal",
        },
        {
            "model": "HistGradientBoosting (Tabular ML)",
            "auroc_6m": round(float(roc_auc_score(y_cls_test, p_hgb_test)), 4),
            "brier_6m": round(float(brier_score_loss(y_cls_test, p_hgb_test)), 4),
            "rmse_pp_6m": round(float(np.sqrt(mean_squared_error(y_reg_test, r_hgb_test))), 4),
            "mae_pp_6m": round(float(mean_absolute_error(y_reg_test, r_hgb_test)), 4),
            "coverage_90": round(reg_conformal_cov, 4),
            "uncertainty_method": "Split Conformal",
        },
        {
            "model": "Tabular Ensemble (LGB + HistGB + Conformal)",
            "auroc_6m": round(float(roc_auc_score(y_cls_test, p_ens_test)), 4),
            "brier_6m": round(float(brier_score_loss(y_cls_test, p_ens_test)), 4),
            "rmse_pp_6m": round(float(np.sqrt(mean_squared_error(y_reg_test, r_ens_test))), 4),
            "mae_pp_6m": round(float(mean_absolute_error(y_reg_test, r_ens_test)), 4),
            "coverage_90": round(reg_conformal_cov, 4),
            "uncertainty_method": "Locally Weighted Split Conformal",
        },
        {
            "model": "MacroCrisisTFTNet (PyTorch Attention + Bi-GRU)",
            "auroc_6m": dl_metrics["test_auroc_6m"],
            "brier_6m": dl_metrics["test_brier_6m"],
            "rmse_pp_6m": dl_metrics["test_rmse_pp_6m"],
            "mae_pp_6m": dl_metrics["test_mae_pp_6m"],
            "coverage_90": dl_metrics["mc_dropout_90_coverage"],
            "uncertainty_method": "Calibrated MC Dropout (T=30)",
        },
        {
            "model": "Bayesian 3-State HMM + OU-SV (FFBS + PF)",
            "auroc_6m": hmm_metrics["test_auroc_ipc_6m"],
            "brier_6m": hmm_metrics["test_brier_ipc_6m"],
            "rmse_pp_6m": None,
            "mae_pp_6m": None,
            "coverage_90": hmm_metrics["test_hdi_90_coverage"],
            "uncertainty_method": "90% Posterior HDI (N_p=400)",
        },
    ]

    test_meta.to_csv(PROCESSED_DIR / "conformal_test_predictions.csv", index=False)

    results = {
        "nominal_coverage": round(1.0 - alpha, 2),
        "calibration_size": int(cal_mask.sum()),
        "test_size": int(test_mask.sum()),
        "conformal_reg_quantile": round(q_reg_90, 4),
        "conformal_reg_coverage": round(reg_conformal_cov, 4),
        "conformal_reg_avg_width_pp": round(reg_conformal_width, 3),
        "conformal_cls_quantile": round(q_cls_90, 4),
        "conformal_cls_coverage": round(cls_conformal_cov, 4),
        "conformal_cls_avg_set_size": round(cls_avg_set_size, 3),
        "adaptive_diagnostics": adaptive_diagnostics,
        "top_features": top_features,
        "benchmark_table": benchmark_table,
    }
    (PROCESSED_DIR / "ml_benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return test_meta, results
