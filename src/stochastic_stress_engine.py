"""Module 4: Correlated Merton Jump-Diffusion & Monte Carlo Crisis-Finance Stress Engine."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src import PROCESSED_DIR, RANDOM_SEED, ensure_directories

# Monthly food-basket cost per beneficiary household (USD baseline) for 6-month support
BASELINE_BASKET_USD_PER_BENEFICIARY: float = 115.0


def simulate_country_stress(
    country_row: pd.Series | dict[str, Any],
    commitment_usd: float = 10_000_000.0,
    trigger_threshold: float = 0.35,
    n_sim: int = 1000,
    horizon_weeks: int = 26,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run N_sim correlated Merton Jump-Diffusion + Regime-Conditioned Copula stress paths.

    Compares:
      1. Unhedged Reactive Donor Disbursement
      2. Static Currency Reserve Buffer
      3. Regime-Triggered Parametric Anticipatory Financing (CERF / Start Ready)
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 52.0
    sqrt_dt = np.sqrt(dt)

    p0 = float(country_row["hmm_p_state0"])
    p1 = float(country_row["hmm_p_state1"])
    p2 = float(country_row["hmm_p_state2"])
    probs_init = np.array([p0, p1, p2], dtype=float)
    probs_init = probs_init / max(1e-9, probs_init.sum())

    food_cpi = float(country_row["food_cpi_yoy"]) / 100.0
    fx_3m = float(country_row["fx_depreciation_3m"]) / 100.0
    log_vol = float(country_row["sv_log_vol_mean"])
    vol_mult = float(np.clip(np.exp(0.35 * log_vol), 0.65, 2.2))

    # Weekly Markov regime switching during 26-week horizon
    weekly_trans = np.array(
        [
            [0.975, 0.022, 0.003],
            [0.024, 0.942, 0.034],
            [0.004, 0.026, 0.970],
        ],
        dtype=float,
    )

    # Regime-specific Jump-Diffusion parameters (annualized)
    # Drift for local food basket inflation & parallel/official FX pass-through wedge
    mu_food_reg = np.array([max(0.06, 0.55 * food_cpi), max(0.16, 1.00 * food_cpi), max(0.34, 1.45 * food_cpi)])
    mu_fx_reg = np.array([max(0.02, 0.50 * fx_3m * 2.0), max(0.09, 0.85 * fx_3m * 2.0), max(0.22, 1.20 * fx_3m * 2.0)])
    sig_food_reg = np.array([0.11, 0.22, 0.36]) * vol_mult
    sig_fx_reg = np.array([0.08, 0.18, 0.32]) * vol_mult
    # Regime-conditioned Gaussian copula correlation between FX depreciation and staple inflation
    rho_reg = np.array([0.28, 0.56, 0.82])
    # Compound Poisson jump intensities (annualized shocks: sudden devaluation / conflict blockade)
    lam_reg = np.array([0.25, 1.10, 3.20])
    jump_food_mean = np.array([0.03, 0.065, 0.115])
    jump_fx_mean = np.array([0.02, 0.055, 0.105])

    states = rng.choice(3, size=n_sim, p=probs_init)
    food_idx = np.ones((n_sim, horizon_weeks + 1), dtype=float)
    fx_wedge = np.ones((n_sim, horizon_weeks + 1), dtype=float)
    basket_pp_reactive = np.ones((n_sim, horizon_weeks + 1), dtype=float)
    basket_pp_anticipatory = np.ones((n_sim, horizon_weeks + 1), dtype=float)

    # Parametric anticipatory trigger fires immediately when Bayesian P(State 2) > threshold
    triggered = p2 > trigger_threshold

    for w in range(1, horizon_weeks + 1):
        # Vectorized state transitions
        u_tr = rng.random(n_sim)
        p_row = weekly_trans[states]
        cdf = np.cumsum(p_row, axis=1)
        states = (u_tr[:, None] > cdf).sum(axis=1)
        states = np.clip(states, 0, 2)

        # Correlated Brownian shocks via 2x2 Cholesky per regime
        z1 = rng.normal(size=n_sim)
        z2 = rng.normal(size=n_sim)
        rho = rho_reg[states]
        w_fx = z1
        w_food = rho * z1 + np.sqrt(np.maximum(1e-6, 1.0 - rho ** 2)) * z2

        # Compound Poisson jumps (shared macro-shock arrivals)
        n_jumps = rng.poisson(lam_reg[states] * dt)
        has_jump = n_jumps > 0
        j_food = np.zeros(n_sim, dtype=float)
        j_fx = np.zeros(n_sim, dtype=float)
        if np.any(has_jump):
            cnt = n_jumps[has_jump]
            j_food[has_jump] = cnt * np.maximum(0.01, rng.normal(jump_food_mean[states[has_jump]], 0.03))
            j_fx[has_jump] = cnt * np.maximum(0.01, rng.normal(jump_fx_mean[states[has_jump]], 0.03))

        # Merton Jump-Diffusion updates
        d_log_food = (
            (mu_food_reg[states] - 0.5 * sig_food_reg[states] ** 2) * dt
            + sig_food_reg[states] * sqrt_dt * w_food
            + j_food
        )
        d_log_fx = (
            (mu_fx_reg[states] - 0.5 * sig_fx_reg[states] ** 2) * dt
            + sig_fx_reg[states] * sqrt_dt * w_fx
            + j_fx
        )

        food_idx[:, w] = food_idx[:, w - 1] * np.exp(np.clip(d_log_food, -0.25, 0.45))
        fx_wedge[:, w] = fx_wedge[:, w - 1] * np.exp(np.clip(d_log_fx, -0.25, 0.45))

        # Purchasing power erosion index (1.0 = full baseline basket; <1.0 = eroded basket)
        # In humanitarian crises, local staple inflation + parallel FX spread / procurement friction
        # outpaces official donor USD conversion rates.
        effective_cost_mult = 0.62 * food_idx[:, w] + 0.38 * fx_wedge[:, w]
        basket_pp_reactive[:, w] = np.clip(1.0 / np.maximum(0.85, effective_cost_mult), 0.32, 1.05)

        if triggered:
            # Parametric anticipatory release locks in 72% of basket procurement in weeks 1-6
            # at near-initial prices (minus 1.6% pre-positioning / basis friction)
            locked_cost = 0.72 * (0.62 * food_idx[:, min(w, 4)] + 0.38 * fx_wedge[:, min(w, 4)]) * 1.016
            floating_cost = 0.28 * effective_cost_mult
            basket_pp_anticipatory[:, w] = np.clip(1.0 / np.maximum(0.85, locked_cost + floating_cost), 0.48, 1.05)
        else:
            # Not triggered at t=0: monitors and triggers mid-horizon if cumulative erosion > 14%
            late_cost = 0.35 * (0.62 * food_idx[:, min(w, 12)] + 0.38 * fx_wedge[:, min(w, 12)]) * 1.01
            basket_pp_anticipatory[:, w] = np.clip(1.0 / np.maximum(0.85, late_cost + 0.65 * effective_cost_mult), 0.38, 1.05)

    # Terminal effective purchasing power across 3 disbursement schedules:
    # 1. Reactive: 80% disbursed in weeks 16-26 (after appeal mobilization delay)
    pp_reactive_term = 0.20 * basket_pp_reactive[:, 10:16].mean(axis=1) + 0.80 * basket_pp_reactive[:, 16:].mean(axis=1)
    # 2. Static Currency Reserve Buffer: holds 12% reserve cushion (earns 0% real basket if unused, offsets 42% of FX wedge)
    effective_cost_buffer = 0.62 * food_idx[:, 12:].mean(axis=1) + 0.38 * (1.0 + 0.58 * (fx_wedge[:, 12:].mean(axis=1) - 1.0))
    pp_buffer_term = np.clip(0.965 / np.maximum(0.85, effective_cost_buffer), 0.38, 1.04)
    # 3. Parametric Anticipatory Financing (CERF / Start Ready):
    if triggered:
        # Rapid release weeks 2-8 + small false-alarm carrying cost (1.5%) if country stayed benign
        pp_anticipatory_term = 0.78 * basket_pp_anticipatory[:, 2:10].mean(axis=1) + 0.22 * basket_pp_anticipatory[:, 10:].mean(axis=1)
        # Apply 1.2% carrying cost if path never suffered >6% reactive erosion
        no_crisis = (1.0 - pp_reactive_term) < 0.06
        pp_anticipatory_term = np.where(no_crisis, pp_anticipatory_term * 0.988, pp_anticipatory_term)
    else:
        pp_anticipatory_term = 0.45 * basket_pp_anticipatory[:, 8:16].mean(axis=1) + 0.55 * basket_pp_anticipatory[:, 16:].mean(axis=1)

    erosion_reactive = np.clip((1.0 - pp_reactive_term) * 100.0, 0.0, 75.0)
    erosion_buffer = np.clip((1.0 - pp_buffer_term) * 100.0, 0.0, 75.0)
    erosion_anticipatory = np.clip((1.0 - pp_anticipatory_term) * 100.0, 0.0, 75.0)

    def _risk_stats(erosion: np.ndarray, pp_term: np.ndarray) -> dict[str, float]:
        var95 = float(np.percentile(erosion, 95))
        tail = erosion[erosion >= var95]
        cvar95 = float(tail.mean()) if len(tail) else var95
        prob_gt25 = float(np.mean(erosion > 25.0))
        beneficiaries = (commitment_usd / BASELINE_BASKET_USD_PER_BENEFICIARY) * pp_term
        return {
            "mean_erosion_pct": round(float(erosion.mean()), 2),
            "median_erosion_pct": round(float(np.median(erosion)), 2),
            "var95_erosion_pct": round(var95, 2),
            "cvar95_erosion_pct": round(cvar95, 2),
            "prob_erosion_gt25": round(prob_gt25, 4),
            "mean_beneficiaries": round(float(beneficiaries.mean()), 0),
            "beneficiaries_p05": round(float(np.percentile(beneficiaries, 5)), 0),
            "beneficiaries_p95": round(float(np.percentile(beneficiaries, 95)), 0),
        }

    stats_reactive = _risk_stats(erosion_reactive, pp_reactive_term)
    stats_buffer = _risk_stats(erosion_buffer, pp_buffer_term)
    stats_anticipatory = _risk_stats(erosion_anticipatory, pp_anticipatory_term)

    # Additional beneficiaries reached per $10M committed (normalized + scaled)
    scale_10m = 10_000_000.0 / BASELINE_BASKET_USD_PER_BENEFICIARY
    delta_ben_10m = (pp_anticipatory_term - pp_reactive_term) * scale_10m
    delta_ben_scaled = (pp_anticipatory_term - pp_reactive_term) * (commitment_usd / BASELINE_BASKET_USD_PER_BENEFICIARY)

    # Fan-chart percentiles over 26 weeks (as % of initial purchasing power)
    weeks = list(range(horizon_weeks + 1))
    fan_reactive = {
        f"p{q}": np.round(np.percentile(basket_pp_reactive * 100.0, q, axis=0), 2).tolist()
        for q in (5, 25, 50, 75, 95)
    }
    fan_anticipatory = {
        f"p{q}": np.round(np.percentile(basket_pp_anticipatory * 100.0, q, axis=0), 2).tolist()
        for q in (5, 25, 50, 75, 95)
    }

    return {
        "country_iso3": str(country_row["country_iso3"]),
        "country_name": str(country_row["country_name"]),
        "p_state2": round(p2, 4),
        "trigger_threshold": round(trigger_threshold, 3),
        "anticipatory_triggered": bool(triggered),
        "commitment_usd": float(commitment_usd),
        "n_sim": int(n_sim),
        "reactive": stats_reactive,
        "reserve_buffer": stats_buffer,
        "anticipatory": stats_anticipatory,
        "cvar95_reduction_pp": round(stats_reactive["cvar95_erosion_pct"] - stats_anticipatory["cvar95_erosion_pct"], 2),
        "additional_beneficiaries_per_10m": round(float(delta_ben_10m.mean()), 0),
        "additional_beneficiaries_per_10m_ci95": [
            round(float(np.percentile(delta_ben_10m, 2.5)), 0),
            round(float(np.percentile(delta_ben_10m, 97.5)), 0),
        ],
        "additional_beneficiaries_commitment": round(float(delta_ben_scaled.mean()), 0),
        "weeks": weeks,
        "fan_reactive": fan_reactive,
        "fan_anticipatory": fan_anticipatory,
    }


def run_portfolio_stress_tests(
    states_df: pd.DataFrame,
    commitment_usd: float = 10_000_000.0,
    trigger_threshold: float = 0.35,
    n_sim: int = 1000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute 1,000-path Jump-Diffusion stress tests across all 24 countries at latest month."""
    ensure_directories()
    latest = states_df.sort_values("month_idx").groupby("country_iso3", as_index=False).last()

    summary_rows: list[dict[str, Any]] = []
    sample_paths: dict[str, Any] = {}

    for idx, row in latest.iterrows():
        res = simulate_country_stress(
            country_row=row,
            commitment_usd=commitment_usd,
            trigger_threshold=trigger_threshold,
            n_sim=n_sim,
            seed=RANDOM_SEED + 500 + int(idx),
        )
        summary_rows.append(
            {
                "country_iso3": res["country_iso3"],
                "country_name": res["country_name"],
                "p_state2": res["p_state2"],
                "anticipatory_triggered": res["anticipatory_triggered"],
                "reactive_mean_erosion_pct": res["reactive"]["mean_erosion_pct"],
                "reactive_cvar95_pct": res["reactive"]["cvar95_erosion_pct"],
                "reactive_prob_gt25": res["reactive"]["prob_erosion_gt25"],
                "buffer_cvar95_pct": res["reserve_buffer"]["cvar95_erosion_pct"],
                "anticipatory_mean_erosion_pct": res["anticipatory"]["mean_erosion_pct"],
                "anticipatory_cvar95_pct": res["anticipatory"]["cvar95_erosion_pct"],
                "anticipatory_prob_gt25": res["anticipatory"]["prob_erosion_gt25"],
                "cvar95_reduction_pp": res["cvar95_reduction_pp"],
                "add_beneficiaries_per_10m": res["additional_beneficiaries_per_10m"],
                "add_beneficiaries_ci95_lo": res["additional_beneficiaries_per_10m_ci95"][0],
                "add_beneficiaries_ci95_hi": res["additional_beneficiaries_per_10m_ci95"][1],
            }
        )
        if res["country_iso3"] in {"ETH", "SDN", "YEM", "HTI", "SSD", "NGA", "KEN"}:
            sample_paths[res["country_iso3"]] = res

    summary_df = pd.DataFrame(summary_rows).sort_values("reactive_cvar95_pct", ascending=False).reset_index(drop=True)
    summary_df.to_csv(PROCESSED_DIR / "stress_test_summary.csv", index=False)
    (PROCESSED_DIR / "stress_test_paths_sample.json").write_text(json.dumps(sample_paths, indent=2), encoding="utf-8")

    triggered_df = summary_df[summary_df["anticipatory_triggered"]]
    portfolio_metrics = {
        "n_sim_per_country": n_sim,
        "horizon_months": 6,
        "trigger_threshold": trigger_threshold,
        "commitment_usd_baseline": commitment_usd,
        "countries_triggered": int(len(triggered_df)),
        "triggered_iso3": triggered_df["country_iso3"].tolist(),
        "mean_reactive_cvar95_triggered": round(float(triggered_df["reactive_cvar95_pct"].mean()), 2) if len(triggered_df) else 0.0,
        "mean_buffer_cvar95_triggered": round(float(triggered_df["buffer_cvar95_pct"].mean()), 2) if len(triggered_df) else 0.0,
        "mean_anticipatory_cvar95_triggered": round(float(triggered_df["anticipatory_cvar95_pct"].mean()), 2) if len(triggered_df) else 0.0,
        "mean_cvar95_reduction_pp_triggered": round(float(triggered_df["cvar95_reduction_pp"].mean()), 2) if len(triggered_df) else 0.0,
        "mean_add_beneficiaries_per_10m_triggered": round(float(triggered_df["add_beneficiaries_per_10m"].mean()), 0) if len(triggered_df) else 0.0,
        "top_risk_country": str(summary_df.iloc[0]["country_name"]),
        "top_risk_reactive_cvar95": float(summary_df.iloc[0]["reactive_cvar95_pct"]),
        "top_risk_add_beneficiaries_10m": float(summary_df.iloc[0]["add_beneficiaries_per_10m"]),
    }
    (PROCESSED_DIR / "stress_test_metrics.json").write_text(json.dumps(portfolio_metrics, indent=2), encoding="utf-8")
    return summary_df, portfolio_metrics
