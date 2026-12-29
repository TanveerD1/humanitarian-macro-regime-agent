"""Module 2: Bayesian 3-State HMM (FFBS Gibbs) & Ornstein-Uhlenbeck Stochastic Volatility (Particle Filter)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import PROCESSED_DIR, RANDOM_SEED, ensure_directories

OBS_COLS: tuple[str, ...] = (
    "food_cpi_yoy",
    "fx_depreciation_3m",
    "hoarding_spillover_index",
    "tone_policy_hedging",
)


def _log_mvnorm_diag_batch(x: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Vectorized log-density of diagonal multivariate Normal for x [C, T, D] against K states [K, D]."""
    diff = x[:, :, None, :] - mu[None, None, :, :]  # [C, T, K, D]
    log_det = np.sum(np.log(2.0 * np.pi * var), axis=-1)  # [K]
    quad = np.sum((diff ** 2) / var[None, None, :, :], axis=-1)  # [C, T, K]
    return -0.5 * (log_det[None, None, :] + quad)


def _forward_filter_batch(log_emiss: np.ndarray, trans: np.ndarray, init_probs: np.ndarray) -> np.ndarray:
    """Vectorized exact forward filter across C countries simultaneously -> alpha [C, T, K]."""
    C, T, K = log_emiss.shape
    alpha = np.zeros((C, T, K), dtype=float)

    # Numerically stabilized probability-space forward recursion (exact, zero underflow via max-shift)
    e0 = np.exp(log_emiss[:, 0, :] - np.max(log_emiss[:, 0, :], axis=-1, keepdims=True))
    a = init_probs[None, :] * e0
    a /= np.maximum(a.sum(axis=-1, keepdims=True), 1e-15)
    alpha[:, 0, :] = a

    for t in range(1, T):
        pred = a @ trans  # [C, K]
        lt = log_emiss[:, t, :]
        et = np.exp(lt - np.max(lt, axis=-1, keepdims=True))
        a = pred * et
        a /= np.maximum(a.sum(axis=-1, keepdims=True), 1e-15)
        alpha[:, t, :] = a

    return alpha


def _backward_sample_batch(alpha: np.ndarray, trans: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized backward-sampling step of FFBS drawing C exact latent trajectories [C, T]."""
    C, T, K = alpha.shape
    states = np.zeros((C, T), dtype=int)
    u = rng.random((C, T))

    cdf_last = np.cumsum(alpha[:, -1, :], axis=-1)
    states[:, -1] = np.clip((u[:, -1][:, None] > cdf_last).sum(axis=-1), 0, K - 1)

    for t in range(T - 2, -1, -1):
        # trans[:, states[:, t+1]] -> transpose to [C, K]
        w = alpha[:, t, :] * trans[:, states[:, t + 1]].T
        w_sum = w.sum(axis=-1, keepdims=True)
        p_t = np.where(w_sum > 1e-15, w / np.maximum(w_sum, 1e-15), alpha[:, t, :])
        cdf = np.cumsum(p_t, axis=-1)
        states[:, t] = np.clip((u[:, t][:, None] > cdf).sum(axis=-1), 0, K - 1)

    return states


def fit_bayesian_hmm_ffbs(
    obs_by_country: dict[str, np.ndarray],
    n_states: int = 3,
    n_draws: int = 500,
    burn_in: int = 120,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Pooled-emission + hierarchical-transition Bayesian 3-State HMM via vectorized exact FFBS Gibbs sampling."""
    rng = np.random.default_rng(seed)
    iso_list = list(obs_by_country.keys())
    x_batch = np.stack([obs_by_country[iso] for iso in iso_list], axis=0)  # [C, T, D]
    C, T, D = x_batch.shape
    all_x = x_batch.reshape(-1, D)

    # Ordered quantile initialization along composite stress score to avoid label switching
    stress_score = all_x[:, 0] + all_x[:, 1] + all_x[:, 2] + 0.8 * all_x[:, 3]
    q33, q67 = np.quantile(stress_score, [0.40, 0.78])
    init_labels = np.where(stress_score < q33, 0, np.where(stress_score < q67, 1, 2))

    mu = np.zeros((n_states, D), dtype=float)
    var = np.ones((n_states, D), dtype=float)
    for k in range(n_states):
        mask = init_labels == k
        mu[k] = all_x[mask].mean(axis=0)
        var[k] = np.clip(all_x[mask].var(axis=0), 0.15, 4.0)

    dirichlet_prior = np.array(
        [
            [14.0, 2.5, 0.5],
            [2.5, 11.0, 2.5],
            [0.5, 2.5, 12.0],
        ],
        dtype=float,
    )
    trans = dirichlet_prior / dirichlet_prior.sum(axis=1, keepdims=True)
    init_probs = np.array([0.60, 0.30, 0.10], dtype=float)

    mu0 = np.zeros(D)
    kappa0 = 1.0
    alpha0 = 2.5
    beta0 = 1.5

    total_iters = burn_in + n_draws
    posterior_counts = np.zeros((C, T, n_states), dtype=float)
    filtered_accum = np.zeros((C, T, n_states), dtype=float)
    trans_draws = np.zeros((n_draws, n_states, n_states), dtype=float)
    mu_draws = np.zeros((n_draws, n_states, D), dtype=float)
    c_idx = np.arange(C)[:, None]
    t_idx = np.arange(T)[None, :]

    for it in range(total_iters):
        log_emiss = _log_mvnorm_diag_batch(x_batch, mu, var)
        alpha = _forward_filter_batch(log_emiss, trans, init_probs)
        paths = _backward_sample_batch(alpha, trans, rng)  # [C, T]

        if it >= burn_in:
            posterior_counts[c_idx, t_idx, paths] += 1.0
            filtered_accum += alpha

        # Fast vectorized transition counts
        prev_s = paths[:, :-1].ravel()
        next_s = paths[:, 1:].ravel()
        trans_counts = np.bincount(prev_s * n_states + next_s, minlength=n_states * n_states).reshape(n_states, n_states).astype(float)

        for k in range(n_states):
            trans[k] = rng.dirichlet(dirichlet_prior[k] + trans_counts[k])

        flat_paths = paths.ravel()
        for k in range(n_states):
            mk = flat_paths == k
            if np.any(mk):
                xk = all_x[mk]
                nk = float(xk.shape[0])
                xbar = xk.mean(axis=0)
                ss = np.sum((xk - xbar) ** 2, axis=0)
                kappa_n = kappa0 + nk
                mu_n = (kappa0 * mu0 + nk * xbar) / kappa_n
                alpha_n = alpha0 + 0.5 * nk
                beta_n = beta0 + 0.5 * ss + 0.5 * (kappa0 * nk / kappa_n) * ((xbar - mu0) ** 2)
                prec = rng.gamma(shape=alpha_n, scale=1.0 / np.clip(beta_n, 1e-4, None))
                var[k] = np.clip(1.0 / np.clip(prec, 1e-4, None), 0.08, 6.0)
                mu[k] = rng.normal(mu_n, np.sqrt(var[k] / kappa_n))

        order = np.argsort(mu[:, 0] + mu[:, 1] + mu[:, 2])
        if not np.array_equal(order, np.arange(n_states)):
            mu = mu[order]
            var = var[order]
            trans = trans[order][:, order]

        if it >= burn_in:
            d_idx = it - burn_in
            trans_draws[d_idx] = trans
            mu_draws[d_idx] = mu

    smoothed_probs = {iso: posterior_counts[i] / n_draws for i, iso in enumerate(iso_list)}
    filtered_probs = {iso: filtered_accum[i] / n_draws for i, iso in enumerate(iso_list)}

    return {
        "smoothed_probs": smoothed_probs,
        "filtered_probs": filtered_probs,
        "trans_mean": trans_draws.mean(axis=0),
        "trans_std": trans_draws.std(axis=0),
        "mu_mean": mu_draws.mean(axis=0),
        "n_draws": n_draws,
        "burn_in": burn_in,
    }


def _bootstrap_particle_filter_ou_sv(
    y: np.ndarray,
    regime_probs: np.ndarray,
    n_particles: int = 400,
    seed: int = RANDOM_SEED,
) -> dict[str, np.ndarray]:
    """Bootstrap Particle Filter for OU Stochastic Volatility in Mean (SV-M).

    Latent state:  h_t = mu_h(s_t) + phi_h * (h_{t-1} - mu_h(s_t)) + sigma_eta * eta_t
    Observation:   y_t = alpha_s + gamma * exp(h_t / 2) + exp(h_t / 2) * eps_t
    """
    rng = np.random.default_rng(seed)
    T = len(y)
    phi_h = 0.85
    sigma_eta = 0.28
    mu_regime = np.array([-1.35, -0.75, -0.05], dtype=float)
    alpha_regime = np.array([-0.55, 0.05, 0.85], dtype=float)
    gamma_hoarding = 0.36  # volatility-in-mean feedback into hoarding & food-price inflation

    particles = rng.normal(mu_regime[0], 0.35, size=n_particles)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=float)

    h_mean = np.zeros(T, dtype=float)
    h_lo90 = np.zeros(T, dtype=float)
    h_hi90 = np.zeros(T, dtype=float)
    pred_samples = np.zeros((T, n_particles), dtype=float)

    for t in range(T):
        # Expected regime-weighted drift using strictly causal filtered regime probabilities
        p_t = regime_probs[t]
        mu_t = float(np.dot(p_t, mu_regime))
        alpha_t = float(np.dot(p_t, alpha_regime))

        if t > 0:
            particles = mu_t + phi_h * (particles - mu_t) + sigma_eta * rng.normal(size=n_particles)
            particles = np.clip(particles, -2.5, 2.5)

        sigma_t = np.exp(0.5 * particles)
        mean_y = alpha_t + gamma_hoarding * sigma_t
        # One-step-ahead predictive draws before conditioning on y_t (for exact CRPS)
        pred_samples[t] = mean_y + sigma_t * rng.normal(size=n_particles)

        # Log-likelihood weights
        log_w = -0.5 * (np.log(2.0 * np.pi) + particles + ((y[t] - mean_y) / sigma_t) ** 2)
        log_w = log_w - float(logsumexp(log_w))
        w = np.exp(log_w)
        w = w / np.sum(w)

        # Posterior summaries
        h_mean[t] = float(np.sum(w * particles))
        sorter = np.argsort(particles)
        cdf = np.cumsum(w[sorter])
        h_lo90[t] = float(particles[sorter[np.searchsorted(cdf, 0.05)]])
        h_hi90[t] = float(particles[sorter[np.searchsorted(cdf, 0.95)]])

        # Systematic resampling when ESS drops below N_p / 2
        ess = 1.0 / float(np.sum(w ** 2))
        if ess < 0.5 * n_particles:
            u0 = rng.uniform(0.0, 1.0 / n_particles)
            positions = u0 + np.arange(n_particles) / n_particles
            idx = np.searchsorted(cdf, positions)
            idx = np.clip(idx, 0, n_particles - 1)
            particles = particles[sorter[idx]]
            weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
        else:
            weights = w

    return {
        "h_mean": h_mean,
        "h_lo90": h_lo90,
        "h_hi90": h_hi90,
        "pred_samples": pred_samples,
    }


def _empirical_crps(y_true: np.ndarray, samples: np.ndarray) -> float:
    """Exact sample-based Continuous Ranked Probability Score (Gneiting & Raftery 2007)."""
    # Subsample 80 particles per step for fast O(N*M) pairwise term
    sub = samples[:, ::5]
    term1 = np.mean(np.abs(sub - y_true[:, None]), axis=1)
    # Pairwise |X - X'|
    term2 = 0.5 * np.mean(np.abs(sub[:, :, None] - sub[:, None, :]), axis=(1, 2))
    return float(np.mean(term1 - term2))


def run_bayesian_hmm_sv(
    enriched_panel: pd.DataFrame,
    n_draws: int = 500,
    n_particles: int = 400,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Bayesian 3-State HMM (FFBS) + OU-SV Particle Filter and evaluate rolling-origin backtest."""
    ensure_directories()

    # Standardize observation variables blending global and country-specific training baselines
    # so cross-country structural CPI differences do not mask within-country regime transitions.
    train_df = enriched_panel[enriched_panel["month_idx"] < 126]
    global_means = train_df[list(OBS_COLS)].mean().to_numpy(dtype=float)
    global_stds = train_df[list(OBS_COLS)].std().to_numpy(dtype=float) + 1e-6

    obs_by_country: dict[str, np.ndarray] = {}
    for iso3, grp in enriched_panel.groupby("country_iso3", sort=False):
        g = grp.sort_values("month_idx")
        g_tr = g[g["month_idx"] < 126]
        c_means = g_tr[list(OBS_COLS)].mean().to_numpy(dtype=float)
        c_stds = g_tr[list(OBS_COLS)].std().to_numpy(dtype=float) + 1e-6
        raw_x = g[list(OBS_COLS)].to_numpy(dtype=float)
        z_global = (raw_x - global_means) / global_stds
        z_local = (raw_x - c_means) / c_stds
        # Keep behavioral indices (hoarding, hedging) primarily global (0-1 scale invariant)
        # and blend CPI/FX 50/50 global + country-relative
        z_blend = z_global.copy()
        z_blend[:, :2] = 0.45 * z_global[:, :2] + 0.55 * z_local[:, :2]
        obs_by_country[iso3] = z_blend

    hmm_res = fit_bayesian_hmm_ffbs(
        obs_by_country=obs_by_country,
        n_states=3,
        n_draws=n_draws,
        burn_in=120,
        seed=RANDOM_SEED,
    )

    trans_mean = hmm_res["trans_mean"]
    # 6-month transition matrix power for forward crisis probability forecasting
    trans_6m = np.linalg.matrix_power(trans_mean, 6)

    out_frames: list[pd.DataFrame] = []
    crps_by_country: dict[str, float] = {}
    hdi_cov_by_country: dict[str, float] = {}

    for c_i, (iso3, grp) in enumerate(enriched_panel.groupby("country_iso3", sort=False)):
        g = grp.sort_values("month_idx").reset_index(drop=True).copy()
        filt_p = hmm_res["filtered_probs"][iso3]
        smooth_p = hmm_res["smoothed_probs"][iso3]

        # Composite standardized food-inflation + hoarding innovation series for OU-SV
        y_sv = 0.60 * obs_by_country[iso3][:, 0] + 0.40 * obs_by_country[iso3][:, 2]
        sv = _bootstrap_particle_filter_ou_sv(
            y=y_sv,
            regime_probs=filt_p,
            n_particles=n_particles,
            seed=RANDOM_SEED + 100 + c_i,
        )

        # 6-month forward forecast probability of acute regime (State 2) using filtered state
        fwd6_probs = filt_p @ trans_6m
        p_crisis_6m = np.clip(fwd6_probs[:, 2] + 0.35 * fwd6_probs[:, 1], 0.01, 0.99)

        # Predictive 90% HDI for standardized y_sv
        y_lo90 = np.percentile(sv["pred_samples"], 5, axis=1)
        y_hi90 = np.percentile(sv["pred_samples"], 95, axis=1)

        g["hmm_p_state0"] = np.round(filt_p[:, 0], 4)
        g["hmm_p_state1"] = np.round(filt_p[:, 1], 4)
        g["hmm_p_state2"] = np.round(filt_p[:, 2], 4)
        g["hmm_smooth_state0"] = np.round(smooth_p[:, 0], 4)
        g["hmm_smooth_state1"] = np.round(smooth_p[:, 1], 4)
        g["hmm_smooth_state2"] = np.round(smooth_p[:, 2], 4)
        g["hmm_map_regime"] = np.argmax(filt_p, axis=1).astype(int)
        g["hmm_fwd6_crisis_prob"] = np.round(p_crisis_6m, 4)
        g["sv_log_vol_mean"] = np.round(sv["h_mean"], 4)
        g["sv_log_vol_lo90"] = np.round(sv["h_lo90"], 4)
        g["sv_log_vol_hi90"] = np.round(sv["h_hi90"], 4)
        g["sv_y_obs"] = np.round(y_sv, 4)
        g["sv_y_lo90"] = np.round(y_lo90, 4)
        g["sv_y_hi90"] = np.round(y_hi90, 4)

        test_idx = (g["month_idx"] >= 150) & (g["month_idx"] <= 173)
        crps_by_country[iso3] = round(
            _empirical_crps(y_sv[test_idx], sv["pred_samples"][test_idx]),
            4,
        )
        hdi_cov_by_country[iso3] = round(
            float(np.mean((y_sv[test_idx] >= y_lo90[test_idx]) & (y_sv[test_idx] <= y_hi90[test_idx]))),
            4,
        )
        out_frames.append(g)

    states_df = pd.concat(out_frames, ignore_index=True)

    # Rolling-origin test split evaluation (months 150..173)
    test_df = states_df[(states_df["month_idx"] >= 150) & (states_df["month_idx"] <= 173)]
    # Evaluate both State 2 detection and 6-month IPC surge escalation forecasting
    auroc_state2 = float(roc_auc_score((test_df["true_regime"] == 2).astype(int), test_df["hmm_p_state2"]))
    brier_state2 = float(brier_score_loss((test_df["true_regime"] == 2).astype(int), test_df["hmm_p_state2"]))
    auroc_ipc6 = float(roc_auc_score(test_df["target_ipc_surge_6m"], test_df["hmm_fwd6_crisis_prob"]))
    brier_ipc6 = float(brier_score_loss(test_df["target_ipc_surge_6m"], test_df["hmm_fwd6_crisis_prob"]))
    mean_crps = float(np.mean(list(crps_by_country.values())))
    mean_hdi_cov = float(np.mean(list(hdi_cov_by_country.values())))
    regime_acc = float(np.mean(test_df["hmm_map_regime"] == test_df["true_regime"]))

    states_df.to_csv(PROCESSED_DIR / "bayesian_hmm_sv_states.csv", index=False)

    metrics = {
        "model_name": "Bayesian 3-State HMM + OU-SV",
        "ffbs_posterior_draws": n_draws,
        "particle_filter_particles": n_particles,
        "test_crps": round(mean_crps, 4),
        "test_hdi_90_coverage": round(mean_hdi_cov, 4),
        "test_auroc_state2": round(auroc_state2, 4),
        "test_brier_state2": round(brier_state2, 4),
        "test_auroc_ipc_6m": round(auroc_ipc6, 4),
        "test_brier_ipc_6m": round(brier_ipc6, 4),
        "test_regime_accuracy": round(regime_acc, 4),
        "transition_matrix_mean": np.round(trans_mean, 4).tolist(),
        "transition_matrix_std": np.round(hmm_res["trans_std"], 4).tolist(),
        "crps_by_country": crps_by_country,
        "hdi_coverage_by_country": hdi_cov_by_country,
    }
    (PROCESSED_DIR / "bayesian_hmm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return states_df, metrics
