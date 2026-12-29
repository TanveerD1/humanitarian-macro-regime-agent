"""Publication-grade 300-DPI visualizations for README, Notebook, and Research Briefs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import ASSETS_DIR, PALETTE, ensure_directories


def _apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["canvas"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["ink"],
            "grid.color": "#E8E3D8",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_deep_macro_attention_tone(
    states_df: pd.DataFrame,
    dl_metrics: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    """Export assets/deep_macro_attention_tone.png (Attention lags + Neural Tone Drift)."""
    ensure_directories()
    _apply_editorial_style()
    out = output_path or (ASSETS_DIR / "deep_macro_attention_tone.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    fig.patch.set_facecolor(PALETTE["canvas"])

    # Left panel: Temporal Attention Weights across 12-month macro lags (Spiral vs Benign)
    attn = dl_metrics["attention_profile"]
    lags = attn["lags"]
    w_spiral = np.array(attn["mean_attention_spiral"]) * 100.0
    w_benign = np.array(attn["mean_attention_benign"]) * 100.0
    x = np.arange(len(lags))
    width = 0.38

    ax1.bar(x - width / 2, w_spiral, width, color=PALETTE["terracotta"], label="Acute Spiral Regime (State 2)", zorder=3)
    ax1.bar(x + width / 2, w_benign, width, color=PALETTE["teal"], alpha=0.82, label="Benign Regime (State 0)", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lags, rotation=38, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean Attention Weight (%)", fontsize=10, fontweight="bold")
    ax1.set_title("MacroCrisisTFTNet Temporal Attention Across 12-Month Lags", fontsize=11.5, fontweight="bold", pad=12)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.8, loc="upper left")

    # Right panel: Ethiopia neural communiqué hedging & liquidity tone drift with MC Dropout band
    eth = states_df[states_df["country_iso3"] == "ETH"].sort_values("month_idx").tail(60).copy()
    dates = pd.to_datetime(eth["date"])
    hedge = eth["tone_policy_hedging"].to_numpy()
    hedge_std = eth["tone_policy_hedging_std"].to_numpy()
    liq = eth["tone_liquidity_stress"].to_numpy()
    p_s2 = eth["hmm_p_state2"].to_numpy()

    # Shade true/inferred acute spiral months
    in_s2 = p_s2 > 0.50
    ax2.fill_between(dates, 0, 1.02, where=in_s2, color=PALETTE["terracotta"], alpha=0.11, label="Inferred Acute Spiral (P(S2) > 0.50)")
    ax2.fill_between(
        dates,
        np.clip(hedge - 1.645 * hedge_std, 0, 1),
        np.clip(hedge + 1.645 * hedge_std, 0, 1),
        color=PALETTE["ochre"],
        alpha=0.22,
        label="Policy Hedging 90% MC Dropout Band",
    )
    ax2.plot(dates, hedge, color=PALETTE["ochre"], linewidth=2.2, label="Policy Hedging / Evasiveness Tone")
    ax2.plot(dates, liq, color=PALETTE["slate"], linewidth=1.9, linestyle="--", label="Acute Liquidity Stress Tone")

    ax2.set_ylim(0.0, 1.04)
    ax2.set_ylabel("Neural Behavioral Tone Score (0-1)", fontsize=10, fontweight="bold")
    ax2.set_title("Ethiopia (2021-2025): Neural Hedging Leads Spiral Regimes", fontsize=10.8, fontweight="bold", pad=12)
    ax2.grid(axis="y", zorder=0)
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.0, loc="lower right")

    fig.suptitle(
        f"PyTorch Psycholinguistic & Multimodal Sequence Forecasting  |  6m AUROC = {dl_metrics['test_auroc_6m']:.3f}  |  90% MC Dropout Coverage = {dl_metrics['mc_dropout_90_coverage']*100:.1f}%",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
        color=PALETTE["ink"],
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(out, dpi=300, facecolor=PALETTE["canvas"])
    plt.close(fig)
    return out


def plot_bayesian_hmm_sv_regimes(
    states_df: pd.DataFrame,
    hmm_metrics: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    """Export assets/bayesian_hmm_sv_regimes.png (15-year posterior regimes + OU-SV volatility + CRPS)."""
    ensure_directories()
    _apply_editorial_style()
    out = output_path or (ASSETS_DIR / "bayesian_hmm_sv_regimes.png")

    eth = states_df[states_df["country_iso3"] == "ETH"].sort_values("month_idx")
    dates = pd.to_datetime(eth["date"])

    fig = plt.figure(figsize=(13.5, 8.4), dpi=300)
    fig.patch.set_facecolor(PALETTE["canvas"])
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.2, 0.95], hspace=0.45)

    # Panel 1: Stacked posterior regime probabilities
    ax1 = fig.add_subplot(gs[0])
    ax1.stackplot(
        dates,
        eth["hmm_smooth_state0"],
        eth["hmm_smooth_state1"],
        eth["hmm_smooth_state2"],
        labels=["State 0: Benign", "State 1: Stagflationary Strain", "State 2: Acute Liquidity & Food Spiral"],
        colors=[PALETTE["teal"], PALETTE["ochre"], PALETTE["terracotta"]],
        alpha=0.86,
    )
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Posterior Prob.", fontsize=9.5, fontweight="bold")
    ax1.set_title("Ethiopia (2011-2025): Bayesian 3-State HMM Smoothed Regime Probabilities (FFBS, S = 500)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", ncol=3, frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.4)

    # Panel 2: OU-SV log volatility with 90% HDI + Food CPI overlay
    ax2 = fig.add_subplot(gs[1])
    ax2.fill_between(
        dates,
        eth["sv_log_vol_lo90"],
        eth["sv_log_vol_hi90"],
        color=PALETTE["terracotta"],
        alpha=0.22,
        label="OU-SV Log-Volatility 90% HDI",
    )
    ax2.plot(dates, eth["sv_log_vol_mean"], color=PALETTE["terracotta"], linewidth=2.0, label="Filtered Log-Volatility h_t (N_p = 400)")
    ax2.axhline(0.0, color=PALETTE["muted"], linestyle=":", linewidth=0.9)
    ax2.set_ylabel("Log-Volatility (h_t)", fontsize=9.5, fontweight="bold", color=PALETTE["terracotta"])
    ax2.set_title("Ornstein-Uhlenbeck Stochastic Volatility-in-Mean & Food CPI Co-Movement", fontsize=10.8, fontweight="bold", pad=22)
    ax2.grid(axis="y")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color(PALETTE["border"])
    ax2b.plot(dates, eth["food_cpi_yoy"], color=PALETTE["slate"], linewidth=1.45, alpha=0.85, label="Food CPI YoY (%)")
    ax2b.set_ylabel("Food CPI YoY (%)", fontsize=9.5, fontweight="bold", color=PALETTE["slate"])

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(
        lines1 + lines2, labels1 + labels2,
        loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3,
        frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.3,
    )

    # Panel 3: Cross-country CRPS & 90% HDI coverage summary
    ax3 = fig.add_subplot(gs[2])
    crps_items = sorted(hmm_metrics["crps_by_country"].items(), key=lambda kv: kv[1], reverse=True)
    isos = [k for k, _ in crps_items]
    vals = [v for _, v in crps_items]
    colors = [PALETTE["terracotta"] if v > hmm_metrics["test_crps"] else PALETTE["teal"] for v in vals]
    ax3.bar(isos, vals, color=colors, width=0.66, zorder=3)
    ax3.axhline(hmm_metrics["test_crps"], color=PALETTE["ink"], linestyle="--", linewidth=1.2, label=f"24-Country Mean CRPS = {hmm_metrics['test_crps']:.3f}")
    ax3.set_ylabel("Rolling-Origin CRPS", fontsize=9.5, fontweight="bold")
    ax3.set_title("Rolling-Origin Out-of-Sample CRPS Across All 24 Monitored Countries (Lower is Better)", fontsize=11, fontweight="bold", pad=8)
    ax3.tick_params(axis="x", labelsize=8.2)
    ax3.grid(axis="y", zorder=0)
    ax3.legend(loc="upper right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.5)

    fig.suptitle(
        f"Bayesian State-Space Inference  |  State-2 AUROC = {hmm_metrics['test_auroc_state2']:.3f}  |  Brier = {hmm_metrics['test_brier_state2']:.3f}  |  90% HDI Coverage = {hmm_metrics['test_hdi_90_coverage']*100:.1f}%",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
        color=PALETTE["ink"],
    )
    fig.subplots_adjust(top=0.92, bottom=0.06, left=0.07, right=0.93)
    fig.savefig(out, dpi=300, facecolor=PALETTE["canvas"])
    plt.close(fig)
    return out


def plot_stochastic_stress_cvar_fan(
    stress_summary_df: pd.DataFrame,
    sample_paths: dict[str, Any],
    stress_metrics: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    """Export assets/stochastic_stress_cvar_fan.png (6m Jump-Diffusion Fan + Beneficiaries Protected)."""
    ensure_directories()
    _apply_editorial_style()
    out = output_path or (ASSETS_DIR / "stochastic_stress_cvar_fan.png")

    focus_iso = "ETH" if "ETH" in sample_paths else next(iter(sample_paths.keys()))
    sim = sample_paths[focus_iso]
    weeks = np.array(sim["weeks"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)
    fig.patch.set_facecolor(PALETTE["canvas"])

    # Left: 1,000-path purchasing power fan chart (Reactive vs Anticipatory)
    fr = sim["fan_reactive"]
    fa = sim["fan_anticipatory"]

    ax1.fill_between(weeks, fr["p5"], fr["p95"], color=PALETTE["terracotta"], alpha=0.14, label="Reactive 5th-95th Percentile")
    ax1.fill_between(weeks, fr["p25"], fr["p75"], color=PALETTE["terracotta"], alpha=0.28)
    ax1.plot(weeks, fr["p50"], color=PALETTE["terracotta"], linewidth=2.3, label=f"Reactive Median (CVaR_95 erosion = {sim['reactive']['cvar95_erosion_pct']:.1f}%)")

    ax1.fill_between(weeks, fa["p5"], fa["p95"], color=PALETTE["teal"], alpha=0.14, label="Anticipatory 5th-95th Percentile")
    ax1.fill_between(weeks, fa["p25"], fa["p75"], color=PALETTE["teal"], alpha=0.28)
    ax1.plot(weeks, fa["p50"], color=PALETTE["teal"], linewidth=2.3, label=f"Anticipatory Median (CVaR_95 erosion = {sim['anticipatory']['cvar95_erosion_pct']:.1f}%)")

    ax1.axhline(75.0, color=PALETTE["ochre"], linestyle="--", linewidth=1.2, label="25% Erosion Warning Floor (75% Basket)")
    ax1.set_xlim(0, 26)
    ax1.set_ylim(42, 104)
    ax1.set_xlabel("Horizon (Weeks from Donor Commitment)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Real Local Food Basket Purchasing Power (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title(f"{sim['country_name']}: 1,000-Path Merton Jump-Diffusion Purchasing Power", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="y")
    ax1.legend(loc="lower left", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.2)

    # Right: Top 10 high-risk countries — Additional Beneficiaries Reached per $10M Committed (with 95% CI)
    top10 = stress_summary_df.sort_values("add_beneficiaries_per_10m", ascending=False).head(10).iloc[::-1]
    y_pos = np.arange(len(top10))
    vals = top10["add_beneficiaries_per_10m"].to_numpy()
    err_lo = np.maximum(0.0, vals - top10["add_beneficiaries_ci95_lo"].to_numpy())
    err_hi = np.maximum(0.0, top10["add_beneficiaries_ci95_hi"].to_numpy() - vals)

    ax2.barh(y_pos, vals, color=PALETTE["teal"], alpha=0.88, height=0.62, zorder=3)
    ax2.errorbar(
        vals, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor=PALETTE["ink"], elinewidth=1.2, capsize=3, zorder=4
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top10["country_name"], fontsize=9.2)
    ax2.set_xlabel("Additional Beneficiaries Protected per $10M Committed (95% CI)", fontsize=9.6, fontweight="bold")
    ax2.set_title("Anticipatory Gain vs. Reactive Aid (Top 10 Fragile States)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", zorder=0)

    for i, v in enumerate(vals):
        ax2.text(v + max(err_hi[i], 300) + 250, i, f"+{int(v):,}", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlim(0, float(np.max(vals + err_hi)) * 1.22)

    fig.suptitle(
        f"Stochastic Crisis-Finance Stress Engine  |  Triggered States: {stress_metrics['countries_triggered']}/24  |  Mean CVaR_95 Reduction: -{stress_metrics['mean_cvar95_reduction_pp_triggered']:.1f} pp",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
        color=PALETTE["ink"],
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(out, dpi=300, facecolor=PALETTE["canvas"])
    plt.close(fig)
    return out


def plot_multi_agent_rag_workflow(
    rag_metrics: dict[str, Any],
    agent_summary: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    """Export assets/multi_agent_rag_workflow.png (5-Node Auditable Graph + Empirical Verification)."""
    ensure_directories()
    _apply_editorial_style()
    out = output_path or (ASSETS_DIR / "multi_agent_rag_workflow.png")

    fig = plt.figure(figsize=(13.6, 6.4), dpi=300)
    fig.patch.set_facecolor(PALETTE["canvas"])
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.32)

    # Top panel: Clean 5-Node Stateful Multi-Agent Graph Diagram
    ax_diag = fig.add_subplot(gs[0])
    ax_diag.set_facecolor(PALETTE["canvas"])
    ax_diag.set_xlim(0, 100)
    ax_diag.set_ylim(0, 32)
    ax_diag.axis("off")

    nodes = [
        (3, 9, 16, 15, "1. Query Planner", "Extracts target states,\nhorizon, $ commitment\n& trigger threshold", PALETTE["slate"]),
        (22.5, 9, 16.5, 15, "2. Regime & DL Tool", "Bayesian HMM + OU-SV\n& MacroCrisisTFTNet\nwith 90% intervals", PALETTE["ochre"]),
        (42.5, 9, 16.5, 15, "3. Stress-Test Tool", "1,000-path Merton\nJump-Diffusion CVaR_95\n& anticipatory ROI", PALETTE["terracotta"]),
        (62.5, 9, 16.5, 15, "4. Conformal RAG", "BM25 + SVD + RRF +\nNeural Rerank + Split\nConformal Abstain", PALETTE["teal"]),
        (82.5, 9, 15.5, 15, "5. Audit Verifier", "Checks 100% numeric\nclaims & [DOC-IDs]\n(0 unverified)", PALETTE["ink"]),
    ]

    for x, y, w, h, title, desc, color in nodes:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=PALETTE["surface"],
            edgecolor=color,
            linewidth=1.8,
        )
        ax_diag.add_patch(box)
        # Subtle top header band inside node
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - 4.3), w, 4.3,
            boxstyle="round,pad=0.3,rounding_size=0.9",
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
        )
        ax_diag.add_patch(hdr)
        ax_diag.text(x + w / 2, y + h - 2.15, title, ha="center", va="center", color="#FFFFFF", fontsize=9.1, fontweight="bold")
        ax_diag.text(x + w / 2, y + (h - 4.3) / 2, desc, ha="center", va="center", color=PALETTE["ink"], fontsize=8.0, linespacing=1.35)

    for x_start, x_end in ((19.6, 21.9), (39.6, 41.9), (59.6, 61.9), (79.6, 81.9)):
        ax_diag.annotate(
            "",
            xy=(x_end, 16.5),
            xytext=(x_start, 16.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["muted"], lw=1.7, mutation_scale=13),
        )

    ax_diag.text(
        50, 29.0,
        "Auditable 5-Node Multi-Agent Research Architecture (Deterministic Tool Ledger + Conformal Abstention)",
        ha="center", va="center", fontsize=11.6, fontweight="bold", color=PALETTE["ink"],
    )
    ax_diag.text(
        50, 3.2,
        "Zero-Hallucination Invariant: Every number in the emitted Research Dossier is checked against Tool Nodes 2-4 before release.",
        ha="center", va="center", fontsize=9.0, style="italic", color=PALETTE["muted"],
    )

    # Bottom panel: Empirical RAG & Multi-Agent Audit Benchmarks
    ax_bar = fig.add_subplot(gs[1])
    metric_labels = [
        "Hybrid RAG\nRecall@5",
        "Hybrid RAG\nMRR@5",
        "Hybrid RAG\nnDCG@5",
        "Conformal\nCoverage (90%)",
        "OOD Query\nAbstention",
        "Agent Audit\nPass Rate",
        "Numeric Claim\nGrounding",
    ]
    total_claims = max(1, agent_summary["total_numeric_claims_verified"] + agent_summary["total_unverified_numeric_claims"])
    grounding_rate = agent_summary["total_numeric_claims_verified"] / total_claims

    metric_vals = [
        rag_metrics["recall_at_5"] * 100.0,
        rag_metrics["mrr_at_5"] * 100.0,
        rag_metrics["ndcg_at_5"] * 100.0,
        rag_metrics["conformal_coverage_at_90"] * 100.0,
        rag_metrics["ood_abstention_rate"] * 100.0,
        agent_summary["in_domain_pass_rate"] * 100.0,
        grounding_rate * 100.0,
    ]
    bar_colors = [
        PALETTE["slate"], PALETTE["slate"], PALETTE["slate"],
        PALETTE["ochre"], PALETTE["terracotta"], PALETTE["teal"], PALETTE["teal"],
    ]

    x_m = np.arange(len(metric_labels))
    bars = ax_bar.bar(x_m, metric_vals, color=bar_colors, width=0.56, zorder=3)
    ax_bar.axhline(90.0, color=PALETTE["muted"], linestyle="--", linewidth=1.0, label="90% Target Nominal Floor")
    ax_bar.set_ylim(0, 114)
    ax_bar.set_xticks(x_m)
    ax_bar.set_xticklabels(metric_labels, fontsize=8.8)
    ax_bar.set_ylabel("Score (%)", fontsize=9.8, fontweight="bold")
    ax_bar.set_title(
        f"Verified Conformal Retrieval & Grounding Benchmarks ({agent_summary['total_numeric_claims_verified']} Verified Numeric Claims, {agent_summary['total_unverified_numeric_claims']} Unverified)",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax_bar.grid(axis="y", zorder=0)
    ax_bar.legend(loc="lower right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.4)

    for b, val in zip(bars, metric_vals):
        ax_bar.text(b.get_x() + b.get_width() / 2, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["ink"])

    fig.subplots_adjust(top=0.95, bottom=0.10, left=0.07, right=0.96)
    fig.savefig(out, dpi=300, facecolor=PALETTE["canvas"])
    plt.close(fig)
    return out


def generate_all_figures(
    states_df: pd.DataFrame,
    dl_metrics: dict[str, Any],
    hmm_metrics: dict[str, Any],
    stress_summary_df: pd.DataFrame,
    sample_paths: dict[str, Any],
    stress_metrics: dict[str, Any],
    rag_metrics: dict[str, Any],
    agent_summary: dict[str, Any],
) -> dict[str, str]:
    """Generate all 4 publication-grade 300-DPI charts in assets/."""
    p1 = plot_deep_macro_attention_tone(states_df, dl_metrics)
    p2 = plot_bayesian_hmm_sv_regimes(states_df, hmm_metrics)
    p3 = plot_stochastic_stress_cvar_fan(stress_summary_df, sample_paths, stress_metrics)
    p4 = plot_multi_agent_rag_workflow(rag_metrics, agent_summary)
    return {
        "deep_macro_attention_tone": str(p1.name),
        "bayesian_hmm_sv_regimes": str(p2.name),
        "stochastic_stress_cvar_fan": str(p3.name),
        "multi_agent_rag_workflow": str(p4.name),
    }
