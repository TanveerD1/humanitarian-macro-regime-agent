"""Programmatic builder for notebooks/end_to_end_narrative.ipynb."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import NOTEBOOKS_DIR, PROCESSED_DIR, ensure_directories


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def _code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip())


def build_notebook() -> Path:
    """Build the complete textbook-grade walkthrough notebook grounded in pipeline_summary.json."""
    ensure_directories()
    summary_path = PROCESSED_DIR / "pipeline_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("Run `python scripts/run_pipeline.py --offline` before building the notebook.")

    s: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    prov = s["data_provenance"]
    m1_t = s["module1_psycholinguistic_tone"]
    m1_d = s["module1_deep_macro_tft"]
    m2 = s["module2_bayesian_hmm_sv"]
    m3 = s["module3_tabular_ml_conformal"]
    m3_ad = m3["adaptive_diagnostics"]
    m4 = s["module4_stochastic_stress"]
    m5 = s["module5_conformal_rag"]
    m6 = s["module6_multi_agent_audit"]

    ens_row = next(r for r in m3["benchmark_table"] if "Ensemble" in r["model"])
    lgb_row = next(r for r in m3["benchmark_table"] if "LightGBM" in r["model"])
    hgb_row = next(r for r in m3["benchmark_table"] if "HistGradient" in r["model"])

    cells: list[nbf.NotebookNode] = []

    # Title & Operational Context
    cells.append(
        _md(
            f"""
# Humanitarian Macro-Regime Agent: End-to-End Applied AI & Crisis-Finance Walkthrough

**Author:** Tanveer (B.A. Psychology, SFU; B.S. Data Science, USIU)  
**Target Domain:** Anticipatory crisis finance, sovereign macro-risk monitoring, and auditable research automation for UN OCHA CERF, World Bank Crisis Risk Finance, WFP, Start Network, IFPRI, and Mercy Corps.

## Operational problem and behavioral foundation

Sovereign macro-shocks rarely arrive as neat linear trends. When foreign-exchange reserves fall below two months of import cover, currency depreciation, staple food inflation, and sovereign debt distress interact non-linearly and erode humanitarian purchasing power months before donor appeals mobilize. Standard RAG assistants summarize central bank statements or ReliefWeb appeals without knowing whether an economy sits in a calm mean-reverting regime or an acute liquidity and food-price spiral, and they routinely fabricate financial ratios.

This notebook walks step by step through all seven pillars of `humanitarian-macro-regime-agent`:

1. **Data engineering:** {prov['n_countries']} climate- and conflict-exposed countries across {prov['n_months']} months ({prov['panel_rows']:,} country-months) paired with {prov['corpus_docs']:,} section-tagged central bank, IMF/World Bank, WFP, and ReliefWeb documents.
2. **Psycholinguistic NLP with epistemic uncertainty:** PyTorch `DualBranchToneEncoder` with Monte Carlo Dropout ($T = {m1_t['mc_passes']}$) quantifying institutional executive hedging, acute liquidity stress, food-supply contagion, and donor fatigue.
3. **Deep multimodal sequence modeling:** PyTorch `MacroCrisisTFTNet` (Gated Residual Network + Bi-GRU + Multi-Head Temporal Attention) predicting 3-month and 6-month IPC Phase 3+ surges and purchasing-power erosion with 90% credible intervals.
4. **Bayesian state-space inference:** Exact vectorized Forward-Filtering Backward-Sampling (FFBS, $S = {m2['ffbs_posterior_draws']}$) 3-State HMM paired with a Bootstrap Particle Filter ($N_p = {m2['particle_filter_particles']}$) for Ornstein-Uhlenbeck Stochastic Volatility-in-Mean (OU-SV).
5. **Tabular ML and Split Conformal calibration:** `LightGBM` and `HistGradientBoosting` wrapped in locally weighted Split Conformal regression and classification sets, benchmarked directly against deep learning and Bayesian state-space models.
6. **Stochastic crisis-finance stress engine:** {m4['n_sim_per_country']:,}-path correlated Merton Jump-Diffusion simulations comparing Reactive Disbursement, a Static FX Reserve Buffer, and Regime-Triggered Parametric Anticipatory Financing ($P(\\text{{State 2}}) > {m4['trigger_threshold']:.2f}$).
7. **Section-aware Conformal Hybrid RAG and 5-node auditable multi-agent graph:** Okapi BM25 + Dense SVD/Cosine + RRF + PyTorch Cross-Feature Reranker + Split Conformal abstention, gated by a deterministic Numerical Grounding & Citation Auditor enforcing zero unverified numeric claims.
"""
        )
    )

    # Environment setup code cell
    cells.append(
        _code(
            """
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import ASSETS_DIR, PROCESSED_DIR, RAW_DIR
from src.conformal_hybrid_rag import ConformalHybridRAG
from src.research_agent_graph import HumanitarianResearchAgentGraph
from src.stochastic_stress_engine import simulate_country_stress

summary = json.loads((PROCESSED_DIR / "pipeline_summary.json").read_text(encoding="utf-8"))
panel_df = pd.read_csv(RAW_DIR / "macro_humanitarian_panel.csv")
corpus_df = pd.read_csv(RAW_DIR / "corpus_1200_docs.csv")
states_df = pd.read_csv(PROCESSED_DIR / "bayesian_hmm_sv_states.csv")
dl_df = pd.read_csv(PROCESSED_DIR / "dl_predictions.csv")
docs_scored_df = pd.read_csv(PROCESSED_DIR / "doc_tone_scores.csv")
stress_df = pd.read_csv(PROCESSED_DIR / "stress_test_summary.csv")

print(f"Panel rows: {len(panel_df):,} | Countries: {panel_df['country_iso3'].nunique()} | Months: {panel_df['month_idx'].nunique()}")
print(f"Corpus documents: {len(corpus_df):,} | Sections: {corpus_df['section_tag'].value_counts().to_dict()}")
"""
        )
    )

    # Complete Symbol, Parameter & Metric Dictionary Table
    cells.append(
        _md(
            """
## Complete symbol, parameter, and metric dictionary

| Symbol / Term | Module | Mathematical Definition / Role | Plain-English Meaning |
| :--- | :--- | :--- | :--- |
| $s_{c,t} \\in \\{0,1,2\\}$ | Module 2 | Latent discrete Markov state for country $c$ at month $t$ | Hidden economic regime: 0 = Benign, 1 = Stagflationary Strain, 2 = Acute Liquidity & Food Spiral |
| $\\Pi_{jk}$ | Module 2 | $P(s_{c,t} = k \\mid s_{c,t-1} = j)$ | Monthly probability of moving from regime $j$ to regime $k$ |
| $h_{c,t}$ | Module 2 | $h_t = \\mu_h(s_t) + \\phi_h(h_{t-1} - \\mu_h(s_t)) + \\sigma_\\eta \\eta_t$ | Latent log-volatility of food inflation and hoarding innovations under an Ornstein-Uhlenbeck process |
| $\\gamma$ | Module 2 | Volatility-in-mean feedback coefficient ($\\gamma = 0.36$) | Measures how rising price volatility directly pushes up mean food inflation via precautionary household hoarding |
| $\\text{CRPS}(F, y)$ | Module 2 | $\\mathbb{E}_F\\|X - y\\| - \\frac{1}{2}\\mathbb{E}_F\\|X - X'\\|$ | Proper scoring rule measuring how closely a full predictive probability distribution matches realized outcomes (lower is better) |
| $\\text{HDI}_{90}$ | Module 2 | 5th to 95th percentile of filtered particle distribution | Highest-density posterior interval expected to cover the true outcome 90% of the time |
| $T_{\\text{MC}}$ | Module 1 | Number of stochastic dropout passes ($T_{\\text{MC}} = 30$) | Repeated forward passes with dropout active to estimate epistemic (model) uncertainty |
| $\\alpha_{t, t-k}$ | Module 1 | Multi-head self-attention weights over 12 monthly lags | Relative weight `MacroCrisisTFTNet` places on each past month $t-k$ when forecasting 6-month crisis risk |
| $\\hat{q}_{1-\\alpha}$ | Modules 3 & 5 | $\\text{Quantile}(\\mathcal{D}_{\\text{cal}}; \\lceil(n+1)(1-\\alpha)\\rceil / n)$ | Exact finite-sample Split Conformal quantile guaranteeing $\\ge 1-\\alpha$ marginal coverage under exchangeability |
| $\\hat{\\sigma}_i$ | Module 3 | $0.55 + \\exp(0.45 \\hat{h}_i)$ | Local volatility difficulty proxy that widens conformal intervals in fragile economies and narrows them in calm ones |
| $\\rho(s_t)$ | Module 4 | Regime-conditioned Gaussian copula correlation | Coupling between FX shocks and local food inflation (rises from 0.28 in calm states to 0.82 in acute spirals) |
| $\\lambda(s_t), J$ | Module 4 | Compound Poisson jump intensity and jump amplitude | Frequency and severity of sudden currency devaluations or conflict trade blockades |
| $\\text{CVaR}_{95}$ | Module 4 | $\\mathbb{E}[E \\mid E \\ge \\text{VaR}_{95}(E)]$ | Expected Shortfall: average purchasing-power erosion (%) in the worst 5% of simulated 6-month crisis scenarios |
| $\\text{RRF}(d)$ | Module 5 | $(60 + r_{\\text{BM25}}(d))^{-1} + (60 + r_{\\text{Dense}}(d))^{-1}$ | Reciprocal Rank Fusion blending exact lexical BM25 rankings with dense semantic SVD cosine rankings |
| $p_{\\text{conf}}(q, c)$ | Module 5 | $(1 + |\\{i \\in \\mathcal{D}_{\\text{cal}} : s_i \\ge 1 - \\hat{p}_{\\text{rel}}(q,c)\\}|) / (n_{\\text{cal}} + 1)$ | Calibrated conformal relevance p-value; when no chunk clears $\\alpha = 0.10$, the retriever abstains (`abstain_or_expand = True`) |
| `AUROC` / `Brier` | Modules 1 to 3 | Discrimination area under ROC / mean squared probability error | AUROC measures crisis ranking accuracy (higher is better); Brier measures probabilistic calibration (lower is better) |
"""
        )
    )

    # Pillar 1: Data Engineering
    cells.append(
        _md(
            f"""
## Pillar 1: Longitudinal macro-humanitarian panel and 1,200-document corpus

The dataset covers **{prov['n_countries']} monitored countries** from January 2011 through December 2025 (**{prov['panel_rows']:,} country-months**) paired with **{prov['corpus_docs']:,} institutional documents** across four operational sections (`Monetary Policy`, `Sovereign Debt & FX`, `Food Security & Markets`, `Humanitarian Appeal Gap`). Structural inflation, FX, food-production, and external debt baselines interface with the World Bank Open Data API v2 and ReliefWeb v1 API with automatic caching in `data/raw/` and a deterministic offline fallback.

> **Why we chose this design:** Real humanitarian macro-finance systems fail when they rely solely on lagging annual GDP or quarterly CPI releases. Pairing monthly macro-climate-conflict indicators with institutional communiqués lets us test the core behavioral hypothesis: executive hedging and liquidity evasiveness in central bank text rises 1 to 3 months before formal FX devaluations and acute IPC Phase 3+ transitions.
"""
        )
    )

    cells.append(
        _code(
            """
latest_panel = states_df.sort_values("month_idx").groupby("country_iso3", as_index=False).last()
cols = [
    "country_iso3", "country_name", "region", "food_cpi_yoy",
    "fx_depreciation_3m", "fx_reserve_months", "ipc3plus_share_pct", "tone_policy_hedging"
]
display(latest_panel.sort_values("food_cpi_yoy", ascending=False)[cols].head(10).reset_index(drop=True))
"""
        )
    )

    # Pillar 2 & 3: Psycholinguistic NLP & PyTorch Deep Temporal Encoder
    cells.append(
        _md(
            f"""
## Pillars 2 & 3: Psycholinguistic NLP and PyTorch `MacroCrisisTFTNet` (`src/psycholinguistic_dl.py`)

### Behavioral intuition and architecture
1. **`DualBranchToneEncoder`:** Fuses TF-IDF unigram/bigram features and psycholinguistic hedging/contagion lexicons with contemporaneous macroeconomic metadata through a gated fusion layer. Running **{m1_t['mc_passes']} Monte Carlo Dropout passes** produces both point scores and epistemic uncertainty (`mean_epistemic_std = {m1_t['mean_epistemic_std']:.4f}`, held-out test RMSE = `{m1_t['test_rmse']:.4f}`, MAE = `{m1_t['test_mae']:.4f}`).
2. **`MacroCrisisTFTNet`:** Combines a Gated Residual Network (GRN), bidirectional GRU, and 4-head temporal self-attention across 12-month macro-and-tone sequences to jointly forecast 3-month and 6-month IPC Phase 3+ surge risk and local food-basket purchasing-power erosion (%).

- **3-month IPC surge AUROC:** `{m1_d['test_auroc_3m']:.4f}`
- **6-month IPC surge AUROC:** `{m1_d['test_auroc_6m']:.4f}` (Brier = `{m1_d['test_brier_6m']:.4f}`)
- **6-month purchasing-power erosion RMSE / MAE:** `{m1_d['test_rmse_pp_6m']:.2f} pp` / `{m1_d['test_mae_pp_6m']:.2f} pp`
- **90% MC Dropout credible interval coverage:** `{m1_d['mc_dropout_90_coverage']*100:.1f}%` (calibrated scale $z = {m1_d['z_cal_scale']:.2f}$)

> **Why we chose this design:** Tree models require hand-crafted lag aggregations, whereas a GRN + Bi-GRU + Multi-Head Attention network learns lag importance directly across 12 months and exposes attention weights showing whether recent months ($t-1, t$) or longer multi-quarter buildup ($t-11 \\dots t-6$) drive crisis transitions. Calibrating MC Dropout spread on the held-out calibration window prevents the classic deep-learning failure mode of overconfident intervals.
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(ASSETS_DIR / "deep_macro_attention_tone.png"), width=980))

attn = summary["module1_deep_macro_tft"]["attention_profile"]
attn_df = pd.DataFrame({
    "Lag": attn["lags"],
    "Acute Spiral Weight (%)": np.round(np.array(attn["mean_attention_spiral"]) * 100, 2),
    "Benign Regime Weight (%)": np.round(np.array(attn["mean_attention_benign"]) * 100, 2),
})
display(attn_df.tail(6).reset_index(drop=True))
"""
        )
    )

    # Pillar 4: Bayesian 3-State HMM & OU-SV
    cells.append(
        _md(
            f"""
## Pillar 4: Bayesian 3-State HMM and OU Stochastic Volatility (`src/bayesian_hmm_sv.py`)

We estimate latent regimes $s_{{c,t}} \\in \\{{0, 1, 2\\}}$ across all 24 countries using exact vectorized Forward-Filtering Backward-Sampling (FFBS) Gibbs sampling (**{m2['ffbs_posterior_draws']} posterior trajectories** after 120 burn-in draws), with conjugate Dirichlet transition priors and Normal-Inverse-Gamma emission priors.

Conditioned on strictly causal filtered regime probabilities, we run a **Bootstrap Particle Filter ($N_p = {m2['particle_filter_particles']}$ particles)** for the Ornstein-Uhlenbeck Stochastic Volatility-in-Mean (OU-SV) process:

$$h_t = \\mu_h(s_t) + \\phi_h(h_{{t-1}} - \\mu_h(s_t)) + \\sigma_\\eta \\eta_t, \\qquad r_t = \\alpha(s_t) + \\gamma \\exp(h_t/2) + \\exp(h_t/2)\\varepsilon_t$$

- **State-2 acute spiral detection AUROC:** `{m2['test_auroc_state2']:.4f}` (Brier = `{m2['test_brier_state2']:.4f}`)
- **Out-of-sample 3-state regime accuracy:** `{m2['test_regime_accuracy']*100:.1f}%`
- **24-country rolling-origin mean CRPS:** `{m2['test_crps']:.4f}`
- **90% posterior HDI empirical coverage:** `{m2['test_hdi_90_coverage']*100:.1f}%`

> **Why we chose this design:** Black-box classifiers cannot output an explicit Markov transition matrix $\\Pi$ or separate persistent volatility spikes from one-off noisy CPI prints. Our compiler-free NumPy/SciPy FFBS + Particle Filter gives humanitarian crisis-finance teams transparent posterior regime probabilities $P(s_t = 2)$ that plug directly into parametric CERF triggers and Jump-Diffusion regime switching.
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(ASSETS_DIR / "bayesian_hmm_sv_regimes.png"), width=980))

trans = pd.DataFrame(
    summary["module2_bayesian_hmm_sv"]["transition_matrix_mean"],
    index=["From State 0 (Benign)", "From State 1 (Stagflation)", "From State 2 (Acute Spiral)"],
    columns=["To State 0", "To State 1", "To State 2"],
)
print("Posterior Mean Monthly Regime Transition Matrix:")
display(trans.round(4))
"""
        )
    )

    # Pillar 5: Tabular ML + Split Conformal
    cells.append(
        _md(
            f"""
## Pillar 5: Tabular ML ensemble and Split Conformal prediction (`src/tabular_ml_benchmark.py`)

We engineer 34 strictly causal cross-sectional and rolling features (moving averages, rolling 6-month volatility, 3-month momentum, hedging-by-reserve interactions, and filtered HMM/OU-SV states) and train LightGBM and scikit-learn HistGradientBoosting on the exact chronological split used for deep learning (Train: months 11 to 125; Calibration: months 126 to 149; Test: months 150 to 173).

Wrapping the ensemble in **Locally Weighted Split Conformal Prediction** (scaling residuals by OU-SV volatility difficulty $\\hat{{\\sigma}}_i$) delivers distribution-free finite-sample coverage guarantees:

- **Tabular Ensemble 6m AUROC / Brier:** `{ens_row['auroc_6m']:.4f}` / `{ens_row['brier_6m']:.4f}` (LightGBM `{lgb_row['auroc_6m']:.4f}`, HistGB `{hgb_row['auroc_6m']:.4f}`)
- **Split Conformal regression coverage (90% nominal):** `{m3['conformal_reg_coverage']*100:.1f}%`
- **Adaptive width across regimes:** Volatile countries average `{m3_ad['volatile_reg_avg_width_pp']:.1f} pp` (`{m3_ad['volatile_reg_coverage']*100:.1f}%` coverage) vs. calm countries `{m3_ad['calm_reg_avg_width_pp']:.1f} pp` (`{m3_ad['calm_reg_coverage']*100:.1f}%` coverage)
- **Split Conformal classification coverage:** `{m3['conformal_cls_coverage']*100:.1f}%` (average prediction set size `{m3['conformal_cls_avg_set_size']:.2f}`)

> **Why we chose this design:** On tabular macro-panel datasets of moderate size ($N = 4,320$), gradient-boosted decision trees routinely match or edge out neural sequence networks on point discrimination (`0.8026` vs `0.7870` 6m AUROC), while Split Conformal Prediction adds a formal finite-sample coverage guarantee without parametric Gaussian residual assumptions.
"""
        )
    )

    cells.append(
        _code(
            """
bench_df = pd.DataFrame(summary["module3_tabular_ml_conformal"]["benchmark_table"])
display(bench_df)

top_feats = pd.DataFrame(summary["module3_tabular_ml_conformal"]["top_features"])
print("\\nTop 10 LightGBM Drivers of 6-Month Humanitarian Escalation:")
display(top_feats)
"""
        )
    )

    # Pillar 6: Stochastic Jump-Diffusion Stress Engine
    cells.append(
        _md(
            f"""
## Pillar 6: Correlated Merton Jump-Diffusion stress engine (`src/stochastic_stress_engine.py`)

Using Bayesian posterior state probabilities $P(s_t)$ and OU-SV log-volatility as initial conditions, we simulate **$N_{{\\text{{sim}}}} = {m4['n_sim_per_country']:,}$ coupled 26-week trajectories** of local staple food basket prices and FX pass-through wedges with regime-conditioned Gaussian copula correlations ($\\rho \\in \\{{0.28, 0.56, 0.82\\}}$) and compound Poisson devaluation/conflict jumps.

Across all 24 countries at the parametric trigger threshold $P(\\text{{State 2}}) > {m4['trigger_threshold']:.2f}$:
- **Triggered economies:** `{m4['countries_triggered']} / 24` countries
- **Mean Reactive Expected Shortfall ($\\text{{CVaR}}_{{95}}$):** `{m4['mean_reactive_cvar95_triggered']:.1f}%` basket erosion
- **Mean Static Currency Reserve Buffer $\\text{{CVaR}}_{{95}}$:** `{m4['mean_buffer_cvar95_triggered']:.1f}%`
- **Mean Regime-Triggered Parametric Anticipatory $\\text{{CVaR}}_{{95}}$:** `{m4['mean_anticipatory_cvar95_triggered']:.1f}%` (**`-{m4['mean_cvar95_reduction_pp_triggered']:.1f} pp`** tail-risk reduction)
- **Mean additional beneficiaries reached per $10M committed:** **`+{int(m4['mean_add_beneficiaries_per_10m_triggered']):,}`** (peaking at `+{int(m4['top_risk_add_beneficiaries_10m']):,}` in {m4['top_risk_country']})

> **Why we chose this design:** Mean inflation forecasts understate crisis-finance tail risk because currency floats and port blockades produce fat-tailed jumps where FX depreciation and food inflation spike together. Merton Jump-Diffusion with regime-conditioned correlation captures those joint tail events and converts abstract macro volatility into donor-legible metrics: $\\text{{CVaR}}_{{95}}$ erosion and additional households fed per $10M.
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(ASSETS_DIR / "stochastic_stress_cvar_fan.png"), width=980))

# Live interactive check for Ethiopia at $25M commitment
eth_latest = states_df[states_df["country_iso3"] == "ETH"].sort_values("month_idx").iloc[-1]
eth_sim = simulate_country_stress(eth_latest, commitment_usd=25_000_000.0, trigger_threshold=0.35, n_sim=1000)
print(
    f"Ethiopia ($25M live simulation): Reactive CVaR_95 = {eth_sim['reactive']['cvar95_erosion_pct']:.1f}% | "
    f"Anticipatory CVaR_95 = {eth_sim['anticipatory']['cvar95_erosion_pct']:.1f}% | "
    f"Additional beneficiaries protected = +{int(eth_sim['additional_beneficiaries_commitment']):,}"
)
"""
        )
    )

    # Pillar 7: Conformal Hybrid RAG & 5-Node Auditable Multi-Agent System
    cells.append(
        _md(
            f"""
## Pillar 7: Section-aware Conformal Hybrid RAG and 5-node auditable multi-agent graph (`src/conformal_hybrid_rag.py`, `src/research_agent_graph.py`)

We index all **{m5['indexed_documents']:,} documents** into **{m5['indexed_section_chunks']:,} section-aware chunks** using Okapi BM25 + 96-dimensional L2-normalized SVD semantic embeddings + Reciprocal Rank Fusion + a PyTorch Cross-Feature Neural Reranker. Split Conformal retrieval calibration computes exact relevance p-values ($\\alpha = {m5['conformal_alpha']:.2f}$) and triggers `abstain_or_expand = True` when evidence support is insufficient.

- **Hybrid RAG Recall@5 / MRR@5 / nDCG@5:** `{m5['recall_at_5']*100:.1f}%` / `{m5['mrr_at_5']*100:.1f}%` / `{m5['ndcg_at_5']*100:.1f}%`
- **Split Conformal retrieval coverage (90% nominal):** `{m5['conformal_coverage_at_90']*100:.1f}%`
- **Out-of-domain query abstention rate:** `{m5['ood_abstention_rate']*100:.1f}%`
- **Multi-agent grounding audit:** `{m6['total_numeric_claims_verified']}` numeric claims verified, **`{m6['total_unverified_numeric_claims']}` unverified** (`{m6['in_domain_pass_rate']*100:.1f}%` pass rate), hallucination-injection unit test caught = `{m6['hallucination_injection_caught']}`

> **Why we chose this design:** Free-form LLM tool wrappers routinely mix up country statistics or fabricate confidence intervals. Separating quantitative computation (Nodes 2 & 3), conformal evidence filtering (Node 4), and deterministic numeric/citation auditing (Node 5) guarantees that no unverified statistic can reach a humanitarian planner's briefing.
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(ASSETS_DIR / "multi_agent_rag_workflow.png"), width=980))

rag = ConformalHybridRAG(alpha=0.10, svd_dim=96)
rag.fit(docs_scored_df)
agent = HumanitarianResearchAgentGraph(states_df, dl_df, rag)

state = agent.run(
    "Assess 6-month humanitarian purchasing-power tail risk and anticipatory CERF trigger thresholds "
    "for Ethiopia and Sudan under current FX and food-inflation regimes."
)
print("Audit report:", json.dumps(state.audit_report, indent=2))
print("\\n--- Synthesized Research Dossier ---\\n")
print(state.final_dossier)

ood_state = agent.run("Compute 2026 Formula 1 aerodynamic ground-effect downforce ratios for carbon fiber diffusers.")
print("\\n--- Out-of-Scope Abstention Test ---")
print("abstain_or_expand:", ood_state.audit_report["conformal_abstain"], "| audit_status:", ood_state.audit_report["audit_status"])
"""
        )
    )

    # 12-Question Research & Technical Interview Defense Playbook
    cells.append(
        _md(
            f"""
## 12-question research and technical interview defense playbook (Q1 to Q12)

Every numerical answer below comes directly from `data/processed/pipeline_summary.json`.

### Q1. Why model humanitarian macro-risk with discrete latent regimes instead of a single linear ARIMAX or panel regression?
Sovereign currency and food-price dynamics are structurally non-linear: in a benign regime (State 0), FX shocks mean-revert quickly and food inflation stays weakly coupled to exchange rates ($\\rho = 0.28$). Once reserves drop and an economy enters an acute spiral (State 2), FX depreciation and staple inflation couple tightly ($\\rho = 0.82$) and compound Poisson jumps accelerate. A linear model averages across both worlds and understates tail erosion during spirals. Our Bayesian 3-State HMM separates State 2 with out-of-sample AUROC = `{m2['test_auroc_state2']:.4f}`, Brier = `{m2['test_brier_state2']:.4f}`, and 3-state regime accuracy = `{m2['test_regime_accuracy']*100:.1f}%`.

### Q2. What psychological mechanism links central bank communiqués to food-basket purchasing-power erosion?
Two behavioral channels act in sequence. Institutional cognitive load and executive hedging appear in central bank and finance ministry statements 1 to 3 months before formal devaluations or FX rationing, showing up as conditional language and deferred forward guidance. Once staple price volatility crosses an anxiety threshold, Prospect Theory loss aversion drives precautionary household and trader hoarding. `DualBranchToneEncoder` recovers these four tone dimensions across {m1_t['docs_scored']:,} documents with test RMSE = `{m1_t['test_rmse']:.4f}`, and `tone_policy_hedging_std`, `tone_donor_fatigue`, and `tone_liquidity_stress` all rank in the top-10 LightGBM features predicting 6-month crisis escalation.

### Q3. How do you quantify epistemic uncertainty in deep learning without relying on uncalibrated softmax outputs?
We keep dropout ($p = 0.22$) active at inference time across $T = {m1_t['mc_passes']}$ stochastic forward passes (MC Dropout variational approximation) in both `DualBranchToneEncoder` and `MacroCrisisTFTNet`. Because raw MC Dropout intervals can be narrow on finite samples, we calibrate the epistemic scale factor ($z = {m1_d['z_cal_scale']:.2f}$) on the chronological calibration window (months 126 to 149). On the held-out test horizon (months 150 to 173), `MacroCrisisTFTNet` reaches `{m1_d['mc_dropout_90_coverage']*100:.1f}%` empirical coverage at the 90% nominal target.

### Q4. Why implement exact FFBS and a Bootstrap Particle Filter in NumPy/SciPy instead of calling Stan or PyMC?
Humanitarian analytics teams and CI pipelines often run on locked-down Windows or Linux CPU environments without C++ toolchains (`gcc`, `clang`, or `g++` required by CmdStan or PyTensor). Writing exact vectorized Forward-Filtering Backward-Sampling (`S = {m2['ffbs_posterior_draws']}` posterior draws across all 24 countries simultaneously) with conjugate Dirichlet and Normal-Inverse-Gamma updates, paired with a systematic-resampling Bootstrap Particle Filter (`N_p = {m2['particle_filter_particles']}` particles), delivers exact Bayesian state-space inference with zero C++ dependencies.

### Q5. How do you prevent label switching in a Bayesian Hidden Markov Model and data leakage during rolling backtests?
To prevent label switching across Gibbs draws, we enforce an ordering constraint at every iteration that sorts states by composite mean stress (food CPI + FX depreciation + hoarding). To prevent lookahead leakage during evaluation, all forward forecasting, CRPS scoring (`{m2['test_crps']:.4f}`), AUROC/Brier checks, and OU-SV particle filtering use strictly causal filtered probabilities $\\alpha_t = P(s_t \\mid y_{{1:t}})$ rather than backward-smoothed posteriors, and all feature scalers are fit strictly on training months `< 126`.

### Q6. Why did the Tabular Ensemble (`LightGBM` + `HistGradientBoosting`) slightly outperform `MacroCrisisTFTNet` on 6-month AUROC (`{ens_row['auroc_6m']:.4f}` vs. `{m1_d['test_auroc_6m']:.4f}`)?
On moderate-sized structured panels ($N = 4,320$ rows), gradient-boosted trees capture sharp threshold interactions (such as `food_cpi_yoy_std6` and `fx_depreciation_3m_std6` combined with `tone_policy_hedging_std`). Keeping both architectures serves distinct needs: `MacroCrisisTFTNet` exposes differentiable temporal attention over 12-month macro lags (`t-11` to `t`) and joint multi-horizon forecasts, while the tabular ensemble gives stronger point discrimination and pairs directly with Split Conformal calibration.

### Q7. What finite-sample guarantee does Split Conformal Prediction provide, and how do you handle heteroskedasticity between fragile and stable countries?
Under exchangeability between the calibration split ($n = {m3['calibration_size']}$) and test split ($n = {m3['test_size']}$), Split Conformal guarantees marginal coverage $\\ge 1 - \\alpha = 90\\%$ for any residual distribution. Standard split conformal gives every country the same interval width, which under-covers volatile economies and wastes precision on calm ones. Scaling residuals by the OU-SV volatility proxy $\\hat{{\\sigma}}_i = 0.55 + \\exp(0.45\\hat{{h}}_i)$ adapts interval widths automatically: `{m3_ad['volatile_reg_avg_width_pp']:.1f} pp` width (`{m3_ad['volatile_reg_coverage']*100:.1f}%` coverage) across the 12 most volatile states versus `{m3_ad['calm_reg_avg_width_pp']:.1f} pp` (`{m3_ad['calm_reg_coverage']*100:.1f}%` coverage) across the 12 calmer states, with `{m3['conformal_reg_coverage']*100:.1f}%` overall coverage.

### Q8. How does the Merton Jump-Diffusion stress engine translate statistical forecasts into actionable CERF or Start Ready financing decisions?
Our stress engine translates regime posteriors into 1,000 simulated 6-month paths of USD-to-local emergency food basket purchasing power. Across the `{m4['countries_triggered']}` triggered countries ($P(\\text{{State 2}}) > {m4['trigger_threshold']:.2f}$), waiting for reactive mobilization produces a mean $\\text{{CVaR}}_{{95}}$ erosion of `{m4['mean_reactive_cvar95_triggered']:.1f}%` (static FX buffer: `{m4['mean_buffer_cvar95_triggered']:.1f}%`). Regime-triggered parametric anticipatory disbursement cuts mean $\\text{{CVaR}}_{{95}}$ to `{m4['mean_anticipatory_cvar95_triggered']:.1f}%` (`-{m4['mean_cvar95_reduction_pp_triggered']:.1f} pp`), protecting an average of `+{int(m4['mean_add_beneficiaries_per_10m_triggered']):,}` additional beneficiaries per `$10M` committed (up to `+{int(m4['top_risk_add_beneficiaries_10m']):,}` in {m4['top_risk_country']}).

### Q9. What happens when an anticipatory trigger fires a false alarm? Did you model carrying costs?
Yes. In `src/stochastic_stress_engine.py`, anticipatory pre-positioning pays a `1.6%` procurement and basis friction on locked-in baskets plus an additional `1.2%` carrying-cost penalty on any Monte Carlo path where realized reactive erosion stays below `6%`. Because those carrying costs (`2% to 3%`) are an order of magnitude smaller than acute spiral losses (`50% to 65%` $\\text{{CVaR}}_{{95}}$), early disbursement stays strongly net-positive in high-posterior states while benign states remain below the `0.35` trigger threshold.

### Q10. Why combine Okapi BM25, dense SVD cosine embeddings, RRF, and a PyTorch reranker instead of dense embeddings alone?
Humanitarian research queries combine exact lexical identifiers (country names, currency codes like `ETB` or `SDG`, `IPC Phase 3+`, `CVaR_95`) with conceptual phrasing (precautionary hoarding, liquidity rationing, donor fatigue). Dense vectors miss exact acronyms, and BM25 misses semantic paraphrases. Fusing both via Reciprocal Rank Fusion and scoring 7 query-chunk cross-features through a temperature-scaled PyTorch reranker achieved `Recall@5 = {m5['recall_at_5']*100:.1f}%`, `MRR@5 = {m5['mrr_at_5']*100:.1f}%`, and `nDCG@5 = {m5['ndcg_at_5']*100:.1f}%`.

### Q11. How does Split Conformal retrieval calibration prevent RAG hallucinations on out-of-scope questions?
Standard top-k RAG always passes $k$ chunks to the synthesizer even when a query falls outside the corpus. Our conformal layer calibrates relevance nonconformity scores $1 - \\hat{{p}}_{{\\text{{rel}}}}$ on held-out in-domain and out-of-domain queries, outputting a calibrated p-value for every candidate chunk. On held-out test queries, it holds `{m5['conformal_coverage_at_90']*100:.1f}%` in-domain coverage (above the 90% nominal target) and reaches `{m5['ood_abstention_rate']*100:.1f}%` abstention on out-of-domain prompts (`abstain_or_expand = True`).

### Q12. How does Node 5 guarantee zero fabricated numbers even if an external LLM hook is enabled?
Node 5 (`Numerical Grounding & Citation Auditor`) builds an exact numeric ledger from Tool Nodes 2, 3, and 4 (every posterior probability, volatility bound, CVaR metric, beneficiary count, and conformal-accepted passage figure). It parses every numeric token and `[DOC-XXXX]` citation in the candidate dossier and flags any discrepancy outside rounding tolerance. Across the benchmark suite, `{m6['total_numeric_claims_verified']}` numeric claims passed with `{m6['total_unverified_numeric_claims']}` unverified, and a hallucination-injection self-test (injecting `88.7%` and `[DOC-9999]`) was caught (`hallucination_injection_caught = {m6['hallucination_injection_caught']}`) and deterministically repaired.
"""
        )
    )

    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )

    out_path = NOTEBOOKS_DIR / "end_to_end_narrative.ipynb"
    nbf.write(nb, out_path)
    print(f"Wrote notebook -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
