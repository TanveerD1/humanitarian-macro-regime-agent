"""One-command end-to-end pipeline orchestrator outputting data/processed/pipeline_summary.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import PROCESSED_DIR, ensure_directories
from src.bayesian_hmm_sv import run_bayesian_hmm_sv
from src.conformal_hybrid_rag import ConformalHybridRAG
from src.data_loader import build_panel_and_corpus
from src.psycholinguistic_dl import run_macro_tft_forecaster, run_psycholinguistic_tone_encoder
from src.research_agent_graph import run_agent_benchmark_suite
from src.stochastic_stress_engine import run_portfolio_stress_tests
from src.tabular_ml_benchmark import run_tabular_ml_benchmark
from src.visualizations import generate_all_figures


def run_full_pipeline(offline: bool = False) -> dict[str, Any]:
    """Execute all 6 analytical modules + 300-DPI visualization generation."""
    t_start = time.perf_counter()
    ensure_directories()

    print(f"[1/7] Building 24-country panel & 1,200-doc corpus (offline={offline})...", flush=True)
    panel_df, corpus_df, provenance = build_panel_and_corpus(offline=offline)

    print("[2/7] Module 1: Training PyTorch DualBranchToneEncoder & MacroCrisisTFTNet (MC Dropout T=30)...", flush=True)
    scored_docs_df, enriched_panel, tone_metrics = run_psycholinguistic_tone_encoder(corpus_df, panel_df, mc_passes=30)
    dl_preds_df, dl_metrics = run_macro_tft_forecaster(enriched_panel, seq_len=12, mc_passes=30)

    print("[3/7] Module 2: Running Bayesian 3-State HMM (FFBS S=500) & OU-SV Particle Filter (N_p=400)...", flush=True)
    states_df, hmm_metrics = run_bayesian_hmm_sv(enriched_panel, n_draws=500, n_particles=400)

    print("[4/7] Module 3: Training LightGBM + HistGB & Split Conformal calibration...", flush=True)
    _, ml_results = run_tabular_ml_benchmark(states_df, dl_metrics=dl_metrics, hmm_metrics=hmm_metrics, alpha=0.10)

    print("[5/7] Module 4: Simulating 1,000-path Merton Jump-Diffusion stress tests across 24 countries...", flush=True)
    stress_summary_df, stress_metrics = run_portfolio_stress_tests(
        states_df, commitment_usd=10_000_000.0, trigger_threshold=0.35, n_sim=1000
    )
    sample_paths = json.loads((PROCESSED_DIR / "stress_test_paths_sample.json").read_text(encoding="utf-8"))

    print("[6/7] Modules 5 & 6: Indexing Conformal Hybrid RAG & auditing 5-Node Multi-Agent Research Graph...", flush=True)
    rag_engine = ConformalHybridRAG(alpha=0.10, svd_dim=96)
    rag_metrics = rag_engine.fit(scored_docs_df)
    agent_summary = run_agent_benchmark_suite(states_df, dl_preds_df, rag_engine)

    print("[7/7] Generating 300-DPI publication charts in assets/...", flush=True)
    figures = generate_all_figures(
        states_df=states_df,
        dl_metrics=dl_metrics,
        hmm_metrics=hmm_metrics,
        stress_summary_df=stress_summary_df,
        sample_paths=sample_paths,
        stress_metrics=stress_metrics,
        rag_metrics=rag_metrics,
        agent_summary=agent_summary,
    )

    # Latest 24-country snapshot for quick UI & reporting access
    latest_rows = (
        states_df.sort_values("month_idx")
        .groupby("country_iso3", as_index=False)
        .last()
        .merge(stress_summary_df[["country_iso3", "reactive_cvar95_pct", "anticipatory_cvar95_pct", "add_beneficiaries_per_10m"]], on="country_iso3", how="left")
        .sort_values("hmm_p_state2", ascending=False)
    )
    latest_watchlist = latest_rows[
        [
            "country_iso3",
            "country_name",
            "region",
            "date",
            "hmm_p_state2",
            "hmm_map_regime",
            "sv_log_vol_mean",
            "food_cpi_yoy",
            "fx_depreciation_3m",
            "ipc3plus_share_pct",
            "tone_policy_hedging",
            "reactive_cvar95_pct",
            "anticipatory_cvar95_pct",
            "add_beneficiaries_per_10m",
        ]
    ].to_dict(orient="records")

    elapsed = round(time.perf_counter() - t_start, 2)
    summary: dict[str, Any] = {
        "pipeline_runtime_seconds": elapsed,
        "offline_mode": offline,
        "data_provenance": provenance,
        "module1_psycholinguistic_tone": tone_metrics,
        "module1_deep_macro_tft": dl_metrics,
        "module2_bayesian_hmm_sv": hmm_metrics,
        "module3_tabular_ml_conformal": ml_results,
        "module4_stochastic_stress": stress_metrics,
        "module5_conformal_rag": rag_metrics,
        "module6_multi_agent_audit": {
            k: v for k, v in agent_summary.items() if k != "runs"
        },
        "figures": figures,
        "latest_watchlist_top10": latest_watchlist[:10],
    }
    (PROCESSED_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Pipeline completed cleanly in {elapsed:.2f}s -> data/processed/pipeline_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Humanitarian Macro Regime Agent pipeline.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached or deterministic offline snapshots without calling World Bank / ReliefWeb APIs.",
    )
    args = parser.parse_args()
    run_full_pipeline(offline=args.offline)


if __name__ == "__main__":
    main()
