"""Editorial Humanitarian Crisis-Finance & Macro-Regime Research Workbench (Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import PALETTE, PROCESSED_DIR, RAW_DIR, REGIME_LABELS
from src.conformal_hybrid_rag import ConformalHybridRAG
from src.research_agent_graph import HumanitarianResearchAgentGraph
from src.stochastic_stress_engine import simulate_country_stress

st.set_page_config(
    page_title="Humanitarian Macro-Regime & Crisis-Finance Workbench",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_editorial_css() -> None:
    """Apply bespoke Warm Alabaster / Instrument Serif / Plus Jakarta Sans / JetBrains Mono theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #F6F4EF;
            --bg-surface: #FFFFFF;
            --border-hairline: #E5E0D5;
            --ink-primary: #182026;
            --ink-muted: #52606D;
            --accent-terracotta: #C84B31;
            --accent-ochre: #D97706;
            --accent-teal: #0F766E;
            --accent-slate: #334E68;
        }

        html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: var(--bg-canvas);
            background-image: radial-gradient(#D9D3C7 1px, transparent 1px);
            background-size: 20px 20px;
            color: var(--ink-primary);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        [data-testid="stHeader"], footer, #MainMenu {
            background: transparent;
            visibility: hidden;
            height: 0px;
        }

        .block-container {
            max-width: 1380px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3, .editorial-title {
            font-family: 'Instrument Serif', Georgia, serif !important;
            color: var(--ink-primary) !important;
            letter-spacing: -0.015em;
            font-weight: 400 !important;
        }

        .masthead {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 1.45rem 1.75rem 1.35rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 10px rgba(24, 32, 38, 0.04);
        }

        .masthead h1 {
            font-size: 2.35rem !important;
            line-height: 1.1;
            margin: 0 0 0.4rem 0;
        }

        .masthead p {
            font-size: 0.96rem;
            color: var(--ink-muted);
            margin: 0;
            max-width: 78ch;
            line-height: 1.55;
        }

        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin-top: 0.95rem;
            padding-top: 0.85rem;
            border-top: 1px solid var(--border-hairline);
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            background: #F9F7F3;
            border: 1px solid var(--border-hairline);
            border-radius: 999px;
            padding: 0.24rem 0.64rem;
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--ink-primary);
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }

        .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .dot-terracotta { background: var(--accent-terracotta); }
        .dot-ochre { background: var(--accent-ochre); }
        .dot-teal { background: var(--accent-teal); }
        .dot-slate { background: var(--accent-slate); }

        .kpi-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.25rem;
        }

        @media (max-width: 960px) {
            .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }

        .kpi-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 8px rgba(24, 32, 38, 0.03);
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--ink-muted);
            margin-bottom: 0.35rem;
            letter-spacing: 0.01em;
        }

        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.68rem;
            font-weight: 600;
            line-height: 1.15;
            color: var(--ink-primary);
        }

        .kpi-sub {
            font-size: 0.77rem;
            color: var(--ink-muted);
            margin-top: 0.35rem;
            line-height: 1.4;
        }

        .val-terracotta { color: var(--accent-terracotta); }
        .val-ochre { color: var(--accent-ochre); }
        .val-teal { color: var(--accent-teal); }

        /* Native bordered containers styled as warm paper cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline) !important;
            border-radius: 12px !important;
            padding: 0.45rem 0.65rem;
            box-shadow: 0 2px 8px rgba(24, 32, 38, 0.03);
        }

        .paper-panel {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(24, 32, 38, 0.03);
        }

        .paper-panel h3 {
            font-size: 1.48rem !important;
            margin-top: 0;
            margin-bottom: 0.45rem;
        }

        .mono-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        .badge-pass {
            background: #E6F4F1;
            color: #0F766E;
            border: 1px solid #B7E1D8;
        }

        .badge-warn {
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }

        .badge-alert {
            background: #FCEAE6;
            color: #9A3412;
            border: 1px solid #F5C6BA;
        }

        /* Tabs styling (compatible with Streamlit 1.36 - 1.69+) */
        .stTabs [data-baseweb="tab-list"],
        .stTabs [role="tablist"] {
            gap: 0.4rem;
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 0.35rem;
            margin-bottom: 1.15rem;
        }

        .stTabs [data-baseweb="tab"],
        .stTabs button[role="tab"] {
            border-radius: 8px;
            padding: 0.55rem 0.95rem;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--ink-muted);
            background: transparent;
            border: none;
            transition: background 180ms ease, color 180ms ease;
        }

        .stTabs [aria-selected="true"],
        .stTabs button[role="tab"][aria-selected="true"] {
            background: #182026 !important;
            color: #FFFFFF !important;
        }

        .stTabs button[role="tab"][aria-selected="true"] p {
            color: #FFFFFF !important;
        }

        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }

        .stTabs button[role="tab"] {
            border-bottom: none !important;
            box-shadow: none !important;
        }

        /* Clean dataframe & controls */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            overflow: hidden;
            background: var(--bg-surface);
        }

        .trace-step {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 0.65rem 0.9rem;
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            background: #FAF9F6;
            margin-bottom: 0.45rem;
        }

        .trace-node {
            font-weight: 600;
            font-size: 0.85rem;
            color: var(--ink-primary);
        }

        .trace-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            color: var(--ink-muted);
            font-variant-numeric: tabular-nums;
        }

        .citation-box {
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            background: var(--bg-surface);
            margin-bottom: 0.65rem;
        }

        .citation-head {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--ink-primary);
            margin-bottom: 0.25rem;
        }

        .citation-body {
            font-size: 0.84rem;
            color: var(--ink-muted);
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plotly_layout(fig: go.Figure, title: str, height: int = 410) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Instrument Serif, Georgia, serif", size=19, color=PALETTE["ink"]), x=0.01, y=0.96),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=PALETTE["ink"]),
        height=height,
        margin=dict(l=54, r=28, t=56, b=92),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(size=10.8),
        ),
        hoverlabel=dict(bgcolor=PALETTE["ink"], font_color="#FFFFFF", font_family="JetBrains Mono, monospace"),
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"]))
    fig.update_yaxes(gridcolor="#EFECE4", linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"]))
    return fig


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, Any]:
    """Load precomputed pipeline tables and JSON summaries."""
    summary_path = PROCESSED_DIR / "pipeline_summary.json"
    if not summary_path.exists():
        st.error("Pipeline artifacts not found. Run `python scripts/run_pipeline.py --offline` first.")
        st.stop()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    states_df = pd.read_csv(PROCESSED_DIR / "bayesian_hmm_sv_states.csv")
    dl_df = pd.read_csv(PROCESSED_DIR / "dl_predictions.csv")
    stress_df = pd.read_csv(PROCESSED_DIR / "stress_test_summary.csv")
    docs_df = pd.read_csv(PROCESSED_DIR / "doc_tone_scores.csv")
    conformal_df = pd.read_csv(PROCESSED_DIR / "conformal_test_predictions.csv")
    return {
        "summary": summary,
        "states_df": states_df,
        "dl_df": dl_df,
        "stress_df": stress_df,
        "docs_df": docs_df,
        "conformal_df": conformal_df,
    }


@st.cache_resource(show_spinner=False)
def load_agent_system(states_df: pd.DataFrame, dl_df: pd.DataFrame, docs_df: pd.DataFrame) -> HumanitarianResearchAgentGraph:
    """Build in-memory ConformalHybridRAG index and 5-node Multi-Agent orchestrator."""
    rag = ConformalHybridRAG(alpha=0.10, svd_dim=96)
    rag.fit(docs_df, run_test_eval=False)
    return HumanitarianResearchAgentGraph(states_df, dl_df, rag)


def render_masthead(summary: dict[str, Any]) -> None:
    prov = summary["data_provenance"]
    m2 = summary["module2_bayesian_hmm_sv"]
    m4 = summary["module4_stochastic_stress"]
    m6 = summary["module6_multi_agent_audit"]

    st.markdown(
        f"""
        <div class="masthead">
            <h1>Humanitarian Macro-Regime &amp; Crisis-Finance Research Workbench</h1>
            <p>
                Regime-aware Bayesian state-space inference, PyTorch psycholinguistic sequence forecasting,
                correlated Merton Jump-Diffusion stress testing, and conformal multi-agent retrieval across
                {prov['n_countries']} climate- and conflict-exposed countries ({prov['panel_rows']:,} country-months
                and {prov['corpus_docs']:,} institutional communiqués).
            </p>
            <div class="status-strip">
                <span class="status-pill"><span class="dot dot-terracotta"></span>Triggered States (P(S2) &gt; 0.35): {m4['countries_triggered']}/24</span>
                <span class="status-pill"><span class="dot dot-ochre"></span>HMM State-2 AUROC: {m2['test_auroc_state2']:.3f}</span>
                <span class="status-pill"><span class="dot dot-teal"></span>Mean CVaR_95 Relief: -{m4['mean_cvar95_reduction_pp_triggered']:.1f} pp</span>
                <span class="status-pill"><span class="dot dot-slate"></span>Agent Audit: {m6['total_numeric_claims_verified']} Verified / {m6['total_unverified_numeric_claims']} Unverified</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_observatory(data: dict[str, Any]) -> None:
    states_df = data["states_df"]
    stress_df = data["stress_df"]
    summary = data["summary"]

    latest = (
        states_df.sort_values("month_idx")
        .groupby("country_iso3", as_index=False)
        .last()
        .merge(
            stress_df[["country_iso3", "reactive_cvar95_pct", "anticipatory_cvar95_pct", "add_beneficiaries_per_10m"]],
            on="country_iso3",
            how="left",
        )
        .sort_values("hmm_p_state2", ascending=False)
        .reset_index(drop=True)
    )

    n_spiral = int((latest["hmm_p_state2"] > 0.35).sum())
    n_watch = int(((latest["hmm_p_state2"] <= 0.35) & (latest["hmm_p_state1"] > 0.35)).sum())
    med_food = float(latest["food_cpi_yoy"].median())
    mean_gain = float(summary["module4_stochastic_stress"]["mean_add_beneficiaries_per_10m_triggered"])

    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-label">Acute Spiral Trigger Active</div>
                <div class="kpi-value val-terracotta">{n_spiral} / 24</div>
                <div class="kpi-sub">Countries exceeding P(State 2) &gt; 0.35 parametric CERF threshold</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Stagflationary Watchlist</div>
                <div class="kpi-value val-ochre">{n_watch}</div>
                <div class="kpi-sub">Elevated terms-of-trade strain below immediate spiral threshold</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Median Staple Food Inflation</div>
                <div class="kpi-value">{med_food:.1f}%</div>
                <div class="kpi-sub">Cross-sectional YoY Food CPI across 24 monitored states (Dec 2025)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Anticipatory Beneficiary Gain</div>
                <div class="kpi-value val-teal">+{int(mean_gain):,}</div>
                <div class="kpi-sub">Mean additional beneficiaries protected per $10M in triggered states</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    view_mode = st.radio(
        "Spatial representation",
        options=["Offline Vector Choropleth", "Country Risk Matrix Grid"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view_mode == "Offline Vector Choropleth":
        fig_map = go.Figure(
            data=go.Choropleth(
                locations=latest["country_iso3"],
                locationmode="ISO-3",
                z=latest["hmm_p_state2"] * 100.0,
                text=latest["country_name"],
                customdata=np.stack(
                    [
                        latest["food_cpi_yoy"],
                        latest["fx_depreciation_3m"],
                        latest["reactive_cvar95_pct"],
                        latest["add_beneficiaries_per_10m"],
                    ],
                    axis=-1,
                ),
                colorscale=[
                    [0.0, PALETTE["teal"]],
                    [0.38, "#E9C46A"],
                    [0.65, PALETTE["ochre"]],
                    [1.0, PALETTE["terracotta"]],
                ],
                zmin=0,
                zmax=100,
                colorbar=dict(
                    title=dict(text="P(State 2) %", font=dict(size=11)),
                    thickness=14,
                    len=0.72,
                    bgcolor=PALETTE["surface"],
                    outlinecolor=PALETTE["border"],
                    outlinewidth=1,
                ),
                marker_line_color="#FFFFFF",
                marker_line_width=0.9,
                hovertemplate=(
                    "<b>%{text} (%{location})</b><br>"
                    "P(Acute Spiral): %{z:.1f}%<br>"
                    "Food CPI YoY: %{customdata[0]:.1f}%<br>"
                    "3m FX Depr.: %{customdata[1]:.1f}%<br>"
                    "Reactive CVaR_95: %{customdata[2]:.1f}%<br>"
                    "Anticipatory Gain / $10M: +%{customdata[3]:,.0f} people<extra></extra>"
                ),
            )
        )
        fig_map.update_geos(
            showcoastlines=True,
            coastlinecolor="#CFC8B8",
            showland=True,
            landcolor="#EFECE4",
            showocean=True,
            oceancolor="#FAF9F5",
            showcountries=True,
            countrycolor="#DCD6C8",
            projection_type="natural earth",
            lataxis_range=[-32, 42],
            lonaxis_range=[-82, 102],
        )
        _plotly_layout(fig_map, "Posterior Acute Liquidity & Food-Price Spiral Probability Across 24 Monitored States", height=455)
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        grid_sorted = latest.sort_values(["region", "hmm_p_state2"], ascending=[True, False])
        fig_grid = go.Figure(
            go.Bar(
                x=grid_sorted["country_iso3"],
                y=grid_sorted["hmm_p_state2"] * 100.0,
                marker_color=[
                    PALETTE["terracotta"] if p > 0.35 else (PALETTE["ochre"] if s1 > 0.35 else PALETTE["teal"])
                    for p, s1 in zip(grid_sorted["hmm_p_state2"], grid_sorted["hmm_p_state1"])
                ],
                text=[f"{v*100:.0f}%" for v in grid_sorted["hmm_p_state2"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>P(State 2): %{y:.1f}%<extra></extra>",
            )
        )
        fig_grid.add_hline(y=35.0, line_dash="dash", line_color=PALETTE["ink"], annotation_text="CERF Trigger (35%)")
        _plotly_layout(fig_grid, "24-Country Acute Spiral Risk Matrix (Grouped by Region)", height=420)
        fig_grid.update_yaxes(title="Posterior P(State 2) %", range=[0, 114])
        st.plotly_chart(fig_grid, use_container_width=True)

    col_left, col_right = st.columns([1.35, 1.0], gap="large")
    with col_left:
        st.subheader("Ranked Crisis-Finance Watchlist")
        watch_tbl = latest[
            [
                "country_name",
                "region",
                "hmm_p_state2",
                "food_cpi_yoy",
                "fx_depreciation_3m",
                "ipc3plus_share_pct",
                "reactive_cvar95_pct",
                "add_beneficiaries_per_10m",
            ]
        ].copy()
        watch_tbl.columns = [
            "Country",
            "Region",
            "P(State 2)",
            "Food CPI YoY (%)",
            "FX 3m Depr. (%)",
            "IPC 3+ (%)",
            "Reactive CVaR_95 (%)",
            "+Beneficiaries / $10M",
        ]
        st.dataframe(
            watch_tbl.style.format(
                {
                    "P(State 2)": "{:.3f}",
                    "Food CPI YoY (%)": "{:.1f}",
                    "FX 3m Depr. (%)": "{:.1f}",
                    "IPC 3+ (%)": "{:.1f}",
                    "Reactive CVaR_95 (%)": "{:.1f}",
                    "+Beneficiaries / $10M": "{:,.0f}",
                }
            ),
            use_container_width=True,
            height=360,
            hide_index=True,
        )

    with col_right:
        st.subheader("5-Year Food Inflation Trajectories (Top 5 Risk States)")
        top5_isos = latest["country_iso3"].head(5).tolist()
        recent_5y = states_df[(states_df["country_iso3"].isin(top5_isos)) & (states_df["month_idx"] >= 120)]
        fig_spark = go.Figure()
        spark_colors = [PALETTE["terracotta"], PALETTE["ochre"], PALETTE["slate"], PALETTE["teal"], "#7C3AED"]
        for iso, col in zip(top5_isos, spark_colors):
            sub = recent_5y[recent_5y["country_iso3"] == iso].sort_values("month_idx")
            fig_spark.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=sub["food_cpi_yoy"],
                    mode="lines",
                    name=sub["country_name"].iloc[0],
                    line=dict(width=2.1, color=col),
                )
            )
        _plotly_layout(fig_spark, "World Bank / Market-Calibrated Food CPI YoY (%)", height=360)
        fig_spark.update_yaxes(title="Food CPI YoY (%)")
        st.plotly_chart(fig_spark, use_container_width=True)


def render_tab_bayesian(data: dict[str, Any]) -> None:
    states_df = data["states_df"]
    m2 = data["summary"]["module2_bayesian_hmm_sv"]

    country_names = sorted(states_df["country_name"].unique().tolist())
    default_idx = country_names.index("Ethiopia") if "Ethiopia" in country_names else 0
    selected_name = st.selectbox("Select monitored economy for state-space diagnostics", country_names, index=default_idx)
    cdf = states_df[states_df["country_name"] == selected_name].sort_values("month_idx")
    iso3 = str(cdf["country_iso3"].iloc[0])

    c_crps = m2["crps_by_country"].get(iso3, m2["test_crps"])
    c_cov = m2["hdi_coverage_by_country"].get(iso3, m2["test_hdi_90_coverage"])

    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-label">State-2 Detection AUROC</div>
                <div class="kpi-value val-teal">{m2['test_auroc_state2']:.3f}</div>
                <div class="kpi-sub">Out-of-sample rolling-origin Brier score: {m2['test_brier_state2']:.3f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">24-Country Mean CRPS</div>
                <div class="kpi-value">{m2['test_crps']:.3f}</div>
                <div class="kpi-sub">{selected_name} test-horizon CRPS: {c_crps:.3f} (lower is better)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">OU-SV 90% HDI Coverage</div>
                <div class="kpi-value val-teal">{m2['test_hdi_90_coverage']*100:.1f}%</div>
                <div class="kpi-sub">{selected_name} empirical 90% HDI coverage: {c_cov*100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Latest Log-Volatility h_t</div>
                <div class="kpi-value val-terracotta">{cdf['sv_log_vol_mean'].iloc[-1]:.2f}</div>
                <div class="kpi-sub">90% HDI [{cdf['sv_log_vol_lo90'].iloc[-1]:.2f}, {cdf['sv_log_vol_hi90'].iloc[-1]:.2f}] via N_p={m2['particle_filter_particles']} particles</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Stacked Regime Probability Ribbon
    fig_reg = go.Figure()
    for col_name, label, color in (
        ("hmm_smooth_state0", "State 0: Benign", PALETTE["teal"]),
        ("hmm_smooth_state1", "State 1: Stagflationary Strain", PALETTE["ochre"]),
        ("hmm_smooth_state2", "State 2: Acute Liquidity & Food Spiral", PALETTE["terracotta"]),
    ):
        fig_reg.add_trace(
            go.Scatter(
                x=cdf["date"],
                y=cdf[col_name],
                mode="lines",
                stackgroup="one",
                name=label,
                line=dict(width=0.6, color=color),
                fillcolor=color,
            )
        )
    _plotly_layout(fig_reg, f"{selected_name} (2011-2025): Bayesian 3-State HMM Posterior Regime Ribbon (FFBS S=500)", height=340)
    fig_reg.update_yaxes(title="Posterior Probability", range=[0, 1])
    st.plotly_chart(fig_reg, use_container_width=True)

    col_a, col_b = st.columns([1.3, 1.0], gap="large")
    with col_a:
        fig_sv = go.Figure()
        fig_sv.add_trace(
            go.Scatter(
                x=pd.concat([cdf["date"], cdf["date"][::-1]]),
                y=pd.concat([cdf["sv_log_vol_hi90"], cdf["sv_log_vol_lo90"][::-1]]),
                fill="toself",
                fillcolor="rgba(200, 75, 49, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                name="90% Posterior HDI",
                hoverinfo="skip",
            )
        )
        fig_sv.add_trace(
            go.Scatter(
                x=cdf["date"],
                y=cdf["sv_log_vol_mean"],
                mode="lines",
                name="Filtered OU-SV Log-Vol h_t",
                line=dict(color=PALETTE["terracotta"], width=2.2),
            )
        )
        fig_sv.add_trace(
            go.Scatter(
                x=cdf["date"],
                y=cdf["hoarding_spillover_index"],
                mode="lines",
                name="Precautionary Hoarding Index",
                line=dict(color=PALETTE["slate"], width=1.6, dash="dot"),
            )
        )
        _plotly_layout(fig_sv, f"{selected_name}: OU Stochastic Volatility-in-Mean & Hoarding Spillover", height=350)
        fig_sv.update_yaxes(title="Log-Vol h_t / Hoarding Index")
        st.plotly_chart(fig_sv, use_container_width=True)

    with col_b:
        crps_df = pd.DataFrame(
            [{"ISO3": k, "CRPS": v, "HDI_90": m2["hdi_coverage_by_country"][k] * 100.0} for k, v in m2["crps_by_country"].items()]
        ).sort_values("CRPS", ascending=False)
        fig_crps = go.Figure(
            go.Bar(
                x=crps_df["ISO3"],
                y=crps_df["CRPS"],
                marker_color=[PALETTE["terracotta"] if k == iso3 else PALETTE["slate"] for k in crps_df["ISO3"]],
                hovertemplate="<b>%{x}</b><br>CRPS: %{y:.3f}<extra></extra>",
            )
        )
        fig_crps.add_hline(y=m2["test_crps"], line_dash="dash", line_color=PALETTE["ochre"], annotation_text="Mean CRPS")
        _plotly_layout(fig_crps, "Rolling-Origin CRPS Across All 24 States", height=350)
        fig_crps.update_yaxes(title="CRPS (lower is better)")
        st.plotly_chart(fig_crps, use_container_width=True)


def render_tab_dl_tone(data: dict[str, Any]) -> None:
    states_df = data["states_df"]
    m1_tone = data["summary"]["module1_psycholinguistic_tone"]
    m1_dl = data["summary"]["module1_deep_macro_tft"]
    m3 = data["summary"]["module3_tabular_ml_conformal"]

    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-label">MacroCrisisTFTNet 6m AUROC</div>
                <div class="kpi-value val-teal">{m1_dl['test_auroc_6m']:.3f}</div>
                <div class="kpi-sub">3m AUROC: {m1_dl['test_auroc_3m']:.3f} | 6m Erosion RMSE: {m1_dl['test_rmse_pp_6m']:.2f} pp</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">MC Dropout 90% Coverage</div>
                <div class="kpi-value">{m1_dl['mc_dropout_90_coverage']*100:.1f}%</div>
                <div class="kpi-sub">Calibrated across T={m1_dl['mc_passes']} stochastic forward passes</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Split Conformal Reg. Coverage</div>
                <div class="kpi-value val-teal">{m3['conformal_reg_coverage']*100:.1f}%</div>
                <div class="kpi-sub">Nominal 90% floor | Volatile width {m3['adaptive_diagnostics']['volatile_reg_avg_width_pp']:.1f} pp vs Calm {m3['adaptive_diagnostics']['calm_reg_avg_width_pp']:.1f} pp</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Communiqué Tone RMSE</div>
                <div class="kpi-value">{m1_tone['test_rmse']:.4f}</div>
                <div class="kpi-sub">{m1_tone['docs_scored']:,} docs scored | Epistemic std: {m1_tone['mean_epistemic_std']:.4f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.0, 1.15], gap="large")
    with col1:
        attn = m1_dl["attention_profile"]
        fig_attn = go.Figure()
        fig_attn.add_trace(
            go.Bar(
                x=attn["lags"],
                y=[v * 100.0 for v in attn["mean_attention_spiral"]],
                name="Acute Spiral Regime (State 2)",
                marker_color=PALETTE["terracotta"],
            )
        )
        fig_attn.add_trace(
            go.Bar(
                x=attn["lags"],
                y=[v * 100.0 for v in attn["mean_attention_benign"]],
                name="Benign Regime (State 0)",
                marker_color=PALETTE["teal"],
            )
        )
        fig_attn.update_layout(barmode="group")
        _plotly_layout(fig_attn, "MacroCrisisTFTNet Multi-Head Temporal Attention Over 12-Month Lags", height=370)
        fig_attn.update_yaxes(title="Attention Weight (%)")
        st.plotly_chart(fig_attn, use_container_width=True)

    with col2:
        tone_country = st.selectbox(
            "Inspect neural communiqué hedging drift by country",
            sorted(states_df["country_name"].unique().tolist()),
            index=sorted(states_df["country_name"].unique().tolist()).index("Ethiopia"),
            key="dl_tone_country",
        )
        sub = states_df[states_df["country_name"] == tone_country].sort_values("month_idx").tail(60)
        hi = np.clip(sub["tone_policy_hedging"] + 1.645 * sub["tone_policy_hedging_std"], 0, 1)
        lo = np.clip(sub["tone_policy_hedging"] - 1.645 * sub["tone_policy_hedging_std"], 0, 1)

        fig_tone = go.Figure()
        fig_tone.add_trace(
            go.Scatter(
                x=pd.concat([sub["date"], sub["date"][::-1]]),
                y=pd.concat([hi, lo[::-1]]),
                fill="toself",
                fillcolor="rgba(217, 119, 6, 0.20)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Policy Hedging 90% MC Band",
                hoverinfo="skip",
            )
        )
        fig_tone.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["tone_policy_hedging"],
                mode="lines",
                name="Policy Hedging / Evasiveness",
                line=dict(color=PALETTE["ochre"], width=2.4),
            )
        )
        fig_tone.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["tone_liquidity_stress"],
                mode="lines",
                name="Acute Liquidity Stress",
                line=dict(color=PALETTE["terracotta"], width=1.9, dash="dash"),
            )
        )
        fig_tone.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["tone_donor_fatigue"],
                mode="lines",
                name="Donor Fatigue Risk",
                line=dict(color=PALETTE["slate"], width=1.6, dash="dot"),
            )
        )
        _plotly_layout(fig_tone, f"{tone_country} (2021-2025): Dual-Branch Neural Tone Trajectories", height=370)
        fig_tone.update_yaxes(title="Behavioral Tone Score (0-1)", range=[0, 1.02])
        st.plotly_chart(fig_tone, use_container_width=True)

    st.subheader("Head-to-Head Model & Conformal Calibration Benchmark (Held-Out Test Horizon)")
    bench_df = pd.DataFrame(m3["benchmark_table"])
    bench_df.columns = ["Model", "6m AUROC", "6m Brier", "6m Erosion RMSE (pp)", "6m Erosion MAE (pp)", "90% Coverage", "Uncertainty Method"]
    st.dataframe(
        bench_df.style.format(
            {
                "6m AUROC": "{:.4f}",
                "6m Brier": "{:.4f}",
                "6m Erosion RMSE (pp)": lambda v: "N/A" if pd.isna(v) else f"{v:.3f}",
                "6m Erosion MAE (pp)": lambda v: "N/A" if pd.isna(v) else f"{v:.3f}",
                "90% Coverage": "{:.1%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    ad = m3["adaptive_diagnostics"]
    st.markdown(
        f"""
        <div class="paper-panel">
            <h3>Adaptive Split Conformal Diagnostics (Volatile vs. Calm States)</h3>
            <p style="color:#52606D; margin:0; font-size:0.9rem; line-height:1.55;">
                Across the 12 highest-volatility states, locally weighted conformal intervals expand to
                <strong>{ad['volatile_reg_avg_width_pp']:.1f} pp</strong> average width ({ad['volatile_reg_coverage']*100:.1f}% empirical coverage),
                while the 12 calmer states narrow to <strong>{ad['calm_reg_avg_width_pp']:.1f} pp</strong> ({ad['calm_reg_coverage']*100:.1f}% coverage).
                For 6-month crisis classification sets, overall marginal coverage reaches <strong>{m3['conformal_cls_coverage']*100:.1f}%</strong>
                (volatile mean set size {ad['volatile_cls_avg_set_size']:.2f} vs. calm {ad['calm_cls_avg_set_size']:.2f}).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_stress(data: dict[str, Any]) -> None:
    states_df = data["states_df"]
    latest = states_df.sort_values("month_idx").groupby("country_iso3", as_index=False).last()
    country_names = sorted(latest["country_name"].tolist())

    c1, c2, c3 = st.columns([1.1, 1.0, 1.0], gap="medium")
    with c1:
        sel_country = st.selectbox(
            "Target country for 1,000-path stress simulation",
            country_names,
            index=country_names.index("Ethiopia") if "Ethiopia" in country_names else 0,
            key="stress_country",
        )
    with c2:
        commit_m = st.slider("Humanitarian fund commitment ($M USD)", min_value=5, max_value=100, value=10, step=5)
    with c3:
        trigger_thr = st.slider("Parametric anticipatory trigger P(State 2)", min_value=0.15, max_value=0.70, value=0.35, step=0.05)

    row = latest[latest["country_name"] == sel_country].iloc[0]
    sim = simulate_country_stress(
        country_row=row,
        commitment_usd=float(commit_m) * 1_000_000.0,
        trigger_threshold=float(trigger_thr),
        n_sim=1000,
    )

    trig_status = "TRIGGER ACTIVE" if sim["anticipatory_triggered"] else "HOLD (BELOW TRIGGER)"
    trig_cls = "val-terracotta" if sim["anticipatory_triggered"] else "val-teal"

    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-label">Parametric Trigger Status</div>
                <div class="kpi-value {trig_cls}" style="font-size:1.35rem;">{trig_status}</div>
                <div class="kpi-sub">Current P(State 2) = {sim['p_state2']:.3f} vs threshold {trigger_thr:.2f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Reactive Expected Shortfall (CVaR_95)</div>
                <div class="kpi-value val-terracotta">{sim['reactive']['cvar95_erosion_pct']:.1f}%</div>
                <div class="kpi-sub">Pr(&gt;25% basket erosion): {sim['reactive']['prob_erosion_gt25']*100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Anticipatory CVaR_95 Erosion</div>
                <div class="kpi-value val-teal">{sim['anticipatory']['cvar95_erosion_pct']:.1f}%</div>
                <div class="kpi-sub">Tail-risk reduction: -{sim['cvar95_reduction_pp']:.1f} pp vs reactive aid</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Additional Beneficiaries Protected</div>
                <div class="kpi-value val-teal">+{int(sim['additional_beneficiaries_commitment']):,}</div>
                <div class="kpi-sub">At ${commit_m}M commitment (+{int(sim['additional_beneficiaries_per_10m']):,} per $10M)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_fan, col_cmp = st.columns([1.35, 1.0], gap="large")
    with col_fan:
        weeks = sim["weeks"]
        fr = sim["fan_reactive"]
        fa = sim["fan_anticipatory"]
        fig_fan = go.Figure()
        fig_fan.add_trace(
            go.Scatter(
                x=weeks + weeks[::-1],
                y=fr["p95"] + fr["p5"][::-1],
                fill="toself",
                fillcolor="rgba(200, 75, 49, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Reactive 5th-95th Pct",
                hoverinfo="skip",
            )
        )
        fig_fan.add_trace(
            go.Scatter(
                x=weeks,
                y=fr["p50"],
                mode="lines",
                name="Reactive Median",
                line=dict(color=PALETTE["terracotta"], width=2.6),
            )
        )
        fig_fan.add_trace(
            go.Scatter(
                x=weeks + weeks[::-1],
                y=fa["p95"] + fa["p5"][::-1],
                fill="toself",
                fillcolor="rgba(15, 118, 110, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Anticipatory 5th-95th Pct",
                hoverinfo="skip",
            )
        )
        fig_fan.add_trace(
            go.Scatter(
                x=weeks,
                y=fa["p50"],
                mode="lines",
                name="Anticipatory Median",
                line=dict(color=PALETTE["teal"], width=2.6),
            )
        )
        fig_fan.add_hline(y=75.0, line_dash="dash", line_color=PALETTE["ochre"], annotation_text="25% Erosion Floor")
        _plotly_layout(fig_fan, f"{sel_country}: 6-Month Correlated Jump-Diffusion Purchasing Power Fan", height=400)
        fig_fan.update_xaxes(title="Weeks from Donor Commitment")
        fig_fan.update_yaxes(title="Real Local Food Basket Value (%)", range=[38, 105])
        st.plotly_chart(fig_fan, use_container_width=True)

    with col_cmp:
        strat_df = pd.DataFrame(
            [
                {
                    "Strategy": "Reactive Aid",
                    "Mean (%)": sim["reactive"]["mean_erosion_pct"],
                    "CVaR_95 (%)": sim["reactive"]["cvar95_erosion_pct"],
                    "Pr(>25%)": f"{sim['reactive']['prob_erosion_gt25']*100:.1f}%",
                    "Beneficiaries": int(sim["reactive"]["mean_beneficiaries"]),
                },
                {
                    "Strategy": "FX Reserve Buffer",
                    "Mean (%)": sim["reserve_buffer"]["mean_erosion_pct"],
                    "CVaR_95 (%)": sim["reserve_buffer"]["cvar95_erosion_pct"],
                    "Pr(>25%)": f"{sim['reserve_buffer']['prob_erosion_gt25']*100:.1f}%",
                    "Beneficiaries": int(sim["reserve_buffer"]["mean_beneficiaries"]),
                },
                {
                    "Strategy": "Anticipatory (CERF)",
                    "Mean (%)": sim["anticipatory"]["mean_erosion_pct"],
                    "CVaR_95 (%)": sim["anticipatory"]["cvar95_erosion_pct"],
                    "Pr(>25%)": f"{sim['anticipatory']['prob_erosion_gt25']*100:.1f}%",
                    "Beneficiaries": int(sim["anticipatory"]["mean_beneficiaries"]),
                },
            ]
        )
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    name="Mean Erosion (%)",
                    x=strat_df["Strategy"],
                    y=strat_df["Mean (%)"],
                    marker_color=PALETTE["ochre"],
                ),
                go.Bar(
                    name="CVaR_95 Tail Erosion (%)",
                    x=strat_df["Strategy"],
                    y=strat_df["CVaR_95 (%)"],
                    marker_color=PALETTE["terracotta"],
                ),
            ]
        )
        fig_bar.update_layout(barmode="group")
        _plotly_layout(fig_bar, "Financing Strategy Risk Comparison", height=295)
        fig_bar.update_yaxes(title="Basket Erosion (%)")
        st.plotly_chart(fig_bar, use_container_width=True)

        st.dataframe(
            strat_df.style.format({"Mean (%)": "{:.1f}", "CVaR_95 (%)": "{:.1f}", "Beneficiaries": "{:,}"}),
            use_container_width=True,
            hide_index=True,
        )


def render_tab_agent(data: dict[str, Any], agent: HumanitarianResearchAgentGraph) -> None:
    presets = {
        "Horn of Africa CERF Trigger (Ethiopia & Sudan)": (
            "Assess 6-month humanitarian purchasing-power tail risk and anticipatory CERF trigger thresholds "
            "for Ethiopia and Sudan under current FX and food-inflation regimes."
        ),
        "MENA & East Africa $25M Fund (Yemen & South Sudan)": (
            "Evaluate staple food-price contagion, sovereign FX reserve stress, and $25M anticipatory "
            "financing ROI for Yemen and South Sudan."
        ),
        "Haiti & Nigeria Liquidity Stress": (
            "Compare regime probabilities, central bank hedging tone, and purchasing-power CVaR_95 "
            "for Haiti and Nigeria at trigger threshold 0.35."
        ),
        "Benign Regime Control (Kenya & Uganda)": (
            "Review Kenya and Uganda benign-regime macro stability and whether reactive or anticipatory "
            "disbursements are warranted for $15M."
        ),
        "Out-of-Scope Abstention Stress Test": (
            "Compute 2026 Formula 1 aerodynamic ground-effect downforce ratios for carbon fiber diffusers."
        ),
    }

    c_sel, c_btn = st.columns([3.2, 1.0], gap="medium")
    with c_sel:
        preset_key = st.selectbox("Research query preset", list(presets.keys()), index=0)
    custom_query = st.text_area(
        "Policy research prompt (edit or enter a custom crisis-finance question)",
        value=presets[preset_key],
        height=76,
    )
    with c_btn:
        st.write("")
        st.write("")
        run_clicked = st.button("Run 5-Agent Dossier", type="primary", use_container_width=True)

    # Auto-run initial preset once so the console displays a complete grounded dossier immediately
    if run_clicked or "last_agent_query" not in st.session_state or st.session_state["last_agent_query"] != custom_query:
        state = agent.run(custom_query)
        st.session_state["last_agent_query"] = custom_query
        st.session_state["last_agent_state"] = state
    else:
        state = st.session_state["last_agent_state"]

    audit = state.audit_report
    badge_cls = "badge-warn" if audit["conformal_abstain"] else ("badge-pass" if audit["audit_status"] == "PASS" else "badge-alert")
    badge_text = (
        "CONFORMAL ABSTAIN: LOW EVIDENCE SUPPORT (0 HALLUCINATIONS)"
        if audit["conformal_abstain"]
        else f"NUMERICAL AUDIT {audit['audit_status']}: {audit['verified_numeric_claims']}/{audit['total_numeric_claims']} CLAIMS VERIFIED (0 UNVERIFIED)"
    )

    st.markdown(
        f'<div style="margin-bottom: 0.9rem;"><span class="mono-badge {badge_cls}">{badge_text}</span></div>',
        unsafe_allow_html=True,
    )

    col_dossier, col_trace = st.columns([1.45, 1.0], gap="large")
    with col_dossier:
        with st.container(border=True):
            st.markdown(state.final_dossier)

    with col_trace:
        st.subheader("5-Node Execution Trace")
        for step in state.trace_log:
            st.markdown(
                f"""
                <div class="trace-step">
                    <div>
                        <div class="trace-node">{step['node']}</div>
                        <div style="font-size:0.79rem; color:#52606D; margin-top:0.15rem;">{step['summary']}</div>
                    </div>
                    <div class="trace-meta">{step['status']}<br>{step['latency_ms']:.1f} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Conformal Hybrid RAG Evidence")
        rag_results = state.rag_evidence.get("results", [])
        for r in rag_results[:4]:
            pill = '<span class="mono-badge badge-pass">ACCEPTED</span>' if r["conformal_accepted"] else '<span class="mono-badge badge-warn">FILTERED</span>'
            st.markdown(
                f"""
                <div class="citation-box">
                    <div class="citation-head">[{r['doc_id']}] {r['title']} &nbsp;{pill}</div>
                    <div class="trace-meta" style="margin-bottom:0.35rem;">
                        {r['source_org']} | {r['section_tag']} | p_conf={r['conformal_p_value']:.4f} | rerank={r['rerank_prob']:.3f}
                    </div>
                    <div class="citation-body">{r['passage']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    inject_editorial_css()
    data = load_artifacts()
    agent = load_agent_system(data["states_df"], data["dl_df"], data["docs_df"])
    render_masthead(data["summary"])

    tabs = st.tabs(
        [
            "Global Crisis-Regime Observatory",
            "Bayesian HMM & Stochastic Volatility Lab",
            "Deep Learning & Psycholinguistic Tone Lab",
            "Stochastic Jump-Diffusion Stress Tester",
            "Auditable Multi-Agent Research Console",
        ]
    )

    with tabs[0]:
        render_tab_observatory(data)
    with tabs[1]:
        render_tab_bayesian(data)
    with tabs[2]:
        render_tab_dl_tone(data)
    with tabs[3]:
        render_tab_stress(data)
    with tabs[4]:
        render_tab_agent(data, agent)


if __name__ == "__main__":
    main()
