# Methodology and mathematical derivations

## 1. Behavioral macro-psychology and data generation (`src/data_loader.py`)

We monitor $C = 24$ climate- and conflict-exposed economies across $T = 180$ monthly steps (January 2011 to December 2025, yielding $N = 4,320$ country-month observations) paired with $D = 1,200$ section-tagged documents (50 per country across Monetary Policy, Sovereign Debt & FX, Food Security & Markets, and Humanitarian Appeal Gap).

Structural baselines for consumer inflation (`FP.CPI.TOTL.ZG`), official exchange rates (`PA.NUS.FCRF`), food production (`AG.PRD.FOOD.XD`), and external debt service (`DT.TDS.DECT.EX.ZS`) come from the World Bank Open Data API v2 alongside recent humanitarian report metadata from ReliefWeb v1. Both APIs cache locally in `data/raw/` and fall back to a deterministic offline snapshot when running without network access.

Two behavioral mechanisms drive non-linear escalation. Institutional executive hedging ($H_{c,t}^{\text{exec}}$) appears in central bank and finance ministry statements 1 to 3 months before formal currency floats or debt restructurings, marked by conditional language and deferred forward guidance. Household precautionary hoarding ($B_{c,t}^{\text{hoard}}$) follows Prospect Theory loss aversion: once food-price volatility crosses an anxiety threshold, households and traders accumulate defensive staple inventories, feeding back into local food inflation through a volatility-in-mean term.

## 2. PyTorch psycholinguistic and deep temporal encoder (`src/psycholinguistic_dl.py`)

### Dual-branch tone encoder with Monte Carlo Dropout

For each document $d \in \{1, \dots, 1200\}$, we construct a text vector $x_d^{\text{text}} \in \mathbb{R}^{226}$ (220 unigram/bigram TF-IDF features plus 6 psycholinguistic lexicon densities) and a contemporaneous metadata vector $x_d^{\text{meta}} \in \mathbb{R}^{8}$ (standardized macro context plus one-hot section tags). The encoder computes gated multimodal representations:

$$h_d^{\text{text}} = \text{MLP}_{\text{text}}(x_d^{\text{text}}), \qquad h_d^{\text{meta}} = \text{MLP}_{\text{meta}}(x_d^{\text{meta}})$$

$$z_d = [h_d^{\text{text}} \;\Vert\; h_d^{\text{meta}}] \odot \sigma\big(W_g [h_d^{\text{text}} \;\Vert\; h_d^{\text{meta}}] + b_g\big)$$

$$\hat{\tau}_d = \sigma\big(\text{MLP}_{\text{head}}(z_d)\big) \in (0, 1)^4$$

The four outputs score Policy Hedging / Evasiveness, Acute Liquidity Stress, Food-Supply Contagion, and Donor Fatigue Risk. Keeping dropout ($p = 0.22$) active across $T_{\text{MC}} = 30$ stochastic forward passes approximates variational inference over network weights (Gal & Ghahramani, 2016), producing epistemic mean and variance:

$$\bar{\tau}_d = \frac{1}{T_{\text{MC}}} \sum_{m=1}^{T_{\text{MC}}} \hat{\tau}_d^{(m)}, \qquad \hat{\sigma}_{d,\text{epistemic}}^2 = \frac{1}{T_{\text{MC}}} \sum_{m=1}^{T_{\text{MC}}} \big(\hat{\tau}_d^{(m)} - \bar{\tau}_d\big)^2$$

Document scores are forward-filled causally and exponentially smoothed ($\alpha_{\text{EMA}} = 0.45$) onto the monthly panel so no future communiqué leaks backward.

### Multimodal sequence network (`MacroCrisisTFTNet`)

For each country-month $(c, t)$, `MacroCrisisTFTNet` reads a 12-month window $X_{c, t-11:t} \in \mathbb{R}^{12 \times 11}$ combining 7 macro-climate-conflict covariates with the 4 neural tone series. A Gated Residual Network (GRN) projects inputs into $d_{\text{model}} = 32$:

$$\text{GRN}(u) = \text{LayerNorm}\Big(u + \text{Dropout}\big(W_2\,\text{ELU}(W_1 u + b_1)\big) \odot \sigma(W_g h + b_g)\Big)$$

A bidirectional GRU tracks local momentum, followed by 4-head temporal self-attention extracting lag weights $\alpha_{t, t-k}$ across $k \in \{0, \dots, 11\}$. The network jointly optimizes binary cross-entropy for 3-month and 6-month IPC Phase 3+ surge probabilities and Smooth L1 loss for 3-month and 6-month purchasing-power erosion (%). Epistemic spread from $T_{\text{MC}} = 30$ passes is calibrated on months 126 to 149 so 90% credible intervals hold empirically on the held-out test window (months 150 to 173).

## 3. Bayesian 3-state HMM and Ornstein-Uhlenbeck stochastic volatility (`src/bayesian_hmm_sv.py`)

### Exact Forward-Filtering Backward-Sampling (FFBS)

Let $s_{c,t} \in \{0, 1, 2\}$ denote the latent macro-humanitarian regime for country $c$ in month $t$: State 0 is Benign / Mean-Reverting, State 1 is Stagflationary / Terms-of-Trade Strain, and State 2 is Acute Liquidity & Food-Price Spiral.

Given the 4-dimensional observation vector $y_{c,t} = [z_{\text{food}}, z_{\text{fx}}, z_{\text{hoard}}, z_{\text{hedge}}]^\top$, transitions follow a first-order Markov chain with conjugate Dirichlet prior $\Pi_{k,\cdot} \sim \text{Dirichlet}(\alpha_{k,\cdot})$ and diagonal Normal-Inverse-Gamma emission priors $(\mu_{k,j}, \sigma_{k,j}^2)$. At each Gibbs iteration, a vectorized forward recursion computes exact filtered probabilities $\alpha_{c,t}(k) = P(s_{c,t} = k \mid y_{c,1:t}, \theta)$ across all 24 countries simultaneously; backward sampling draws complete latent paths $s_{c,1:T}^{(g)}$ from $P(s_{c,t} \mid s_{c,t+1}^{(g)}, y_{c,1:t}, \theta) \propto \alpha_{c,t}(k)\,\Pi_{k, s_{c,t+1}^{(g)}}$; and conjugate updates draw new transition rows and emission parameters under an ordering constraint on mean stress, retaining $S = 500$ post-burn-in trajectories.

### Ornstein-Uhlenbeck stochastic volatility-in-mean (OU-SV)

Conditional on strictly causal filtered regime probabilities $\bar{\alpha}_{c,t}$, composite food-inflation and hoarding innovations $r_{c,t}$ evolve under an OU log-volatility process with volatility-in-mean feedback ($\gamma > 0$):

$$h_{c,t} = \mu_h(s_{c,t}) + \phi_h\big(h_{c,t-1} - \mu_h(s_{c,t})\big) + \sigma_\eta \eta_{c,t}, \qquad \eta_{c,t} \sim \mathcal{N}(0, 1)$$

$$r_{c,t} = \alpha(s_{c,t}) + \gamma \exp(h_{c,t}/2) + \exp(h_{c,t}/2)\varepsilon_{c,t}, \qquad \varepsilon_{c,t} \sim \mathcal{N}(0, 1)$$

A Bootstrap Particle Filter ($N_p = 400$ particles) approximates $p(h_{c,t} \mid r_{c,1:t})$, applying systematic resampling whenever effective sample size $\text{ESS} = (\sum_i w_i^2)^{-1} < N_p / 2$. Rolling-origin forecast quality is scored via the sample-based Continuous Ranked Probability Score (CRPS):

$$\text{CRPS}(F, y) = \mathbb{E}_F|X - y| - \frac{1}{2}\mathbb{E}_F|X - X'|$$

## 4. Tabular ML ensemble and Split Conformal prediction (`src/tabular_ml_benchmark.py`)

We train `LightGBM` and scikit-learn `HistGradientBoosting` models on 34 strictly causal engineered features (rolling means, standard deviations, 3-month momentum, hedging-by-reserve interaction, and filtered HMM/OU-SV states) using the same chronological split (Train: months 11 to 125; Calibration: months 126 to 149; Test: months 150 to 173).

### Locally weighted split conformal regression

To adapt interval widths across volatile and calm countries, we scale absolute residuals on the calibration set $\mathcal{D}_{\text{cal}}$ by an OU-SV difficulty proxy $\hat{\sigma}_i = 0.55 + \exp(0.45\,\hat{h}_i)$:

$$R_i = \frac{|y_i - \hat{y}_i|}{\hat{\sigma}_i}, \qquad \hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{R_i\}_{i \in \mathcal{D}_{\text{cal}}};\; \frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil}{n_{\text{cal}}}\right)$$

For any test point $x_{n+1}$, the prediction interval $[\hat{y}_{n+1} - \hat{q}_{1-\alpha}\hat{\sigma}_{n+1},\; \hat{y}_{n+1} + \hat{q}_{1-\alpha}\hat{\sigma}_{n+1}]$ maintains finite-sample marginal coverage $\ge 1 - \alpha = 0.90$ under exchangeability while widening during high-volatility regimes.

### Split conformal classification sets

For 6-month crisis escalation $y \in \{0, 1\}$, we compute nonconformity scores $s_i = 1 - \hat{p}(y_i \mid x_i)$ on $\mathcal{D}_{\text{cal}}$ and form prediction sets $\mathcal{C}(x) = \{c \in \{0, 1\} : 1 - \hat{p}(c \mid x) \le \hat{q}_{1-\alpha}^{\text{cls}}\}$. Ambiguous high-volatility country-months emit two-label sets $\{0, 1\}$ to flag manual analyst review.

## 5. Correlated Merton Jump-Diffusion stress engine (`src/stochastic_stress_engine.py`)

Over a 26-week ($H = 6$-month, $\Delta t = 1/52$) horizon, we simulate $N_{\text{sim}} = 1,000$ joint trajectories of local food basket prices $P_t$ and FX pass-through wedge $S_t$, conditioned on weekly Markov regime transitions $s_t \in \{0, 1, 2\}$:

$$\frac{dP_t}{P_t} = \mu_{\text{food}}(s_t)\,dt + \sigma_{\text{food}}(s_t)\,dW_t^{(1)} + (J_{\text{food}} - 1)\,dN_t$$

$$\frac{dS_t}{S_t} = \mu_{\text{fx}}(s_t)\,dt + \sigma_{\text{fx}}(s_t)\,dW_t^{(2)} + (J_{\text{fx}} - 1)\,dN_t$$

Brownian increments share a regime-conditioned Gaussian copula correlation $\text{Corr}(dW_t^{(1)}, dW_t^{(2)}) = \rho(s_t) \in \{0.28, 0.56, 0.82\}$, while compound Poisson jump arrivals $N_t \sim \text{Poisson}(\lambda(s_t)\,\Delta t)$ represent sudden devaluations or conflict trade blockades. Real humanitarian purchasing power is tracked under Reactive Disbursement, a Static Currency Reserve Buffer, and Parametric Anticipatory Financing triggered when $P(s_t = 2) > \tau$. Tail risk is measured via Expected Shortfall:

$$\text{CVaR}_{95}(E) = \mathbb{E}\big[E \mid E \ge \text{VaR}_{95}(E)\big]$$

where $E = (1 - \text{PP}_{\text{terminal}}) \times 100\%$ is basket purchasing-power erosion.

## 6. Section-aware conformal hybrid RAG and auditable multi-agent graph (`src/conformal_hybrid_rag.py`, `src/research_agent_graph.py`)

Each of the 1,200 documents is split into two section-aware semantic chunks (2,400 indexed chunks). Retrieval combines exact Okapi BM25 ($k_1 = 1.5, b = 0.75$) with dense cosine similarity over L2-normalized 96-dimensional `TruncatedSVD` projections of unigram/bigram TF-IDF vectors, merged via Reciprocal Rank Fusion $\text{RRF}(d) = (60 + r_{\text{BM25}}(d))^{-1} + (60 + r_{\text{Dense}}(d))^{-1}$. A PyTorch MLP reranker scores 7 query-chunk features (lexical score, dense cosine, RRF, token overlap, country match, regime alignment, and section match) with temperature scaling ($T = 1.4$).

Split Conformal retrieval calibration computes a calibrated p-value for each candidate chunk using held-out in-domain and out-of-domain queries:

$$p_{\text{conf}}(q, c) = \frac{1 + |\{i \in \mathcal{D}_{\text{cal}} : s_i \ge 1 - \hat{p}_{\text{rel}}(q, c)\}|}{|\mathcal{D}_{\text{cal}}| + 1}$$

If zero chunks satisfy $p_{\text{conf}} > \alpha$ and the raw lexical/semantic support floor, the retriever sets `abstain_or_expand = True` and blocks downstream policy claims.

The 5-node stateful agent graph (`Planner -> Regime/DL Tools -> Stress-Test Tool -> Conformal RAG -> Numerical Grounding Auditor`) audits every number and `[DOC-XXXX]` citation in the synthesized dossier against the exact tool-output ledger before release, permitting zero unverified numeric claims.
