# Ethics, bias, and humanitarian governance

Automated forecasting and AI research assistants carry concrete operational stakes in sovereign crisis finance and humanitarian resource allocation. A false negative delays life-saving cash or food transfers during a hyperinflation spiral; a false positive diverts limited pooled funds away from higher-need emergencies or adds to sovereign market anxiety.

## 1. Sovereign rating bias and institutional framing

Official sovereign ratings, IMF debt-sustainability classifications, and central bank communiqués reflect institutional reporting capacity as much as underlying economic stress. Countries with smaller statistical offices or non-English reporting traditions face systematic coverage gaps.

Central bank communication conventions also differ across monetary unions (for example, BCEAO and BEAC franc-zone communiqués compared with independent floating-rate central banks in Ethiopia, Nigeria, or Malawi). `DualBranchToneEncoder` pairs lexical signals with country-level macroeconomic metadata and outputs epistemic uncertainty (`std_mc`) via Monte Carlo Dropout so analysts can see when linguistic evidence is sparse or ambiguous.

Regime labels (`State 0`, `State 1`, `State 2`) describe observable macro-humanitarian purchasing-power dynamics. Output dossiers frame stress metrics around humanitarian beneficiary protection and food-basket purchasing power, avoiding creditworthiness judgments.

## 2. Data-lag equity in fragile and conflict-affected states

Fragile states experience the longest statistical publication lags precisely when inflation and food insecurity accelerate fastest. National statistical offices in conflict-affected zones such as Sudan, South Sudan, Yemen, and Somalia often suspend sub-national price surveys or publish delayed headline indices that miss parallel-market exchange rates.

To avoid false precision in data-sparse states, both the locally weighted Split Conformal regressor and the OU-SV Particle Filter widen uncertainty intervals automatically where volatility and reporting noise are high. The empirical coverage gap between volatile and calm states is audited directly in `data/processed/ml_benchmark_results.json`.

## 3. Epistemic humility and anti-hallucination safeguards

Standard LLM chatbots pose two operational risks to humanitarian researchers: fabricating financial statistics (such as FX reserve months or CVaR percentages) and answering out-of-scope policy questions with confident prose.

When a researcher asks a question outside the monitored corpus or without sufficient documentary support, `ConformalHybridRAG` triggers `abstain_or_expand = True` and halts synthesis. For in-domain queries, Node 5 (`Numerical Grounding & Citation Auditor`) checks every numeric token and every `[DOC-XXXX]` reference in the emitted dossier against the deterministic tool-execution ledger. Any ungrounded numeric claim causes an audit failure and deterministic repair.

## 4. Human-in-the-loop governance for anticipatory financing

Parametric anticipatory thresholds (such as UN OCHA CERF or Start Ready allocations when $P(\text{State 2}) > 0.35$) act as decision-support alerts for human coordinators. Before any fund release, country teams, WFP VAM market monitors, and national Red Cross or Red Crescent societies must verify local supply-chain access, security constraints, and cash-market liquidity.

Every agent execution logs its planner configuration, Bayesian posterior probabilities, Monte Carlo parameters, conformal p-values, and numerical audit outcome so donor boards and independent evaluators can inspect why a trigger fired or held. All inputs stay at the sovereign macro, market-bulletin, and aggregate humanitarian-appeal level; no personally identifiable beneficiary records or household survey identifiers are ingested or stored.
