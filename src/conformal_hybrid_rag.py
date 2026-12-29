"""Module 5: Section-Aware Conformal Hybrid RAG (BM25 + Dense SVD + RRF + Neural Reranker + Split Conformal)."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from src import PROCESSED_DIR, RANDOM_SEED, ensure_directories
from src.data_loader import COUNTRIES, SECTION_TAGS


def _split_into_section_chunks(docs_df: pd.DataFrame) -> pd.DataFrame:
    """Create section-aware semantic chunks across all 1,200 documents (2 chunks per doc)."""
    chunks: list[dict[str, Any]] = []
    chunk_id = 1
    for _, row in docs_df.iterrows():
        text = str(row["text"])
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        mid = max(1, len(sentences) // 2)
        part_a = " ".join(sentences[:mid])
        part_b = " ".join(sentences[mid:]) if len(sentences) > mid else text

        for sub_idx, (sub_label, body) in enumerate(
            (("Narrative & Policy Signal", part_a), ("Macro Telemetry & Market Impact", part_b))
        ):
            chunks.append(
                {
                    "chunk_id": f"CHK-{chunk_id:05d}",
                    "doc_id": str(row["doc_id"]),
                    "country_iso3": str(row["country_iso3"]),
                    "country_name": str(row["country_name"]),
                    "region": str(row["region"]),
                    "date": str(row["date"]),
                    "month_idx": int(row["month_idx"]),
                    "doc_type": str(row["doc_type"]),
                    "section_tag": str(row["section_tag"]),
                    "sub_section": sub_label,
                    "source_org": str(row["source_org"]),
                    "title": str(row["title"]),
                    "active_regime": int(row["active_regime"]),
                    "pred_policy_hedging": float(row.get("pred_policy_hedging", row.get("policy_hedging_label", 0.5))),
                    "pred_liquidity_stress": float(row.get("pred_liquidity_stress", row.get("liquidity_stress_label", 0.5))),
                    "chunk_text": f"[{row['country_name']} | {row['section_tag']} | {sub_label}] {row['title']}. {body}",
                    "raw_passage": body,
                    "sub_idx": sub_idx,
                }
            )
            chunk_id += 1
    return pd.DataFrame(chunks)


class CrossFeatureReranker(nn.Module):
    """Lightweight PyTorch cross-feature reranker fusing lexical, dense, and regime signals."""

    def __init__(self, n_features: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 12),
            nn.GELU(),
            nn.Linear(12, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConformalHybridRAG:
    """Section-Aware BM25 + Dense SVD/Cosine + RRF + Neural Reranker + Split Conformal Filter."""

    def __init__(self, alpha: float = 0.10, svd_dim: int = 96) -> None:
        self.alpha = alpha
        self.svd_dim = svd_dim
        self.chunks_df: pd.DataFrame = pd.DataFrame()
        self.bm25_vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-zA-Z0-9\-]{2,}\b", stop_words="english")
        self.bm25_tf: sparse.csr_matrix | None = None
        self.bm25_idf: np.ndarray = np.array([])
        self.doc_len: np.ndarray = np.array([])
        self.avg_doc_len: float = 1.0

        self.tfidf_vec = TfidfVectorizer(max_features=3200, ngram_range=(1, 2), stop_words="english")
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=RANDOM_SEED)
        self.dense_matrix: np.ndarray = np.array([])

        self.reranker = CrossFeatureReranker(n_features=7)
        self.cal_nonconf_scores: np.ndarray = np.array([])
        self.conformal_quantile: float = 0.5
        self.min_support_floor: float = 0.48
        self.eval_metrics: dict[str, Any] = {}

    def fit(self, scored_docs_df: pd.DataFrame, run_test_eval: bool = True) -> dict[str, Any]:
        """Build BM25 + Dense SVD index, train cross-feature reranker, and run Split Conformal calibration."""
        np.random.seed(RANDOM_SEED)
        torch.manual_seed(RANDOM_SEED)
        ensure_directories()

        self.chunks_df = _split_into_section_chunks(scored_docs_df)
        texts = self.chunks_df["chunk_text"].tolist()

        # 1. Exact Okapi BM25 index (k1=1.5, b=0.75)
        tf_mat = self.bm25_vec.fit_transform(texts).tocsr().astype(np.float32)
        n_docs = tf_mat.shape[0]
        df = np.asarray((tf_mat > 0).sum(axis=0)).ravel().astype(np.float32)
        self.bm25_idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        self.doc_len = np.asarray(tf_mat.sum(axis=1)).ravel().astype(np.float32)
        self.avg_doc_len = float(np.mean(self.doc_len)) + 1e-6
        self.bm25_tf = tf_mat

        # 2. Dense SVD / Cosine semantic embeddings
        tfidf_mat = self.tfidf_vec.fit_transform(texts)
        raw_dense = self.svd.fit_transform(tfidf_mat).astype(np.float32)
        self.dense_matrix = normalize(raw_dense, norm="l2", axis=1)

        # 3. Train Cross-Feature Neural Reranker on labeled query-chunk pairs
        self._train_reranker_and_calibrate(run_test_eval=run_test_eval)
        if run_test_eval:
            (PROCESSED_DIR / "rag_eval_metrics.json").write_text(json.dumps(self.eval_metrics, indent=2), encoding="utf-8")
        return self.eval_metrics

    def _bm25_scores(self, query: str) -> np.ndarray:
        """Compute exact Okapi BM25 scores across all indexed chunks."""
        assert self.bm25_tf is not None
        q_vec = self.bm25_vec.transform([query]).tocsr()
        q_indices = q_vec.indices
        if len(q_indices) == 0:
            return np.zeros(len(self.chunks_df), dtype=np.float32)

        k1 = 1.5
        b = 0.75
        sub_tf = self.bm25_tf[:, q_indices].toarray()  # [N, |q|]
        idf_sub = self.bm25_idf[q_indices][None, :]
        denom = sub_tf + k1 * (1.0 - b + b * (self.doc_len[:, None] / self.avg_doc_len))
        scores = np.sum(idf_sub * (sub_tf * (k1 + 1.0)) / np.maximum(denom, 1e-6), axis=1)
        return scores.astype(np.float32)

    def _dense_scores(self, query: str) -> np.ndarray:
        """Compute L2-normalized SVD semantic cosine similarity."""
        q_tfidf = self.tfidf_vec.transform([query])
        q_dense = self.svd.transform(q_tfidf).astype(np.float32)
        q_norm = np.linalg.norm(q_dense)
        if q_norm < 1e-8:
            return np.zeros(len(self.chunks_df), dtype=np.float32)
        q_dense = q_dense / q_norm
        return (self.dense_matrix @ q_dense.ravel()).astype(np.float32)

    def _infer_query_section(self, query: str) -> str | None:
        q_lower = query.lower()
        scores = {
            "Monetary Policy": sum(k in q_lower for k in ("monetary", "central bank", "hedging", "guidance", "rationing", "policy statement")),
            "Sovereign Debt & FX": sum(k in q_lower for k in ("sovereign", "debt", "reserve", "parallel-market", "devaluation", "spread")),
            "Food Security & Markets": sum(k in q_lower for k in ("staple", "hoarding", "food", "ipc", "harvest", "market", "wheat", "maize", "rice", "sorghum", "millet")),
            "Humanitarian Appeal Gap": sum(k in q_lower for k in ("appeal", "donor", "shortfall", "anticipatory", "cerf", "funding", "humanitarian response")),
        }
        best_sec, best_val = max(scores.items(), key=lambda kv: kv[1])
        return best_sec if best_val > 0 else None

    def _cross_features(
        self,
        query: str,
        candidate_idx: np.ndarray,
        bm25_all: np.ndarray,
        dense_all: np.ndarray,
        rrf_all: np.ndarray,
        country_filter: list[str] | None = None,
        target_regime: int | None = None,
        section_filter: str | None = None,
    ) -> np.ndarray:
        """Compute 7 train/test-consistent cross-features per candidate chunk."""
        q_lower = query.lower()
        q_tokens = set(re.findall(r"[a-z]{3,}", q_lower)) - {
            "the", "and", "for", "with", "under", "current", "what", "how", "are", "assess", "risk",
        }
        inferred_sec = section_filter or self._infer_query_section(query)

        bm25_c = bm25_all[candidate_idx]
        dense_c = dense_all[candidate_idx]
        rrf_c = rrf_all[candidate_idx]

        # Query-independent bounded scaling so OOD queries stay close to 0
        bm25_scaled = np.tanh(bm25_c / 12.0)
        dense_scaled = np.clip(dense_c, 0.0, 1.0)
        rrf_scaled = np.clip(rrf_c * 32.0, 0.0, 1.0)

        feats = np.zeros((len(candidate_idx), 7), dtype=np.float32)
        sub_df = self.chunks_df.iloc[candidate_idx]
        for i, (_, row) in enumerate(sub_df.iterrows()):
            c_tokens = set(re.findall(r"[a-z]{3,}", str(row["chunk_text"]).lower()))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            c_in_q = str(row["country_name"]).lower() in q_lower or bool(
                re.search(rf"\b{re.escape(str(row['country_iso3']).lower())}\b", q_lower)
            )
            c_match = 1.0 if (c_in_q or (country_filter and row["country_iso3"] in country_filter)) else 0.0
            r_align = 1.0 if (target_regime is not None and int(row["active_regime"]) == target_regime) else (
                0.5 if target_regime is None else 0.20
            )
            sec_match = 1.0 if (inferred_sec is not None and row["section_tag"] == inferred_sec) else (
                0.35 if inferred_sec is None else 0.0
            )
            feats[i] = [bm25_scaled[i], dense_scaled[i], rrf_scaled[i], overlap, c_match, r_align, sec_match]
        return feats

    def _build_benchmark_queries(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Construct deterministic train, conformal-calibration, and held-out test query suites."""
        templates = [
            ("Monetary Policy", "Assess central bank monetary policy hedging, FX rationing, and liquidity guidance in {name}."),
            ("Sovereign Debt & FX", "Analyze sovereign debt service pressure, FX reserve cover, and parallel-market premiums in {name}."),
            ("Food Security & Markets", "Evaluate staple {staple} inflation, household precautionary hoarding, and IPC Phase 3+ risk in {name}."),
            ("Humanitarian Appeal Gap", "Examine humanitarian response appeal funding shortfalls and anticipatory financing needs in {name}."),
        ]

        in_domain: list[dict[str, Any]] = []
        for idx, c in enumerate(COUNTRIES):
            for s_idx, (sec, tmpl) in enumerate(templates):
                in_domain.append(
                    {
                        "query": tmpl.format(name=c.name, staple=c.staple_crop),
                        "country_iso3": [c.iso3],
                        "section_tag": sec,
                        "expected_regime": 2 if c.recent_shock_intensity >= 0.75 else (1 if c.recent_shock_intensity >= 0.45 else 0),
                        "is_ood": False,
                        "bucket": (idx * 4 + s_idx) % 3,  # 0=train, 1=cal, 2=test
                    }
                )

        ood_queries = [
            "Compare extreme ultraviolet lithography wafer yields across 3nm semiconductor fabs in Taiwan.",
            "Calculate NBA luxury tax repeater penalties for second-apron basketball rosters.",
            "Analyze Formula 1 aerodynamic ground-effect porpoising rules for 2026 chassis designs.",
            "Review sourdough fermentation hydration ratios for high-altitude artisan bakeries.",
            "Compare lithium iron phosphate battery cathode cycling temperatures in electric sedans.",
            "Explain medieval Byzantine mosaic glass tesserae gilding techniques in Constantinople.",
            "Evaluate offshore wind turbine gearbox lubrication intervals in the North Sea.",
            "Summarize coral reef bleaching recovery rates on the Great Barrier Reef after cyclones.",
            "Inspect Broadway theater ticket dynamic pricing elasticities during holiday weeks.",
            "Detail alpine ski binding DIN release calibration charts for giant slalom racers.",
            "Analyze quantum error correction surface code thresholds on superconducting qubits.",
            "Compare espresso extraction pressure curves across rotary-pump Italian coffee machines.",
        ]
        ood_items = [
            {"query": q, "country_iso3": None, "section_tag": None, "expected_regime": None, "is_ood": True}
            for q in ood_queries
        ]

        train_q = [q for q in in_domain if q["bucket"] == 0] + ood_items[:4]
        cal_q = [q for q in in_domain if q["bucket"] == 1] + ood_items[4:8]
        test_q = [q for q in in_domain if q["bucket"] == 2] + ood_items[8:]
        return train_q, cal_q, test_q

    def _candidate_pool(
        self,
        query: str,
        country_filter: list[str] | None = None,
        section_filter: str | None = None,
        date_from: str | None = None,
        top_pool: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute BM25, Dense Cosine, RRF scores and select filtered candidate pool."""
        bm25 = self._bm25_scores(query)
        dense = self._dense_scores(query)

        # Rank fusion (0-indexed ranks -> 1-indexed)
        r_bm25 = np.empty_like(bm25)
        r_bm25[np.argsort(-bm25)] = np.arange(1, len(bm25) + 1)
        r_dense = np.empty_like(dense)
        r_dense[np.argsort(-dense)] = np.arange(1, len(dense) + 1)
        rrf = 1.0 / (60.0 + r_bm25) + 1.0 / (60.0 + r_dense)

        mask = np.ones(len(self.chunks_df), dtype=bool)
        if country_filter:
            mask &= self.chunks_df["country_iso3"].isin(country_filter).to_numpy()
        if section_filter:
            mask &= (self.chunks_df["section_tag"] == section_filter).to_numpy()
        if date_from:
            mask &= (self.chunks_df["date"] >= date_from).to_numpy()

        valid_idx = np.where(mask)[0]
        if len(valid_idx) == 0:
            valid_idx = np.arange(len(self.chunks_df))

        order = valid_idx[np.argsort(-rrf[valid_idx])[:top_pool]]
        return order, bm25, dense, rrf

    def _train_reranker_and_calibrate(self, run_test_eval: bool = True) -> None:
        """Train cross-feature reranker and calibrate Split Conformal retrieval p-values."""
        train_q, cal_q, test_q = self._build_benchmark_queries()

        X_tr: list[np.ndarray] = []
        y_tr: list[float] = []

        for q in train_q:
            cand, bm25, dense, rrf = self._candidate_pool(q["query"], country_filter=None, top_pool=36)
            # Use identical inference-time feature computation (no oracle country/section leakage)
            feats = self._cross_features(
                q["query"], cand, bm25, dense, rrf,
                country_filter=None, target_regime=q["expected_regime"], section_filter=None,
            )
            sub = self.chunks_df.iloc[cand]
            for i, (_, row) in enumerate(sub.iterrows()):
                if q["is_ood"]:
                    label = 0.0
                else:
                    is_pos = (row["country_iso3"] in q["country_iso3"]) and (row["section_tag"] == q["section_tag"])
                    label = 1.0 if is_pos else 0.0
                X_tr.append(feats[i])
                y_tr.append(label)

        x_tensor = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
        y_tensor = torch.from_numpy(np.asarray(y_tr, dtype=np.float32))

        opt = torch.optim.AdamW(self.reranker.parameters(), lr=4e-3, weight_decay=2e-2)
        loss_fn = nn.BCEWithLogitsLoss()
        self.reranker.train()
        for _ in range(75):
            opt.zero_grad()
            logits = self.reranker(x_tensor)
            loss = loss_fn(logits, y_tensor)
            loss.backward()
            opt.step()

        self.reranker.eval()

        # --- Split Conformal Calibration on held-out calibration queries ---
        pos_nonconf: list[float] = []
        ood_max_probs: list[float] = []

        with torch.no_grad():
            for q in cal_q:
                cand, bm25, dense, rrf = self._candidate_pool(q["query"], country_filter=None, top_pool=36)
                feats = self._cross_features(
                    q["query"], cand, bm25, dense, rrf,
                    country_filter=None, target_regime=q["expected_regime"], section_filter=None,
                )
                # Mild temperature scaling (T=1.4) keeps reranker probabilities well-calibrated
                probs = torch.sigmoid(self.reranker(torch.from_numpy(feats)) / 1.4).numpy()
                if q["is_ood"]:
                    ood_max_probs.append(float(probs.max()))
                else:
                    sub = self.chunks_df.iloc[cand]
                    pos_mask = (sub["country_iso3"].isin(q["country_iso3"]) & (sub["section_tag"] == q["section_tag"])).to_numpy()
                    if np.any(pos_mask):
                        # Collect nonconformity scores across top-3 relevant calibration chunks
                        top_pos = np.sort(probs[pos_mask])[::-1][:3]
                        for p in top_pos:
                            pos_nonconf.append(1.0 - float(p))

        self.cal_nonconf_scores = np.asarray(pos_nonconf, dtype=float)
        n_cal = len(self.cal_nonconf_scores)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - self.alpha)) / max(1, n_cal))
        self.conformal_quantile = float(np.quantile(self.cal_nonconf_scores, q_level, method="higher"))
        ood_ceiling = float(max(ood_max_probs)) if ood_max_probs else 0.15
        # Support floor sits cleanly above OOD ceiling while honoring conformal quantile
        self.min_support_floor = float(min(1.0 - self.conformal_quantile, max(0.32, ood_ceiling + 0.15)))

        if not run_test_eval:
            return

        # --- Evaluate on held-out test queries ---
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        conformal_covered: list[int] = []
        ood_abstained: list[int] = []
        in_domain_abstained: list[int] = []

        for q in test_q:
            res = self.retrieve(
                query=q["query"],
                country_filter=None,  # test unfiltered global retrieval accuracy
                target_regime=q["expected_regime"],
                top_k=5,
            )
            if q["is_ood"]:
                ood_abstained.append(int(res["abstain_or_expand"]))
                continue

            in_domain_abstained.append(int(res["abstain_or_expand"]))
            hits = res["results"]
            rels = [
                1 if (h["country_iso3"] in q["country_iso3"] and h["section_tag"] == q["section_tag"]) else 0
                for h in hits
            ]
            recalls.append(1.0 if sum(rels) > 0 else 0.0)
            first_rel = next((idx + 1 for idx, r in enumerate(rels) if r == 1), None)
            mrrs.append(1.0 / first_rel if first_rel else 0.0)
            dcg = sum(r / np.log2(i + 2) for i, r in enumerate(rels))
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rels), max(1, sum(rels)))))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
            accepted_rels = [
                1
                for h in hits
                if h["conformal_accepted"] and h["country_iso3"] in q["country_iso3"] and h["section_tag"] == q["section_tag"]
            ]
            conformal_covered.append(1 if len(accepted_rels) > 0 else 0)

        self.eval_metrics = {
            "indexed_documents": int(self.chunks_df["doc_id"].nunique()),
            "indexed_section_chunks": int(len(self.chunks_df)),
            "svd_embedding_dim": self.svd_dim,
            "conformal_alpha": self.alpha,
            "calibration_queries": int(len(cal_q)),
            "test_in_domain_queries": int(len(recalls)),
            "test_ood_queries": int(len(ood_abstained)),
            "conformal_quantile_q": round(self.conformal_quantile, 4),
            "recall_at_5": round(float(np.mean(recalls)), 4),
            "mrr_at_5": round(float(np.mean(mrrs)), 4),
            "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
            "conformal_coverage_at_90": round(float(np.mean(conformal_covered)), 4),
            "ood_abstention_rate": round(float(np.mean(ood_abstained)) if ood_abstained else 1.0, 4),
            "in_domain_false_abstention_rate": round(float(np.mean(in_domain_abstained)), 4),
        }

    def retrieve(
        self,
        query: str,
        country_filter: list[str] | None = None,
        target_regime: int | None = None,
        section_filter: str | None = None,
        date_from: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run hybrid retrieval + cross-feature reranking + split conformal filtering."""
        cand, bm25, dense, rrf = self._candidate_pool(
            query=query,
            country_filter=country_filter,
            section_filter=section_filter,
            date_from=date_from,
            top_pool=40,
        )
        feats = self._cross_features(
            query=query,
            candidate_idx=cand,
            bm25_all=bm25,
            dense_all=dense,
            rrf_all=rrf,
            country_filter=country_filter,
            target_regime=target_regime,
            section_filter=section_filter,
        )
        self.reranker.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.reranker(torch.from_numpy(feats)) / 1.4).numpy()

        # Sort by reranker probability and deduplicate by doc_id
        order = np.argsort(-probs)
        seen_docs: set[str] = set()
        results: list[dict[str, Any]] = []
        n_cal = max(1, len(self.cal_nonconf_scores))

        for pos in order:
            c_idx = int(cand[pos])
            row = self.chunks_df.iloc[c_idx]
            doc_id = str(row["doc_id"])
            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)

            prob = float(probs[pos])
            nonconf = 1.0 - prob
            # Calibrated conformal p-value
            p_val = float((1 + np.sum(self.cal_nonconf_scores >= nonconf)) / (n_cal + 1))
            # Check raw lexical/semantic support so OOD queries cannot pass via metadata alone
            raw_support = max(float(feats[pos, 0]), float(feats[pos, 1]))
            accepted = bool((p_val > self.alpha) and (prob >= self.min_support_floor) and (raw_support >= 0.22))

            results.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": str(row["chunk_id"]),
                    "country_iso3": str(row["country_iso3"]),
                    "country_name": str(row["country_name"]),
                    "date": str(row["date"]),
                    "doc_type": str(row["doc_type"]),
                    "section_tag": str(row["section_tag"]),
                    "source_org": str(row["source_org"]),
                    "title": str(row["title"]),
                    "active_regime": int(row["active_regime"]),
                    "passage": str(row["raw_passage"]),
                    "bm25_score": round(float(bm25[c_idx]), 3),
                    "dense_cosine": round(float(dense[c_idx]), 3),
                    "rrf_score": round(float(rrf[c_idx]), 5),
                    "rerank_prob": round(prob, 4),
                    "conformal_p_value": round(p_val, 4),
                    "conformal_accepted": accepted,
                }
            )
            if len(results) >= top_k:
                break

        accepted_docs = [r for r in results if r["conformal_accepted"]]
        abstain_or_expand = len(accepted_docs) == 0

        return {
            "query": query,
            "filters": {
                "country_filter": country_filter,
                "target_regime": target_regime,
                "section_filter": section_filter,
                "date_from": date_from,
            },
            "abstain_or_expand": abstain_or_expand,
            "accepted_count": len(accepted_docs),
            "conformal_alpha": self.alpha,
            "results": results,
        }
