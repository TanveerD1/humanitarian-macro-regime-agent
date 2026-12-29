"""Module 1: PyTorch Psycholinguistic Tone Encoder & Multimodal MacroCrisisTFTNet with MC Dropout."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src import PROCESSED_DIR, RANDOM_SEED, ensure_directories

TONE_DIMS: tuple[str, ...] = (
    "policy_hedging",
    "liquidity_stress",
    "food_contagion",
    "donor_fatigue",
)

LEXICON_PATTERNS: dict[str, tuple[str, ...]] = {
    "policy_hedging": (
        "contingent", "deferred", "provisional", "uncertain", "hedging",
        "cautious", "transitory", "pending", "extraordinary", "data-dependent",
    ),
    "liquidity_stress": (
        "illiquidity", "parallel-market", "arrears", "restructuring", "rationing",
        "compression", "spreads", "backlog", "debt-distress", "depreciation",
    ),
    "food_contagion": (
        "hoarding", "contagion", "spiral", "caloric", "shortage", "drought",
        "staple", "disruptions", "inventories", "volatility",
    ),
    "donor_fatigue": (
        "underfunded", "fatigue", "ration cuts", "shortfall", "delayed",
        "burn rates", "purchasing power", "gap", "anticipatory", "pledge",
    ),
}

MACRO_SEQ_FEATURES: tuple[str, ...] = (
    "food_cpi_yoy",
    "fx_depreciation_3m",
    "terms_of_trade_shock",
    "rainfall_spi",
    "conflict_events",
    "debt_service_pct_exports",
    "fx_reserve_months",
    "tone_policy_hedging",
    "tone_liquidity_stress",
    "tone_food_contagion",
    "tone_donor_fatigue",
)


def _set_torch_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _lexicon_features(texts: list[str]) -> np.ndarray:
    """Compute normalized psycholinguistic lexicon hit-rate features per document."""
    feats = np.zeros((len(texts), len(TONE_DIMS) + 2), dtype=np.float32)
    for i, text in enumerate(texts):
        lower = text.lower()
        words = re.findall(r"[a-z\-]+", lower)
        n_words = max(1, len(words))
        for j, dim in enumerate(TONE_DIMS):
            hits = sum(lower.count(tok) for tok in LEXICON_PATTERNS[dim])
            feats[i, j] = hits / (n_words / 25.0)
        # Numeric density & hedging modal count
        feats[i, 4] = len(re.findall(r"\d+(?:\.\d+)?%", text)) / 5.0
        feats[i, 5] = sum(lower.count(m) for m in ("may", "might", "could", "subject to", "if")) / 4.0
    return feats


class DualBranchToneEncoder(nn.Module):
    """Dual-Branch Text + Metadata Neural Encoder with MC Dropout epistemic uncertainty."""

    def __init__(self, text_dim: int, meta_dim: int, hidden_dim: int = 64, dropout: float = 0.22) -> None:
        super().__init__()
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.meta_branch = nn.Sequential(
            nn.Linear(meta_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fused_dim = hidden_dim // 2 + 32
        self.gate = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 4),
            nn.Sigmoid(),
        )

    def forward(self, x_text: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
        ht = self.text_branch(x_text)
        hm = self.meta_branch(x_meta)
        fused = torch.cat([ht, hm], dim=-1)
        gated = fused * self.gate(fused)
        return self.head(gated)


class GatedResidualBlock(nn.Module):
    """Temporal Fusion Transformer-style Gated Residual Network (GRN)."""

    def __init__(self, d_model: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.glu_gate = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.elu(self.fc1(x))
        h = self.dropout(self.fc2(h))
        g = torch.sigmoid(self.glu_gate(h))
        return self.norm(x + h * g)


class MacroCrisisTFTNet(nn.Module):
    """PyTorch Gated Residual + Bi-GRU + Multi-Head Temporal Attention Network."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.grn_in = GatedResidualBlock(d_model, dropout=dropout)
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.grn_post = GatedResidualBlock(d_model, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

        # Multi-task prediction heads: 3m/6m IPC surge logits & 3m/6m PP erosion (%)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, T, F]
        h = self.grn_in(self.input_proj(x))
        gru_out, _ = self.bigru(h)
        attn_out, attn_weights = self.attn(gru_out, gru_out, gru_out, need_weights=True, average_attn_weights=True)
        fused = self.grn_post(gru_out + self.dropout(attn_out))
        # Aggregate via final-step attention query + mean pooling
        final_step = fused[:, -1, :]
        lag_weights = attn_weights[:, -1, :]  # [B, T] attention from current month to lags t-11..t
        context = 0.65 * final_step + 0.35 * torch.bmm(lag_weights.unsqueeze(1), fused).squeeze(1)
        cls_logits = self.cls_head(context)
        reg_preds = self.reg_head(context)
        return cls_logits, reg_preds, lag_weights


def run_psycholinguistic_tone_encoder(
    corpus_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    mc_passes: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train DualBranchToneEncoder and score all 1,200 docs with MC Dropout uncertainty."""
    _set_torch_seed(RANDOM_SEED)
    ensure_directories()

    # Merge contextual macro metadata for each document (strictly contemporaneous, no future leak)
    meta_cols = ["country_iso3", "month_idx", "food_cpi_yoy", "fx_depreciation_3m", "debt_service_pct_exports", "fx_reserve_months"]
    merged = corpus_df.merge(panel_df[meta_cols], on=["country_iso3", "month_idx"], how="left")

    vectorizer = TfidfVectorizer(max_features=220, ngram_range=(1, 2), stop_words="english")
    x_tfidf = vectorizer.fit_transform(merged["text"].tolist()).toarray().astype(np.float32)
    x_lex = _lexicon_features(merged["text"].tolist())
    x_text_all = np.hstack([x_tfidf, x_lex])

    sec_dummies = pd.get_dummies(merged["section_tag"], dtype=float).to_numpy(dtype=np.float32)
    num_meta = merged[["food_cpi_yoy", "fx_depreciation_3m", "debt_service_pct_exports", "fx_reserve_months"]].to_numpy(dtype=np.float32)
    meta_scaler = StandardScaler()

    train_mask = merged["month_idx"].to_numpy() < 144
    test_mask = ~train_mask

    num_meta_scaled = np.zeros_like(num_meta)
    num_meta_scaled[train_mask] = meta_scaler.fit_transform(num_meta[train_mask])
    num_meta_scaled[test_mask] = meta_scaler.transform(num_meta[test_mask])
    x_meta_all = np.hstack([num_meta_scaled, sec_dummies]).astype(np.float32)

    y_all = merged[
        ["policy_hedging_label", "liquidity_stress_label", "food_contagion_label", "donor_fatigue_label"]
    ].to_numpy(dtype=np.float32)

    model = DualBranchToneEncoder(text_dim=x_text_all.shape[1], meta_dim=x_meta_all.shape[1], hidden_dim=64, dropout=0.22)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    loss_fn = nn.MSELoss()

    xt_train = torch.from_numpy(x_text_all[train_mask])
    xm_train = torch.from_numpy(x_meta_all[train_mask])
    y_train = torch.from_numpy(y_all[train_mask])

    model.train()
    batch_size = 64
    n_train = xt_train.shape[0]
    for _ in range(32):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            preds = model(xt_train[idx], xm_train[idx])
            loss = loss_fn(preds, y_train[idx])
            loss.backward()
            optimizer.step()

    # MC Dropout inference (keep dropout active while turning off autograd)
    xt_all = torch.from_numpy(x_text_all)
    xm_all = torch.from_numpy(x_meta_all)
    model.train()
    mc_samples = np.zeros((mc_passes, len(merged), 4), dtype=np.float32)
    with torch.no_grad():
        for t in range(mc_passes):
            mc_samples[t] = model(xt_all, xm_all).numpy()

    mean_scores = mc_samples.mean(axis=0)
    std_scores = mc_samples.std(axis=0)

    scored_docs = corpus_df.copy()
    for j, dim in enumerate(TONE_DIMS):
        scored_docs[f"pred_{dim}"] = np.round(mean_scores[:, j], 4)
        scored_docs[f"std_{dim}"] = np.round(std_scores[:, j], 4)

    # Evaluate on held-out post-2023 documents
    test_rmse = float(np.sqrt(mean_squared_error(y_all[test_mask], mean_scores[test_mask])))
    test_mae = float(mean_absolute_error(y_all[test_mask], mean_scores[test_mask]))
    p05 = np.percentile(mc_samples[:, test_mask, :], 5, axis=0)
    p95 = np.percentile(mc_samples[:, test_mask, :], 95, axis=0)
    epistemic_mean_std = float(std_scores[test_mask].mean())

    # Merge neural communiqué tone onto panel with causal forward-fill + EMA smoothing
    tone_cols = [f"pred_{d}" for d in TONE_DIMS] + [f"std_{d}" for d in TONE_DIMS]
    doc_monthly = scored_docs.groupby(["country_iso3", "month_idx"], as_index=False)[tone_cols].mean()

    enriched_frames: list[pd.DataFrame] = []
    for iso3, grp in panel_df.groupby("country_iso3", sort=False):
        g = grp.sort_values("month_idx").merge(
            doc_monthly[doc_monthly["country_iso3"] == iso3].drop(columns=["country_iso3"]),
            on="month_idx",
            how="left",
        )
        for d in TONE_DIMS:
            filled = g[f"pred_{d}"].ffill().bfill()
            g[f"tone_{d}"] = filled.ewm(alpha=0.45, adjust=False).mean().round(4)
            std_filled = g[f"std_{d}"].ffill().bfill()
            g[f"tone_{d}_std"] = std_filled.ewm(alpha=0.45, adjust=False).mean().round(4)
        g = g.drop(columns=tone_cols)
        enriched_frames.append(g)

    enriched_panel = pd.concat(enriched_frames, ignore_index=True)
    scored_docs.to_csv(PROCESSED_DIR / "doc_tone_scores.csv", index=False)

    tone_metrics = {
        "mc_passes": mc_passes,
        "docs_scored": int(len(scored_docs)),
        "heldout_docs": int(test_mask.sum()),
        "test_rmse": round(test_rmse, 4),
        "test_mae": round(test_mae, 4),
        "mean_epistemic_std": round(epistemic_mean_std, 4),
        "interval_width_90": round(float((p95 - p05).mean()), 4),
    }
    return scored_docs, enriched_panel, tone_metrics


def run_macro_tft_forecaster(
    enriched_panel: pd.DataFrame,
    seq_len: int = 12,
    mc_passes: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train MacroCrisisTFTNet on 12-month macro+tone sequences and predict with 90% MC intervals."""
    _set_torch_seed(RANDOM_SEED)
    ensure_directories()

    feature_cols = list(MACRO_SEQ_FEATURES)
    # Build rolling 12-month sequences per country
    seqs: list[np.ndarray] = []
    y_cls_list: list[np.ndarray] = []
    y_reg_list: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    # Fit feature scaler strictly on train months (< 126)
    scaler = StandardScaler()
    train_raw = enriched_panel[enriched_panel["month_idx"] < 126][feature_cols].to_numpy(dtype=np.float32)
    scaler.fit(train_raw)

    for iso3, grp in enriched_panel.groupby("country_iso3", sort=False):
        g = grp.sort_values("month_idx").reset_index(drop=True)
        x_scaled = scaler.transform(g[feature_cols].to_numpy(dtype=np.float32))
        for idx in range(seq_len - 1, len(g)):
            m = int(g.loc[idx, "month_idx"])
            seqs.append(x_scaled[idx - seq_len + 1 : idx + 1])
            y_cls_list.append(
                np.array([g.loc[idx, "target_ipc_surge_3m"], g.loc[idx, "target_ipc_surge_6m"]], dtype=np.float32)
            )
            y_reg_list.append(
                np.array([g.loc[idx, "target_pp_erosion_3m"], g.loc[idx, "target_pp_erosion_6m"]], dtype=np.float32)
            )
            meta_rows.append(
                {
                    "country_iso3": iso3,
                    "country_name": g.loc[idx, "country_name"],
                    "date": g.loc[idx, "date"],
                    "month_idx": m,
                    "true_regime": int(g.loc[idx, "true_regime"]),
                    "target_ipc_surge_3m": int(g.loc[idx, "target_ipc_surge_3m"]),
                    "target_ipc_surge_6m": int(g.loc[idx, "target_ipc_surge_6m"]),
                    "target_pp_erosion_3m": float(g.loc[idx, "target_pp_erosion_3m"]),
                    "target_pp_erosion_6m": float(g.loc[idx, "target_pp_erosion_6m"]),
                }
            )

    x_all = np.stack(seqs, axis=0)
    y_cls = np.stack(y_cls_list, axis=0)
    y_reg = np.stack(y_reg_list, axis=0)
    meta_df = pd.DataFrame(meta_rows)

    months = meta_df["month_idx"].to_numpy()
    train_mask = months < 126
    cal_mask = (months >= 126) & (months < 150)
    test_mask = (months >= 150) & (months <= 173)

    # Normalize regression targets for balanced multi-task gradients
    reg_mean = y_reg[train_mask].mean(axis=0)
    reg_std = y_reg[train_mask].std(axis=0) + 1e-6
    y_reg_norm = (y_reg - reg_mean) / reg_std

    model = MacroCrisisTFTNet(input_dim=len(feature_cols), d_model=32, n_heads=4, dropout=0.22)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=18)
    bce_loss = nn.BCEWithLogitsLoss()
    reg_loss = nn.SmoothL1Loss()

    x_tr = torch.from_numpy(x_all[train_mask])
    yc_tr = torch.from_numpy(y_cls[train_mask])
    yr_tr = torch.from_numpy(y_reg_norm[train_mask])

    batch_size = 192
    n_train = x_tr.shape[0]
    model.train()
    for _ in range(18):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            c_logits, r_preds, _ = model(x_tr[idx])
            loss = bce_loss(c_logits, yc_tr[idx]) + 1.15 * reg_loss(r_preds, yr_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        scheduler.step()

    # MC Dropout forward passes across entire dataset (vectorized in large chunks)
    x_tensor = torch.from_numpy(x_all)
    n_samples = len(meta_df)
    mc_probs = np.zeros((mc_passes, n_samples, 2), dtype=np.float32)
    mc_reg = np.zeros((mc_passes, n_samples, 2), dtype=np.float32)
    attn_accum = np.zeros((n_samples, seq_len), dtype=np.float32)

    model.train()  # keep dropout active for MC sampling
    with torch.no_grad():
        for t in range(mc_passes):
            for start in range(0, n_samples, 1024):
                end = min(n_samples, start + 1024)
                c_logits, r_preds, lag_w = model(x_tensor[start:end])
                mc_probs[t, start:end] = torch.sigmoid(c_logits).numpy()
                mc_reg[t, start:end] = r_preds.numpy() * reg_std + reg_mean
                attn_accum[start:end] += lag_w.numpy() / mc_passes

    # Calibrate epistemic spread on calibration split so 90% MC credible intervals are well-calibrated
    reg6_mean = mc_reg[:, :, 1].mean(axis=0)
    reg6_std = mc_reg[:, :, 1].std(axis=0) + 1e-4
    cal_abs_z = np.abs(y_reg[cal_mask, 1] - reg6_mean[cal_mask]) / reg6_std[cal_mask]
    z_cal_90 = float(np.quantile(cal_abs_z, 0.90))

    prob3_mean = mc_probs[:, :, 0].mean(axis=0)
    prob6_mean = mc_probs[:, :, 1].mean(axis=0)
    prob6_lo = np.clip(np.percentile(mc_probs[:, :, 1], 5, axis=0), 0.0, 1.0)
    prob6_hi = np.clip(np.percentile(mc_probs[:, :, 1], 95, axis=0), 0.0, 1.0)

    reg3_mean = np.clip(mc_reg[:, :, 0].mean(axis=0), 0.5, 50.0)
    reg6_lo = np.clip(reg6_mean - z_cal_90 * reg6_std, 0.5, 70.0)
    reg6_hi = np.clip(reg6_mean + z_cal_90 * reg6_std, 0.5, 75.0)

    preds_df = meta_df.copy()
    preds_df["split"] = np.where(train_mask, "train", np.where(cal_mask, "calibration", np.where(test_mask, "test", "live_tail")))
    preds_df["dl_prob_ipc_3m"] = np.round(prob3_mean, 4)
    preds_df["dl_prob_ipc_6m"] = np.round(prob6_mean, 4)
    preds_df["dl_prob_ipc_6m_lo90"] = np.round(prob6_lo, 4)
    preds_df["dl_prob_ipc_6m_hi90"] = np.round(prob6_hi, 4)
    preds_df["dl_pp_erosion_3m"] = np.round(reg3_mean, 3)
    preds_df["dl_pp_erosion_6m"] = np.round(reg6_mean, 3)
    preds_df["dl_pp_erosion_6m_lo90"] = np.round(reg6_lo, 3)
    preds_df["dl_pp_erosion_6m_hi90"] = np.round(reg6_hi, 3)

    # Metrics on test split (months 150..173)
    y_test_cls6 = preds_df.loc[test_mask, "target_ipc_surge_6m"].to_numpy()
    p_test_cls6 = preds_df.loc[test_mask, "dl_prob_ipc_6m"].to_numpy()
    y_test_cls3 = preds_df.loc[test_mask, "target_ipc_surge_3m"].to_numpy()
    p_test_cls3 = preds_df.loc[test_mask, "dl_prob_ipc_3m"].to_numpy()
    y_test_reg6 = preds_df.loc[test_mask, "target_pp_erosion_6m"].to_numpy()
    r_test_reg6 = preds_df.loc[test_mask, "dl_pp_erosion_6m"].to_numpy()
    lo_test = preds_df.loc[test_mask, "dl_pp_erosion_6m_lo90"].to_numpy()
    hi_test = preds_df.loc[test_mask, "dl_pp_erosion_6m_hi90"].to_numpy()

    cov_90 = float(np.mean((y_test_reg6 >= lo_test) & (y_test_reg6 <= hi_test)))
    avg_width_90 = float(np.mean(hi_test - lo_test))

    # Mean attention profile across 12 lags (t-11 .. t) for test split and high-stress regimes
    mean_attn_all = attn_accum[test_mask].mean(axis=0)
    spiral_mask = test_mask & (meta_df["true_regime"].to_numpy() == 2)
    benign_mask = test_mask & (meta_df["true_regime"].to_numpy() == 0)
    mean_attn_spiral = attn_accum[spiral_mask].mean(axis=0) if spiral_mask.any() else mean_attn_all
    mean_attn_benign = attn_accum[benign_mask].mean(axis=0) if benign_mask.any() else mean_attn_all

    lag_labels = [f"t-{seq_len - 1 - k}" if k < seq_len - 1 else "t (now)" for k in range(seq_len)]
    attn_payload = {
        "lags": lag_labels,
        "mean_attention_test": [round(float(v), 5) for v in mean_attn_all],
        "mean_attention_spiral": [round(float(v), 5) for v in mean_attn_spiral],
        "mean_attention_benign": [round(float(v), 5) for v in mean_attn_benign],
    }

    preds_df.to_csv(PROCESSED_DIR / "dl_predictions.csv", index=False)
    (PROCESSED_DIR / "dl_attention_weights.json").write_text(json.dumps(attn_payload, indent=2), encoding="utf-8")

    dl_metrics = {
        "model_name": "MacroCrisisTFTNet (PyTorch)",
        "seq_len": seq_len,
        "mc_passes": mc_passes,
        "test_auroc_3m": round(float(roc_auc_score(y_test_cls3, p_test_cls3)), 4),
        "test_auroc_6m": round(float(roc_auc_score(y_test_cls6, p_test_cls6)), 4),
        "test_brier_6m": round(float(brier_score_loss(y_test_cls6, p_test_cls6)), 4),
        "test_rmse_pp_6m": round(float(np.sqrt(mean_squared_error(y_test_reg6, r_test_reg6))), 4),
        "test_mae_pp_6m": round(float(mean_absolute_error(y_test_reg6, r_test_reg6)), 4),
        "mc_dropout_90_coverage": round(cov_90, 4),
        "mc_dropout_90_width_pp": round(avg_width_90, 3),
        "z_cal_scale": round(z_cal_90, 3),
        "attention_profile": attn_payload,
    }
    return preds_df, dl_metrics
