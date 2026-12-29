"""Shared configuration, deterministic seeds, and canonical paths."""

from __future__ import annotations

from pathlib import Path

__version__ = "1.0.0"

RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

REGIME_LABELS: dict[int, str] = {
    0: "Benign / Mean-Reverting",
    1: "Stagflationary / ToT Strain",
    2: "Acute Liquidity & Food Spiral",
}

PALETTE: dict[str, str] = {
    "canvas": "#F6F4EF",
    "surface": "#FFFFFF",
    "border": "#E5E0D5",
    "ink": "#182026",
    "muted": "#52606D",
    "terracotta": "#C84B31",
    "ochre": "#D97706",
    "teal": "#0F766E",
    "slate": "#334E68",
    "sand": "#EDE9DF",
}


def ensure_directories() -> None:
    """Create all canonical repository directories if they do not exist."""
    for directory in (DATA_DIR, RAW_DIR, PROCESSED_DIR, ASSETS_DIR, DOCS_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
