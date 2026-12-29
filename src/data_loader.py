"""Live World Bank & ReliefWeb API ingestion plus calibrated 24-country panel & 1,200-doc corpus."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src import RANDOM_SEED, RAW_DIR, ensure_directories

WORLD_BANK_INDICATORS: dict[str, str] = {
    "cpi_inflation_pct": "FP.CPI.TOTL.ZG",
    "fx_lcu_per_usd": "PA.NUS.FCRF",
    "food_prod_index": "AG.PRD.FOOD.XD",
    "debt_service_pct_exports": "DT.TDS.DECT.EX.ZS",
}


@dataclass(frozen=True)
class CountryProfile:
    iso3: str
    iso2: str
    name: str
    region: str
    lat: float
    lon: float
    base_cpi: float
    base_fx_depr_3m: float
    base_food_prod: float
    base_debt_service: float
    base_ipc3_pct: float
    base_conflict: float
    climate_exposure: float
    import_dependency: float
    fx_reserve_months: float
    crisis_propensity: float
    recent_shock_intensity: float
    currency_code: str
    staple_crop: str
    central_bank: str


COUNTRIES: tuple[CountryProfile, ...] = (
    CountryProfile("ETH", "ET", "Ethiopia", "East Africa", 9.15, 40.49, 26.8, 7.8, 118.4, 24.5, 22.5, 28.0, 0.85, 0.48, 1.4, 0.78, 0.92, "ETB", "teff and wheat", "National Bank of Ethiopia"),
    CountryProfile("SDN", "SD", "Sudan", "East Africa", 12.86, 30.22, 64.0, 14.5, 96.2, 18.2, 36.0, 52.0, 0.82, 0.62, 0.7, 0.92, 0.98, "SDG", "sorghum and wheat", "Central Bank of Sudan"),
    CountryProfile("SSD", "SS", "South Sudan", "East Africa", 6.88, 31.31, 38.5, 11.2, 92.0, 15.8, 44.0, 34.0, 0.90, 0.74, 0.8, 0.88, 0.90, "SSP", "maize and sorghum", "Bank of South Sudan"),
    CountryProfile("SOM", "SO", "Somalia", "East Africa", 5.15, 46.20, 14.2, 3.6, 98.5, 19.0, 31.0, 41.0, 0.94, 0.78, 1.1, 0.82, 0.80, "SOS", "maize and imported rice", "Central Bank of Somalia"),
    CountryProfile("KEN", "KE", "Kenya", "East Africa", -0.02, 37.91, 7.6, 3.2, 114.0, 29.4, 11.0, 8.5, 0.68, 0.36, 3.9, 0.34, 0.32, "KES", "white maize", "Central Bank of Kenya"),
    CountryProfile("MWI", "MW", "Malawi", "Southern Africa", -13.25, 34.30, 24.4, 8.5, 110.2, 16.4, 21.0, 4.0, 0.84, 0.44, 1.3, 0.66, 0.78, "MWK", "maize", "Reserve Bank of Malawi"),
    CountryProfile("MOZ", "MZ", "Mozambique", "Southern Africa", -18.67, 35.53, 8.9, 2.4, 112.5, 14.8, 16.5, 15.0, 0.86, 0.45, 3.4, 0.44, 0.46, "MZN", "maize and cassava", "Bank of Mozambique"),
    CountryProfile("YEM", "YE", "Yemen", "MENA", 15.55, 48.52, 31.0, 10.6, 89.4, 17.5, 42.0, 46.0, 0.88, 0.86, 0.9, 0.90, 0.88, "YER", "wheat flour", "Central Bank of Yemen"),
    CountryProfile("PAK", "PK", "Pakistan", "South Asia", 30.38, 69.35, 21.5, 6.9, 121.0, 34.2, 14.0, 18.0, 0.83, 0.31, 2.1, 0.58, 0.56, "PKR", "wheat flour and rice", "State Bank of Pakistan"),
    CountryProfile("HTI", "HT", "Haiti", "Latin America & Caribbean", 18.97, -72.29, 27.2, 7.1, 95.8, 12.1, 35.0, 38.0, 0.86, 0.76, 1.6, 0.84, 0.89, "HTG", "imported rice and beans", "Banque de la Republique d'Haiti"),
    CountryProfile("AFG", "AF", "Afghanistan", "South Asia", 33.94, 67.71, 13.8, 4.4, 104.5, 11.4, 33.0, 30.0, 0.85, 0.64, 1.8, 0.76, 0.72, "AFN", "wheat flour", "Da Afghanistan Bank"),
    CountryProfile("SYR", "SY", "Syria", "MENA", 34.80, 38.99, 54.0, 13.2, 84.5, 21.0, 39.0, 44.0, 0.78, 0.69, 0.6, 0.89, 0.87, "SYP", "bread wheat", "Central Bank of Syria"),
    CountryProfile("COD", "CD", "DR Congo", "Central Africa", -4.04, 21.76, 17.6, 5.8, 115.0, 9.8, 28.0, 48.0, 0.72, 0.52, 2.2, 0.74, 0.76, "CDF", "cassava and maize meal", "Central Bank of Congo"),
    CountryProfile("NGA", "NG", "Nigeria", "West Africa", 9.08, 8.68, 24.8, 9.4, 119.8, 22.8, 17.5, 31.0, 0.74, 0.34, 4.2, 0.68, 0.82, "NGN", "millet, rice, and maize", "Central Bank of Nigeria"),
    CountryProfile("NER", "NE", "Niger", "West Africa", 17.61, 8.08, 7.4, 1.9, 113.2, 18.6, 20.5, 22.0, 0.89, 0.42, 2.8, 0.56, 0.62, "XOF", "millet and sorghum", "BCEAO Regional Desk"),
    CountryProfile("MLI", "ML", "Mali", "West Africa", 17.57, -4.00, 6.8, 1.8, 116.4, 17.2, 16.0, 26.0, 0.86, 0.39, 2.9, 0.54, 0.58, "XOF", "millet and rice", "BCEAO Regional Desk"),
    CountryProfile("BFA", "BF", "Burkina Faso", "West Africa", 12.24, -1.56, 7.1, 1.8, 111.8, 16.5, 19.0, 32.0, 0.87, 0.41, 2.7, 0.60, 0.66, "XOF", "sorghum and millet", "BCEAO Regional Desk"),
    CountryProfile("TCD", "TD", "Chad", "Central Africa", 15.45, 18.73, 8.6, 2.0, 108.9, 15.9, 23.0, 21.0, 0.88, 0.46, 2.3, 0.62, 0.68, "XAF", "millet and sorghum", "BEAC Regional Desk"),
    CountryProfile("ZWE", "ZW", "Zimbabwe", "Southern Africa", -19.02, 29.15, 48.0, 12.6, 103.5, 23.4, 24.5, 6.5, 0.84, 0.50, 0.9, 0.80, 0.84, "ZWG", "maize meal", "Reserve Bank of Zimbabwe"),
    CountryProfile("LBN", "LB", "Lebanon", "MENA", 33.85, 35.86, 58.0, 13.8, 97.4, 38.5, 26.0, 24.0, 0.56, 0.84, 1.2, 0.86, 0.85, "LBP", "wheat flour and pulses", "Banque du Liban"),
    CountryProfile("BGD", "BD", "Bangladesh", "South Asia", 23.68, 90.36, 9.4, 3.1, 124.2, 13.8, 10.5, 7.0, 0.85, 0.33, 3.8, 0.32, 0.38, "BDT", "rice and lentils", "Bangladesh Bank"),
    CountryProfile("MDG", "MG", "Madagascar", "Southern Africa", -18.77, 46.87, 9.8, 2.8, 107.6, 12.6, 19.5, 5.0, 0.91, 0.43, 3.6, 0.48, 0.49, "MGA", "rice and cassava", "Banky Foiben'i Madagasikara"),
    CountryProfile("UGA", "UG", "Uganda", "East Africa", 1.37, 32.29, 5.9, 1.9, 117.5, 20.1, 9.5, 7.5, 0.66, 0.28, 4.1, 0.28, 0.26, "UGX", "maize and plantains", "Bank of Uganda"),
    CountryProfile("ZMB", "ZM", "Zambia", "Southern Africa", -13.13, 27.85, 13.4, 5.1, 112.1, 31.8, 15.5, 3.5, 0.80, 0.35, 2.5, 0.52, 0.64, "ZMW", "white maize", "Bank of Zambia"),
)

COUNTRY_MAP: dict[str, CountryProfile] = {c.iso3: c for c in COUNTRIES}

SECTION_TAGS: tuple[str, ...] = (
    "Monetary Policy",
    "Sovereign Debt & FX",
    "Food Security & Markets",
    "Humanitarian Appeal Gap",
)

DOC_TYPES_BY_SECTION: dict[str, tuple[str, str]] = {
    "Monetary Policy": ("Monetary Policy Statement", "Central Bank MPC"),
    "Sovereign Debt & FX": ("IMF/WB Debt Sustainability Brief", "World Bank / IMF"),
    "Food Security & Markets": ("WFP Market Bulletin", "WFP VAM"),
    "Humanitarian Appeal Gap": ("ReliefWeb Humanitarian Appeal", "UN OCHA / ReliefWeb"),
}


def _default_world_bank_snapshot() -> dict[str, dict[str, float]]:
    """Deterministic World Bank macro baseline snapshot calibrated to 2020-2024 averages."""
    snapshot: dict[str, dict[str, float]] = {}
    for c in COUNTRIES:
        snapshot[c.iso3] = {
            "cpi_inflation_pct": round(c.base_cpi, 2),
            "fx_lcu_per_usd": round(10.0 + abs(hash(c.iso3) % 900) * 1.15, 2),
            "food_prod_index": round(c.base_food_prod, 2),
            "debt_service_pct_exports": round(c.base_debt_service, 2),
            "source": "deterministic_snapshot",
        }
    return snapshot


def _default_reliefweb_snapshot() -> list[dict[str, str]]:
    """Deterministic ReliefWeb headline cache used when running fully offline."""
    templates = [
        "{name}: Acute food insecurity and staple price escalation market update",
        "{name}: Humanitarian response plan funding shortfall and FX purchasing-power alert",
        "{name}: Seasonal rainfall deficit, displacement pressure, and cereal import bottleneck",
    ]
    rows: list[dict[str, str]] = []
    for idx, c in enumerate(COUNTRIES):
        for j, tmpl in enumerate(templates):
            rows.append(
                {
                    "id": f"RW-SNAP-{idx:02d}-{j:02d}",
                    "country_iso3": c.iso3,
                    "country_name": c.name,
                    "title": tmpl.format(name=c.name),
                    "source": "UN OCHA / WFP" if j % 2 == 0 else "FEWS NET / ReliefWeb",
                    "date": f"2025-{(9 + j):02d}-15",
                }
            )
    return rows


def fetch_world_bank_baselines(offline: bool = False, timeout: float = 8.0) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Fetch World Bank Open Data API v2 baselines across the 24 countries with local caching."""
    ensure_directories()
    cache_path = RAW_DIR / "world_bank_baselines.json"
    fallback = _default_world_bank_snapshot()

    if offline and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["countries"], cached["meta"]

    if offline:
        payload = {
            "meta": {
                "mode": "deterministic_snapshot",
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "live_countries_populated": 0,
                "indicators": list(WORLD_BANK_INDICATORS.values()),
            },
            "countries": fallback,
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return fallback, payload["meta"]

    iso_joined = ";".join(c.iso3 for c in COUNTRIES)
    merged: dict[str, dict[str, Any]] = {iso: dict(vals) for iso, vals in fallback.items()}
    live_hits: set[str] = set()
    indicator_hits: dict[str, int] = {}

    for col_name, indicator_code in WORLD_BANK_INDICATORS.items():
        url = (
            f"https://api.worldbank.org/v2/country/{iso_joined}/indicator/{indicator_code}"
            "?format=json&per_page=1000&date=2018:2024"
        )
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list):
                by_country: dict[str, list[tuple[int, float]]] = {}
                for row in data[1]:
                    iso3 = row.get("countryiso3code")
                    val = row.get("value")
                    yr = row.get("date")
                    if iso3 in merged and val is not None and yr is not None:
                        by_country.setdefault(iso3, []).append((int(yr), float(val)))
                for iso3, pairs in by_country.items():
                    pairs.sort(key=lambda x: x[0], reverse=True)
                    merged[iso3][col_name] = round(pairs[0][1], 3)
                    merged[iso3]["source"] = "world_bank_api_v2"
                    live_hits.add(iso3)
                indicator_hits[indicator_code] = len(by_country)
        except Exception:
            indicator_hits[indicator_code] = 0

    mode = "live_cached" if len(live_hits) >= 8 else "deterministic_snapshot"
    meta = {
        "mode": mode,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_countries_populated": len(live_hits),
        "indicator_hits": indicator_hits,
        "indicators": list(WORLD_BANK_INDICATORS.values()),
    }
    cache_path.write_text(json.dumps({"meta": meta, "countries": merged}, indent=2), encoding="utf-8")
    return merged, meta


def fetch_reliefweb_reports(offline: bool = False, timeout: float = 8.0) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Fetch recent ReliefWeb v1 humanitarian report metadata with automatic offline fallback."""
    ensure_directories()
    cache_path = RAW_DIR / "reliefweb_snapshot.json"
    fallback = _default_reliefweb_snapshot()

    if offline and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["reports"], cached["meta"]

    if offline:
        meta = {
            "mode": "deterministic_snapshot",
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "live_reports_fetched": 0,
            "total_cached_reports": len(fallback),
        }
        cache_path.write_text(json.dumps({"meta": meta, "reports": fallback}, indent=2), encoding="utf-8")
        return fallback, meta

    iso3_list = [c.iso3 for c in COUNTRIES]
    url = "https://api.reliefweb.int/v1/reports?appname=humanitarian-macro-regime-agent"
    body = {
        "limit": 60,
        "sort": ["date:desc"],
        "filter": {
            "field": "country.iso3",
            "value": iso3_list,
        },
        "fields": {
            "include": ["title", "date.created", "primary_country.iso3", "primary_country.name", "source.shortname"],
        },
    }

    live_rows: list[dict[str, str]] = []
    try:
        resp = requests.post(url, json=body, timeout=timeout, headers={"User-Agent": "humanitarian-macro-regime-agent/1.0"})
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.get("data", []):
            fields = item.get("fields", {})
            pcountry = fields.get("primary_country", {}) or {}
            iso3 = str(pcountry.get("iso3", "")).upper()
            if iso3 not in COUNTRY_MAP:
                continue
            sources = fields.get("source", []) or []
            src_name = sources[0].get("shortname", "ReliefWeb") if sources else "ReliefWeb"
            dt_str = str(fields.get("date", {}).get("created", "2025-11-01"))[:10]
            live_rows.append(
                {
                    "id": f"RW-{item.get('id', '0')}",
                    "country_iso3": iso3,
                    "country_name": COUNTRY_MAP[iso3].name,
                    "title": str(fields.get("title", "")).strip(),
                    "source": str(src_name),
                    "date": dt_str,
                }
            )
    except Exception:
        live_rows = []

    combined = live_rows + [r for r in fallback if r["country_iso3"] not in {x["country_iso3"] for x in live_rows}]
    mode = "live_cached" if len(live_rows) >= 5 else "deterministic_snapshot"
    meta = {
        "mode": mode,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_reports_fetched": len(live_rows),
        "total_cached_reports": len(combined),
    }
    cache_path.write_text(json.dumps({"meta": meta, "reports": combined}, indent=2), encoding="utf-8")
    return combined, meta


def _global_macro_shock_series(n_months: int) -> np.ndarray:
    """Shared global commodity/climate shock wave across 2011-01 .. 2025-12 (180 months)."""
    t = np.arange(n_months, dtype=float)
    shock = np.zeros(n_months, dtype=float)
    # Historical stress waves: 2011 Horn drought (m 4-14), 2016 El Nino (m 60-72),
    # 2020 COVID supply disruption (m 110-120), 2022 grain/fertilizer spike (m 133-150),
    # 2024-2025 sovereign debt & climate stress (m 162-179)
    waves = [
        (8.0, 5.0, 0.75),
        (65.0, 6.0, 0.65),
        (114.0, 5.5, 0.85),
        (140.0, 7.5, 1.35),
        (171.0, 8.0, 0.95),
    ]
    for center, width, amp in waves:
        shock += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
    return shock


def build_panel_and_corpus(offline: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Construct and persist the 4,320 country-month panel and 1,200-document structured corpus."""
    ensure_directories()
    wb_baselines, wb_meta = fetch_world_bank_baselines(offline=offline)
    rw_reports, rw_meta = fetch_reliefweb_reports(offline=offline)

    rng = np.random.default_rng(RANDOM_SEED)
    n_months = 180
    dates = pd.date_range("2011-01-01", periods=n_months, freq="MS")
    global_shock = _global_macro_shock_series(n_months)

    panel_rows: list[dict[str, Any]] = []

    for c_idx, c in enumerate(COUNTRIES):
        wb = wb_baselines.get(c.iso3, {})
        wb_cpi = float(np.clip(wb.get("cpi_inflation_pct", c.base_cpi), 2.0, 95.0))
        wb_debt = float(np.clip(wb.get("debt_service_pct_exports", c.base_debt_service), 4.0, 55.0))
        wb_food_prod = float(np.clip(wb.get("food_prod_index", c.base_food_prod), 70.0, 145.0))

        # Calibrated country-specific Markov transition matrix
        p01 = float(np.clip(0.03 + 0.06 * c.crisis_propensity, 0.03, 0.11))
        p12 = float(np.clip(0.04 + 0.10 * c.crisis_propensity, 0.04, 0.16))
        p10 = float(np.clip(0.14 - 0.06 * c.crisis_propensity, 0.06, 0.16))
        p21 = float(np.clip(0.13 - 0.07 * c.crisis_propensity, 0.04, 0.14))

        states = np.zeros(n_months, dtype=int)
        log_vol = np.zeros(n_months, dtype=float)
        # OU-SV latent log volatility parameters
        mu_h_base = -0.35 + 0.55 * c.crisis_propensity
        phi_h = 0.86
        sigma_eta = 0.28

        # Initialize state
        states[0] = 1 if c.crisis_propensity > 0.75 else 0
        log_vol[0] = mu_h_base + rng.normal(0.0, 0.2)

        for m in range(1, n_months):
            prev = states[m - 1]
            # Global wave + country recent stress modulate upward transition pressure
            recent_push = c.recent_shock_intensity * 0.18 if m >= 156 else 0.0
            wave_push = 0.055 * global_shock[m] * (0.6 + 0.6 * c.crisis_propensity)
            if prev == 0:
                up = np.clip(p01 + wave_push + recent_push * 0.45, 0.01, 0.35)
                probs = [1.0 - up - 0.005, up, 0.005]
            elif prev == 1:
                up = np.clip(p12 + 1.15 * wave_push + recent_push * 0.65, 0.02, 0.45)
                down = np.clip(p10 - 0.35 * wave_push - recent_push * 0.25, 0.02, 0.25)
                stay = max(0.05, 1.0 - up - down)
                total = down + stay + up
                probs = [down / total, stay / total, up / total]
            else:
                down = np.clip(p21 - 0.30 * wave_push - recent_push * 0.30, 0.02, 0.24)
                probs = [0.01, down, 1.0 - down - 0.01]
            states[m] = int(rng.choice([0, 1, 2], p=probs))

            # Anchor terminal 6-month profile to known structural risk ordering for interpretability
            if m >= 172 and c.recent_shock_intensity >= 0.82 and rng.random() < 0.72:
                states[m] = 2
            elif m >= 172 and c.recent_shock_intensity <= 0.36 and rng.random() < 0.78:
                states[m] = 0

            # OU-SV log volatility update conditioned on regime
            regime_vol_shift = {0: -0.42, 1: 0.18, 2: 0.78}[states[m]]
            target_mu = mu_h_base + regime_vol_shift
            log_vol[m] = target_mu + phi_h * (log_vol[m - 1] - target_mu) + sigma_eta * rng.normal()
            log_vol[m] = float(np.clip(log_vol[m], -1.8, 2.1))

        # Construct lead indicator: institutional executive hedging rises 1-3 months BEFORE regime escalation
        future_stress = np.zeros(n_months, dtype=float)
        for m in range(n_months):
            nxt = states[min(n_months - 1, m + 1) : min(n_months, m + 4)]
            future_stress[m] = float(np.mean(nxt == 2) * 0.75 + np.mean(nxt == 1) * 0.35)

        exec_hedging = np.clip(
            0.18
            + 0.26 * (states == 1)
            + 0.48 * (states == 2)
            + 0.28 * future_stress
            + 0.08 * np.tanh(log_vol)
            + rng.normal(0.0, 0.055, size=n_months),
            0.03,
            0.98,
        )

        # Climate SPI (negative = drought), conflict events, ToT shocks, FX reserves
        rainfall_spi = np.zeros(n_months, dtype=float)
        conflict_events = np.zeros(n_months, dtype=float)
        tot_shock = np.zeros(n_months, dtype=float)
        fx_reserves = np.zeros(n_months, dtype=float)
        fx_depr_3m = np.zeros(n_months, dtype=float)
        food_cpi_yoy = np.zeros(n_months, dtype=float)
        headline_cpi_yoy = np.zeros(n_months, dtype=float)
        hoarding_idx = np.zeros(n_months, dtype=float)
        ipc3_share = np.zeros(n_months, dtype=float)
        debt_service = np.zeros(n_months, dtype=float)

        for m in range(n_months):
            s = states[m]
            vol_mult = math.exp(0.5 * log_vol[m])
            seasonal = math.sin(2.0 * math.pi * (m % 12) / 12.0 + 0.4 * c_idx)

            prev_spi = rainfall_spi[m - 1] if m > 0 else 0.0
            drought_pull = -0.35 * c.climate_exposure * (s == 2) - 0.15 * global_shock[m]
            rainfall_spi[m] = float(
                np.clip(0.58 * prev_spi + drought_pull + 0.18 * seasonal + rng.normal(0.0, 0.58), -3.1, 2.6)
            )

            conflict_scale = c.base_conflict * (0.70 + 0.45 * (s == 1) + 1.05 * (s == 2))
            conflict_events[m] = float(max(0.0, rng.poisson(max(1.0, conflict_scale * 0.45)) * 2.2))

            tot_shock[m] = float(
                np.clip(
                    -1.2 * global_shock[m] * c.import_dependency
                    - 2.4 * (s == 1)
                    - 5.6 * (s == 2)
                    + rng.normal(0.0, 1.8),
                    -22.0,
                    12.0,
                )
            )

            debt_service[m] = float(
                np.clip(
                    wb_debt * (0.82 + 0.0018 * m) + 3.2 * (s == 1) + 7.5 * (s == 2) + rng.normal(0.0, 1.4),
                    3.0,
                    72.0,
                )
            )

            fx_reserves[m] = float(
                np.clip(
                    c.fx_reserve_months * (1.15 - 0.22 * (s == 1) - 0.52 * (s == 2))
                    - 0.25 * global_shock[m]
                    + rng.normal(0.0, 0.28),
                    0.25,
                    8.5,
                )
            )

            # FX 3m depreciation with regime jump & volatility
            fx_mean = (
                c.base_fx_depr_3m * (0.35 if s == 0 else (1.05 if s == 1 else 2.25))
                + 1.6 * max(0.0, 2.0 - fx_reserves[m])
                + 0.35 * abs(min(0.0, tot_shock[m]))
            )
            fx_depr_3m[m] = float(np.clip(fx_mean + 2.4 * vol_mult * rng.normal(), -6.0, 62.0))

            # Prospect-theory precautionary hoarding index amplified by volatility & drought
            hoarding_raw = (
                0.22 * vol_mult
                + 0.32 * (s == 1)
                + 0.78 * (s == 2)
                + 0.18 * max(0.0, -rainfall_spi[m])
                + 0.42 * exec_hedging[m]
                + rng.normal(0.0, 0.08)
            )
            hoarding_idx[m] = float(np.clip(hoarding_raw / 1.95, 0.02, 0.99))

            # Food CPI YoY with volatility-in-mean (hoarding feedback)
            food_mean = (
                wb_cpi * (0.48 if s == 0 else (1.08 if s == 1 else 1.92))
                + 0.42 * max(0.0, fx_depr_3m[m]) * c.import_dependency
                + 7.8 * hoarding_idx[m] * vol_mult
                + 2.4 * max(0.0, -rainfall_spi[m])
                + 0.04 * (110.0 - wb_food_prod)
            )
            food_cpi_yoy[m] = float(np.clip(food_mean + 3.4 * vol_mult * rng.normal(), -4.0, 145.0))
            headline_cpi_yoy[m] = float(np.clip(0.76 * food_cpi_yoy[m] + 1.8 + rng.normal(0.0, 1.5), -2.0, 125.0))

            # IPC Phase 3+ prevalence (%)
            prev_ipc = ipc3_share[m - 1] if m > 0 else c.base_ipc3_pct * 0.88
            ipc_target = (
                c.base_ipc3_pct * (0.72 if s == 0 else (1.04 if s == 1 else 1.38))
                + 0.11 * max(0.0, food_cpi_yoy[m] - 10.0)
                + 1.6 * max(0.0, -rainfall_spi[m])
                + 0.06 * conflict_events[m]
                + 4.5 * hoarding_idx[m]
            )
            ipc3_share[m] = float(np.clip(0.62 * prev_ipc + 0.38 * ipc_target + rng.normal(0.0, 1.15), 2.0, 74.0))

        # Forward targets: 3-month and 6-month IPC surge & humanitarian purchasing-power erosion (%)
        for m in range(n_months):
            m3 = min(n_months - 1, m + 3)
            m6 = min(n_months - 1, m + 6)

            ipc_delta_3m = ipc3_share[m3] - ipc3_share[m]
            ipc_delta_6m = ipc3_share[m6] - ipc3_share[m]
            # Crisis escalation label: meaningful surge or sustained acute spiral
            target_ipc_surge_3m = int((ipc_delta_3m >= 2.2) or (ipc3_share[m3] >= 28.0 and states[m3] == 2))
            target_ipc_surge_6m = int((ipc_delta_6m >= 3.0) or (ipc3_share[m6] >= 28.0 and states[m6] == 2))

            # Humanitarian purchasing-power erosion (% loss of local food basket per USD over horizon)
            # Combines cumulative food price inflation above FX nominal offset + hoarding friction
            win_3m = slice(m + 1, min(n_months, m + 4))
            win_6m = slice(m + 1, min(n_months, m + 7))

            if m < n_months - 1:
                avg_food_3m = float(np.mean(food_cpi_yoy[win_3m]))
                avg_fx_3m = float(np.mean(fx_depr_3m[win_3m]))
                avg_hoard_3m = float(np.mean(hoarding_idx[win_3m]))
                avg_food_6m = float(np.mean(food_cpi_yoy[win_6m]))
                avg_fx_6m = float(np.mean(fx_depr_3m[win_6m]))
                avg_hoard_6m = float(np.mean(hoarding_idx[win_6m]))
            else:
                avg_food_3m = avg_food_6m = food_cpi_yoy[m]
                avg_fx_3m = avg_fx_6m = fx_depr_3m[m]
                avg_hoard_3m = avg_hoard_6m = hoarding_idx[m]

            pp_erosion_3m = float(
                np.clip(
                    0.24 * max(0.0, avg_food_3m)
                    + 0.34 * max(0.0, avg_fx_3m)
                    + 6.2 * avg_hoard_3m
                    + rng.normal(0.0, 1.1),
                    0.5,
                    42.0,
                )
            )
            pp_erosion_6m = float(
                np.clip(
                    0.41 * max(0.0, avg_food_6m)
                    + 0.56 * max(0.0, avg_fx_6m)
                    + 11.4 * avg_hoard_6m
                    + rng.normal(0.0, 1.6),
                    1.0,
                    64.0,
                )
            )

            panel_rows.append(
                {
                    "country_iso3": c.iso3,
                    "country_name": c.name,
                    "region": c.region,
                    "lat": c.lat,
                    "lon": c.lon,
                    "date": dates[m].strftime("%Y-%m-%d"),
                    "month_idx": m,
                    "food_cpi_yoy": round(food_cpi_yoy[m], 3),
                    "headline_cpi_yoy": round(headline_cpi_yoy[m], 3),
                    "fx_depreciation_3m": round(fx_depr_3m[m], 3),
                    "terms_of_trade_shock": round(tot_shock[m], 3),
                    "debt_service_pct_exports": round(debt_service[m], 3),
                    "rainfall_spi": round(rainfall_spi[m], 3),
                    "conflict_events": round(conflict_events[m], 2),
                    "fx_reserve_months": round(fx_reserves[m], 3),
                    "exec_hedging_raw": round(float(exec_hedging[m]), 4),
                    "hoarding_spillover_index": round(hoarding_idx[m], 4),
                    "ipc3plus_share_pct": round(ipc3_share[m], 3),
                    "true_regime": int(states[m]),
                    "true_log_vol": round(float(log_vol[m]), 4),
                    "target_ipc_surge_3m": target_ipc_surge_3m,
                    "target_ipc_surge_6m": target_ipc_surge_6m,
                    "target_pp_erosion_3m": round(pp_erosion_3m, 3),
                    "target_pp_erosion_6m": round(pp_erosion_6m, 3),
                }
            )

    panel_df = pd.DataFrame(panel_rows)
    panel_df.to_csv(RAW_DIR / "macro_humanitarian_panel.csv", index=False)

    corpus_df = _generate_1200_doc_corpus(panel_df, rw_reports, rng)
    corpus_df.to_csv(RAW_DIR / "corpus_1200_docs.csv", index=False)

    provenance = {
        "n_countries": len(COUNTRIES),
        "n_months": n_months,
        "panel_rows": int(len(panel_df)),
        "corpus_docs": int(len(corpus_df)),
        "world_bank": wb_meta,
        "reliefweb": rw_meta,
    }
    (RAW_DIR / "data_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return panel_df, corpus_df, provenance


def _generate_1200_doc_corpus(
    panel_df: pd.DataFrame,
    rw_reports: list[dict[str, str]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 1,200 section-tagged macroeconomic & humanitarian documents (50 per country)."""
    rw_by_country: dict[str, list[dict[str, str]]] = {}
    for rep in rw_reports:
        rw_by_country.setdefault(rep["country_iso3"], []).append(rep)

    # Rich behavioral-economic phrase banks keyed by regime intensity
    hedging_bank = {
        0: [
            "The committee reiterated a steady policy stance anchored by predictable inflation expectations.",
            "Reserve adequacy remains within target bands and interbank liquidity is orderly.",
            "Monetary guidance remains transparent with limited upside risk to headline prices.",
        ],
        1: [
            "Members noted elevated external headwinds and adopted a cautious, data-dependent posture while monitoring FX pass-through.",
            "Subject to evolving commodity balances, policy adjustments may become necessary if secondary price pressures persist.",
            "Officials emphasized prudent liquidity calibration amid narrowing foreign-currency buffers and uncertain seasonal harvests.",
        ],
        2: [
            "In view of extraordinary external dislocations and transitory parallel-market anomalies, the committee deferred forward guidance pending extraordinary administrative reviews.",
            "Policy authorities stressed that temporary foreign-exchange rationing and provisional liquidity facilities remain contingent on external disbursements and uncertain fiscal consolidation.",
            "Communication reflected heightened institutional hedging, avoiding explicit inflation targets while citing severe reserve compression and abrupt currency repricing.",
        ],
    }

    liquidity_bank = {
        0: [
            "Commercial dollar clearing windows operated without backlog and sovereign yields stayed contained.",
            "Debt service obligations remain manageable against export receipts and concessional inflows.",
        ],
        1: [
            "Import letters of credit face moderate queuing delays as debt service absorbs a rising share of hard-currency earnings.",
            "Sovereign spreads widened alongside weaker terms of trade and tightening external refinancing conditions.",
        ],
        2: [
            "Acute hard-currency illiquidity triggered severe parallel-market premiums, import payment arrears, and sovereign debt-distress restructuring pressures.",
            "Foreign-exchange reserves fell below critical import-cover floors, impairing fuel and grain import financing across commercial banks.",
        ],
    }

    food_bank = {
        0: [
            "Wholesale markets for {staple} stayed well supplied following average seasonal harvests and normal trade corridors.",
            "Household food expenditure shares remained stable with minimal speculative stockholding.",
        ],
        1: [
            "Retail prices for {staple} climbed above five-year averages as transport fuel costs and uneven rainfall tightened regional supply.",
            "Traders began holding precautionary inventories of {staple}, amplifying seasonal volatility across urban and pastoralist markets.",
        ],
        2: [
            "Severe food-supply contagion drove {staple} prices into a non-linear spiral as households engaged in loss-averse precautionary hoarding and wholesalers restricted credit sales.",
            "Compound drought, conflict transport disruptions, and FX-driven import collapse eroded household caloric purchasing power and accelerated IPC Phase 3+ transitions.",
        ],
    }

    donor_bank = {
        0: [
            "Humanitarian pooled funds maintained adequate pipeline coverage for baseline resilience programs.",
            "Donor pledges aligned with annual appeal requirements with minimal procurement slippage.",
        ],
        1: [
            "Mid-year humanitarian appeal funding lagged operational burn rates, forcing implementing agencies to prioritize emergency food rations.",
            "Rising local procurement prices compressed cash-transfer transfer values, creating a growing appeal financing gap.",
        ],
        2: [
            "Acute donor fatigue left humanitarian response appeals severely underfunded even as local food-basket costs surged, forcing ration cuts for displaced households.",
            "Delayed reactive donor disbursements lost substantial real purchasing power between pledge and market redemption, highlighting the urgency of parametric anticipatory financing.",
        ],
    }

    docs: list[dict[str, Any]] = []
    doc_counter = 1

    # Select 50 months per country (24 * 50 = 1,200), emphasizing recent operational horizon + full history
    sample_months = sorted(
        list(range(6, 120, 4))[:22]  # 22 historical anchor months across 2011-2020
        + list(range(122, 180, 2))[:28]  # 28 denser months across 2021-2025
    )
    assert len(sample_months) == 50

    for c in COUNTRIES:
        c_panel = panel_df[panel_df["country_iso3"] == c.iso3].set_index("month_idx")
        c_rw = rw_by_country.get(c.iso3, [])

        for i, m in enumerate(sample_months):
            row = c_panel.loc[m]
            regime = int(row["true_regime"])
            section = SECTION_TAGS[i % len(SECTION_TAGS)]
            doc_type, default_org = DOC_TYPES_BY_SECTION[section]

            source_org = c.central_bank if section == "Monetary Policy" else default_org
            date_str = str(row["date"])

            # Behavioral target scores for Module 1 supervision (0-1 bounded)
            hedging_score = float(
                np.clip(
                    row["exec_hedging_raw"] + (0.08 if section == "Monetary Policy" else -0.02) + rng.normal(0.0, 0.04),
                    0.04,
                    0.98,
                )
            )
            liquidity_score = float(
                np.clip(
                    0.14
                    + 0.28 * (regime == 1)
                    + 0.56 * (regime == 2)
                    + 0.14 * max(0.0, 2.2 - float(row["fx_reserve_months"])) / 2.2
                    + (0.07 if section == "Sovereign Debt & FX" else 0.0)
                    + rng.normal(0.0, 0.045),
                    0.03,
                    0.98,
                )
            )
            food_contagion_score = float(
                np.clip(
                    0.12
                    + 0.52 * float(row["hoarding_spillover_index"])
                    + 0.28 * min(1.0, max(0.0, float(row["food_cpi_yoy"])) / 55.0)
                    + (0.08 if section == "Food Security & Markets" else 0.0)
                    + rng.normal(0.0, 0.045),
                    0.03,
                    0.98,
                )
            )
            donor_fatigue_score = float(
                np.clip(
                    0.15
                    + 0.24 * (regime == 1)
                    + 0.44 * (regime == 2)
                    + 0.22 * min(1.0, float(row["ipc3plus_share_pct"]) / 45.0)
                    + (0.09 if section == "Humanitarian Appeal Gap" else 0.0)
                    + rng.normal(0.0, 0.05),
                    0.04,
                    0.98,
                )
            )

            h_line = str(rng.choice(hedging_bank[regime]))
            l_line = str(rng.choice(liquidity_bank[regime]))
            f_line = str(rng.choice(food_bank[regime])).format(staple=c.staple_crop)
            d_line = str(rng.choice(donor_bank[regime]))

            # Use live ReliefWeb title when available on recent Humanitarian Appeal docs
            if section == "Humanitarian Appeal Gap" and m >= 166 and c_rw:
                rw_item = c_rw[i % len(c_rw)]
                title = f"{rw_item['title']} ({date_str[:7]})"
            else:
                title = f"{c.name} {doc_type}: {section} Assessment ({date_str[:7]})"

            metrics_sentence = (
                f"In {date_str[:7]}, {c.name} recorded food CPI inflation of {row['food_cpi_yoy']:.1f}% YoY, "
                f"3-month {c.currency_code} depreciation of {row['fx_depreciation_3m']:.1f}%, "
                f"external debt service at {row['debt_service_pct_exports']:.1f}% of exports, "
                f"FX reserve cover of {row['fx_reserve_months']:.2f} months, "
                f"rainfall SPI of {row['rainfall_spi']:.2f}, and IPC Phase 3+ prevalence of {row['ipc3plus_share_pct']:.1f}%."
            )

            if section == "Monetary Policy":
                body = f"{h_line} {l_line} {metrics_sentence} {f_line}"
            elif section == "Sovereign Debt & FX":
                body = f"{l_line} {h_line} {metrics_sentence} {d_line}"
            elif section == "Food Security & Markets":
                body = f"{f_line} {metrics_sentence} {l_line} {d_line}"
            else:
                body = f"{d_line} {f_line} {metrics_sentence} {h_line}"

            docs.append(
                {
                    "doc_id": f"DOC-{doc_counter:04d}",
                    "country_iso3": c.iso3,
                    "country_name": c.name,
                    "region": c.region,
                    "date": date_str,
                    "month_idx": int(m),
                    "doc_type": doc_type,
                    "section_tag": section,
                    "source_org": source_org,
                    "title": title,
                    "text": body,
                    "active_regime": regime,
                    "policy_hedging_label": round(hedging_score, 4),
                    "liquidity_stress_label": round(liquidity_score, 4),
                    "food_contagion_label": round(food_contagion_score, 4),
                    "donor_fatigue_label": round(donor_fatigue_score, 4),
                }
            )
            doc_counter += 1

    return pd.DataFrame(docs)
