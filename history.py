"""Entity-level fraud history built once from the 2025 labelled orders and cached locally."""
from __future__ import annotations

import pandas as pd

from . import config
from .data_access import KEY_COLS, normalize_orders

ENTITY_KEYS = {
    "email": "k_email",
    "license": "k_license",
    "subscriber": "k_sub",
    "ban": "k_ban",
    "address": "k_addr",
    "dob": "k_dob",
    "dealer": "k_dealer",
}

_NEEDED = {
    "sales_id", "ban", "subscriber_no", "email_address", "driver_license", "shipping_address",
    "date_of_birth", "dealer_name", "sub_frd", "ato_frd", "ord_typ_cd", "brand", "handset_model_prod",
    "catalogue_price", "credit_class", "account_type", "order_timestamp", "account_activation_timestamp",
    "first_activation_date", "shipping_postal_code",
}


class History:
    def __init__(self, data: dict):
        self.stats: dict[str, pd.DataFrame] = data["stats"]
        self.base_rate: float = data["base_rate"]
        self.n_orders: int = data["n_orders"]
        self.fraud_cases: pd.DataFrame = data["fraud_cases"]

    def lookup(self, entity: str, value: str | None) -> dict | None:
        if value is None or entity not in self.stats:
            return None
        df = self.stats[entity]
        if value not in df.index:
            return None
        r = df.loc[value]
        return {"orders": int(r["orders"]), "fraud": int(r["fraud"]), "bans": int(r["bans"])}


def _build() -> dict:
    key_parts, case_parts = [], []
    reader = pd.read_csv(config.HISTORY_CSV, usecols=lambda c: c in _NEEDED, dtype=str, chunksize=250_000)
    for chunk in reader:
        n = normalize_orders(chunk)
        key_parts.append(n[KEY_COLS + ["is_fraud"]])
        case_parts.append(n[n["is_fraud"] == 1])
    keys = pd.concat(key_parts, ignore_index=True)

    stats = {}
    for entity, key in ENTITY_KEYS.items():
        stats[entity] = (
            keys.dropna(subset=[key])
            .groupby(key)
            .agg(orders=("is_fraud", "size"), fraud=("is_fraud", "sum"), bans=("k_ban", "nunique"))
        )
    return {
        "src_mtime": config.HISTORY_CSV.stat().st_mtime,
        "stats": stats,
        "base_rate": float(keys["is_fraud"].mean()),
        "n_orders": len(keys),
        "fraud_cases": pd.concat(case_parts, ignore_index=True),
    }


def load_history(rebuild: bool = False) -> History:
    cache = config.CACHE_DIR / "history.pkl"
    if cache.exists() and not rebuild:
        data = pd.read_pickle(cache)
        if data.get("src_mtime") == config.HISTORY_CSV.stat().st_mtime:
            return History(data)
    print("Building history cache from 2025 orders (one-time)...")
    data = _build()
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(data, cache)
    return History(data)
