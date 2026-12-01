"""Read-only loaders and schema normalisation for alarms and order extracts."""
from __future__ import annotations

import functools
import re

import pandas as pd

from . import config

_ALIASES = {"outlet_name": "dealer_name", "catalogue_item_price": "catalogue_price"}

KEY_COLS = ["k_email", "k_license", "k_sub", "k_ban", "k_addr", "k_dob", "k_dealer"]


def _clean(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    s = s.mask(s.eq("") | s.str.lower().eq("nan"))
    return s.str.upper()


def _digits(s: pd.Series) -> pd.Series:
    return _clean(s).str.replace(r"\.0+$", "", regex=True)


def normalize_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Rename schema variants, add normalised join keys (k_*) and the is_fraud label."""
    df = df.rename(columns={k: v for k, v in _ALIASES.items() if k in df.columns and v not in df.columns})
    out = df.copy()

    def col(name: str) -> pd.Series:
        if name in out.columns:
            return out[name]
        return pd.Series(pd.NA, index=out.index, dtype="string")

    out["k_email"] = _clean(col("email_address"))
    out["k_license"] = _clean(col("driver_license"))
    out["k_sub"] = _digits(col("subscriber_no"))
    out["k_ban"] = _digits(col("ban"))
    out["k_addr"] = _clean(col("shipping_address")).str.replace(r"\|CAN?$", "", regex=True)
    out["k_dob"] = _clean(col("date_of_birth")).str[:10]
    out["k_dealer"] = _clean(col("dealer_name"))
    # Same label definition as ModelBuildingPipeline.py
    sub = _clean(col("sub_frd")).eq("SUB FRAUD")
    ato = _clean(col("ato_frd")).eq("ACCOUNTTAKEOVER")
    out["is_fraud"] = (sub | ato).fillna(False).astype(int)
    return out


def _record(row: pd.Series) -> dict:
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


@functools.lru_cache(maxsize=1)
def load_alarms() -> pd.DataFrame:
    df = pd.read_csv(config.ALARMS_CSV, dtype={"sales_id": str})
    df = df.drop_duplicates("sales_id").set_index("sales_id", drop=False)
    return df


@functools.lru_cache(maxsize=1)
def load_orders() -> pd.DataFrame:
    """Orders for the alarm period (Jan 2026 extracts plus the known false-alarm extract)."""
    files = sorted(config.ALARM_ORDER_DIR.glob("*.csv")) + [config.FP_CSV]
    frames = []
    for f in files:
        if "sales_id" not in pd.read_csv(f, nrows=0).columns:
            continue
        frames.append(pd.read_csv(f, dtype=str, low_memory=False).rename(columns=_ALIASES))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("sales_id")
    return normalize_orders(df).set_index("sales_id", drop=False)


@functools.lru_cache(maxsize=1)
def load_false_alarm_orders() -> pd.DataFrame:
    return normalize_orders(pd.read_csv(config.FP_CSV, dtype=str, low_memory=False))


def get_alarm(sales_id: str) -> dict | None:
    df = load_alarms()
    return _record(df.loc[sales_id]) if sales_id in df.index else None


def get_order(sales_id: str) -> dict | None:
    df = load_orders()
    return _record(df.loc[sales_id]) if sales_id in df.index else None


def to_ts(v) -> pd.Timestamp | None:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    t = pd.to_datetime(str(v).replace(" UTC", ""), utc=True, errors="coerce")
    return None if pd.isna(t) else t


def account_age_days(order: dict) -> float | None:
    placed = to_ts(order.get("order_timestamp"))
    activated = to_ts(order.get("account_activation_timestamp")) or to_ts(order.get("first_activation_date"))
    if placed is None or activated is None:
        return None
    return (placed - activated).total_seconds() / 86400


def price_of(order: dict) -> float | None:
    v = pd.to_numeric(order.get("catalogue_price"), errors="coerce")
    return None if pd.isna(v) else float(v)


def _tok(prefix: str, v) -> str | None:
    if v is None or (not isinstance(v, str) and pd.isna(v)) or str(v).strip() == "":
        return None
    return prefix + "_" + re.sub(r"\W+", "_", str(v).strip().upper())[:60]


def case_text(order: dict) -> str:
    """Token string describing an order's non-identifying profile, used for similar-case retrieval."""
    age = account_age_days(order)
    age_b = None if age is None else "NEW30" if age < 30 else "NEW90" if age < 90 else "Y1" if age < 365 else "OLD"
    price = price_of(order)
    ts = to_ts(order.get("order_timestamp"))
    hour_b = None if ts is None else ("NIGHT", "MORNING", "AFTERNOON", "EVENING")[ts.hour // 6]
    postal = order.get("shipping_postal_code")
    parts = [
        _tok("ORD", order.get("ord_typ_cd")),
        _tok("BRAND", order.get("brand")),
        _tok("HANDSET", order.get("handset_model_prod")),
        _tok("DEALER", order.get("dealer_name")),
        _tok("CREDIT", order.get("credit_class")),
        _tok("ACCT", order.get("account_type")),
        _tok("PRICE", None if price is None else int(price // 200) * 200),
        _tok("AGE", age_b),
        _tok("HOUR", hour_b),
        _tok("REGION", postal[:1] if isinstance(postal, str) else None),
    ]
    return " ".join(p for p in parts if p)


def order_summary(order: dict) -> str:
    bits = [order.get("ord_typ_cd"), order.get("brand"), order.get("handset_model_prod"), order.get("dealer_name")]
    return " / ".join(str(b) for b in bits if b)
