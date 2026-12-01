"""Paths, thresholds and evidence weights. All source data is read-only."""
import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
CACHE_DIR = PKG_DIR / ".cache"

ALARMS_CSV = ROOT / "All_Pred_fraud_with_reason_code.csv"
ALARM_ORDER_DIR = ROOT / "POC Sample Files"
FP_CSV = ROOT / "Support_All_transactions_Extract_FP_false_alarms.csv"
HISTORY_CSV = ROOT / "merged_orders_2025.csv"
FEATURE_EXPLANATION_CSV = ROOT / "Feature Explanation.csv"
EDA_NOTES_TXT = ROOT / "Work" / "EDA-Key-Findings-Sample-Reference.txt"

# Optional OpenAI-compatible endpoint (OpenAI, Azure gateway, Ollama /v1, vLLM...). Unset = rule-based mode.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# Verdict thresholds on the summed evidence weight.
FRAUD_SCORE_MIN = 4.0
FALSE_ALARM_SCORE_MAX = 1.0

MODEL_LABEL_WEIGHT = {
    "CONFIRMED_FRAUD": 1.5,
    "HIGH_SUSPICION_INSPECT": 1.0,
    "LOW_SUSPICION_REVIEW": 0.0,
}

# (entity, key column, display name, weight when linked to prior fraud)
LINK_CHECKS = [
    ("subscriber", "k_sub", "subscriber number", 3.0),
    ("ban", "k_ban", "BAN", 3.0),
    ("license", "k_license", "driver licence", 3.0),
    ("email", "k_email", "email address", 2.0),
    ("address", "k_addr", "shipping address", 2.0),
    ("dob", "k_dob", "date of birth", 0.5),
]

DEALER_MIN_ORDERS = 30
HIGH_PRICE = 1500.0
