"""CLI. Run from the Telus folder:

    python -m FraudInvestigationAgents.main --top 3
    python -m FraudInvestigationAgents.main --sales-id ES2308124008 --json out.json
    python -m FraudInvestigationAgents.main --evaluate 200

Set LLM_BASE_URL, LLM_MODEL (and LLM_API_KEY) to enable LLM narratives; otherwise rule-based mode is used.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from .data_access import load_alarms, load_orders
from .orchestrator import Orchestrator, format_report, to_dict


def evaluate(orch: Orchestrator, n: int) -> None:
    """Compare verdicts against the later-labelled outcome for alarms whose order is available."""
    orders = load_orders()
    ids = [s for s in load_alarms()["sales_id"] if s in orders.index]
    ids = list(orders.loc[ids].sample(n=min(n, len(ids)), random_state=0).index)
    table: Counter = Counter()
    for sid in ids:
        st = orch.investigate(sid)
        table[(st.verdict["verdict"], "FRAUD" if st.order["is_fraud"] == 1 else "NOT_FRAUD")] += 1
    print(f"Evaluated {len(ids)} alarms")
    for verdict in ("LIKELY_FRAUD", "NEEDS_REVIEW", "LIKELY_FALSE_ALARM"):
        f, nf = table[(verdict, "FRAUD")], table[(verdict, "NOT_FRAUD")]
        print(f"  {verdict:<20} fraud={f:<5} not_fraud={nf:<5}")


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-agent RAG fraud alarm investigation")
    p.add_argument("--sales-id", nargs="+", help="alarm sales_id(s) to investigate")
    p.add_argument("--top", type=int, help="investigate the N highest-scoring alarms")
    p.add_argument("--evaluate", type=int, help="score N random alarms against labelled outcomes")
    p.add_argument("--json", help="write full results to this JSON file")
    p.add_argument("--show-outcome", action="store_true", help="print the labelled outcome (evaluation only)")
    p.add_argument("--rebuild-history", action="store_true")
    args = p.parse_args()

    orch = Orchestrator(rebuild_history=args.rebuild_history)
    print(f"Mode: {'LLM + rules' if orch.llm_enabled else 'rule-based (no LLM configured)'}")
    if args.evaluate:
        evaluate(orch, args.evaluate)
        return

    ids = args.sales_id or (orch.top_alarm_ids(args.top) if args.top else [])
    if not ids:
        p.error("provide --sales-id, --top or --evaluate")
    results = [orch.investigate(s) for s in ids]
    for st in results:
        print(format_report(st, args.show_outcome), end="\n\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump([to_dict(st) for st in results], f, indent=2, default=str)


if __name__ == "__main__":
    main()
