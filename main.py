import asyncio
from graph import graph, ChurnState


# ── Sample customer input ──────────────────────────────────────────────────────

SAMPLE_INPUT: ChurnState = {
    "customer_data": {
        "customer_id": "CUST-001",
        "name": "Acme Corp",
        "plan": "Enterprise",
        "last_activity_days": 45,          # > 30 → churn flagged
        "support_tickets": [
            {"id": "TKT-101", "issue": "Billing discrepancy", "status": "unresolved"},
            {"id": "TKT-102", "issue": "Feature not working",  "status": "resolved"},
        ],
        "product_usage": {
            "logins_last_30_days": 3,
            "features_used": ["dashboard"],
            "peak_usage_drop_pct": 72,
        },
        "payment_history": [
            {"month": "2025-11", "status": "on-time"},
            {"month": "2025-12", "status": "late"},
            {"month": "2026-01", "status": "late"},
        ],
    }
}

def print_section(title: str, content: str | None) -> None:
    if content:
        print(f"\n── {title} {'─' * (54 - len(title))}")
        print(content)


def print_results(state: ChurnState) -> None:
    cd = state["customer_data"]

    print("\n" + "=" * 60)
    print("  CHURN RISK ANALYSIS — RESULTS")
    print("=" * 60)

    print(f"\nCustomer      : {cd['name']} ({cd['customer_id']})")
    print(f"Plan          : {cd.get('plan', 'N/A')}")
    print(f"Churn Detected: {state.get('churn_detected')}")
    print(f"Confidence    : {state.get('confidence_score')}%")
    print(f"Route Taken   : {state.get('routing_path')}")

    print_section("Behavior Pattern",     state.get("behavior_pattern"))
    print_section("Support Interaction",  state.get("support_interaction"))
    print_section("Product Usage Drop",   state.get("product_usage_drop"))
    print_section("Financial Signals",    state.get("financial_signals"))
    print_section("Root Cause",           state.get("root_cause"))
    print_section("Prevention Strategy",  state.get("prevention_strategy"))
    print_section("Human Review",         state.get("human_review"))
    print_section("Deeper Investigation", state.get("deeper_investigation"))

    print("\n" + "=" * 60)


# ── Main ───────────────────────────────────────────────────────────────────────

async def main() -> None:
    print("=" * 60)
    print("  Churn Risk Analysis — LangGraph")
    print("=" * 60)
    print(f"\nAnalyzing customer: {SAMPLE_INPUT['customer_data']['name']} ...")

    final_state = await graph.ainvoke(SAMPLE_INPUT)
    print_results(final_state)


if __name__ == "__main__":
    asyncio.run(main())
