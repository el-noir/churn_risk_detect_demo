# START
#   ↓
# Detect Churn Event
#   ↓
# Aggregate Customer Data
#   ↓
# Behavior Pattern Analysis
#   ↓
# Support Interaction Analysis
#   ↓
# Product Usage Drop Detection
#   ↓
# Financial Signals Check
#   ↓
# Root Cause Hypothesis Generator
#   ↓
# Confidence Scoring
#   ↓
# Branch:
#    ├── High Confidence → Log & Recommend Action (generateStrategy)
#    ├── Medium → Human Review
#    └── Low → Deeper Investigation Subgraph
#   ↓
# Prevention Strategy Generator
#   ↓
# Update Risk Model
#   ↓
# END

import os
import random
from typing import Any, Optional
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)


class ChurnState(TypedDict, total=False):
    customer_data: dict[str, Any]
    behavior_pattern: str
    support_interaction: str
    product_usage_drop: str
    financial_signals: str
    root_cause: str
    confidence_score: int
    prevention_strategy: str
    human_review: str
    deeper_investigation: str
    routing_path: str          
    churn_detected: bool


def detect_churn_event(state: ChurnState) -> ChurnState:
    """Flag whether a churn event is present based on last_activity."""
    customer_data = state.get("customer_data", {})
    threshold = 30  # days inactive
    last_activity = customer_data.get("last_activity_days", 0)
    churn_detected = last_activity > threshold
    return {"churn_detected": churn_detected}


async def aggregate_customer_data(state: ChurnState) -> ChurnState:
    """
    In a real system this would call CRM / support / product / financial APIs.
    Here we enrich the state with placeholder data so the rest of the graph works.
    """
    customer_data = state.get("customer_data", {})
    enriched = {
        **customer_data,
        "crm_status": "at-risk",
        "support_tickets": customer_data.get("support_tickets", []),
        "product_usage": customer_data.get("product_usage", {}),
        "payment_history": customer_data.get("payment_history", []),
    }
    return {"customer_data": enriched}


async def behavior_pattern_analysis(state: ChurnState) -> ChurnState:
    insight = await llm.ainvoke(
        f"Analyze this customer behavior for churn patterns: {state.get('customer_data')}"
    )
    return {"behavior_pattern": insight.content}


async def analyze_support_interactions(state: ChurnState) -> ChurnState:
    support_data = state.get("customer_data", {}).get("support_tickets", [])
    insight = await llm.ainvoke(
        f"Analyze customer support tickets and determine frustration or unresolved issues: {support_data}"
    )
    return {"support_interaction": insight.content}


async def detect_product_usage_drop(state: ChurnState) -> ChurnState:
    usage = state.get("customer_data", {}).get("product_usage", {})
    insight = await llm.ainvoke(
        f"Identify any significant product usage drop from this data: {usage}"
    )
    return {"product_usage_drop": insight.content}


async def check_financial_signals(state: ChurnState) -> ChurnState:
    payment_history = state.get("customer_data", {}).get("payment_history", [])
    late_payments = sum(1 for p in payment_history if p.get("status") == "late")
    return {"financial_signals": f"Late payments: {late_payments}"}


async def root_cause_hypothesis_generator(state: ChurnState) -> ChurnState:
    cause = await llm.ainvoke(
        f"Determine the likely root cause of churn based on:\n"
        f"Behavior: {state.get('behavior_pattern')}\n"
        f"Support: {state.get('support_interaction')}\n"
        f"Product Usage: {state.get('product_usage_drop')}\n"
        f"Financial: {state.get('financial_signals')}"
    )
    return {"root_cause": cause.content}


def confidence_and_routing(state: ChurnState) -> ChurnState:
    """Assign a confidence score and decide the next branch."""
    confidence = random.randint(0, 100)
    if confidence > 70:
        path = "generate_strategy"
    elif confidence > 30:
        path = "human_review"
    else:
        path = "investigate_deeper"
    return {"confidence_score": confidence, "routing_path": path}


async def generate_strategy(state: ChurnState) -> ChurnState:
    strategy = await llm.ainvoke(
        f"Suggest an actionable retention strategy based on this root cause:\n{state.get('root_cause')}"
    )
    return {"prevention_strategy": strategy.content}


async def human_review(state: ChurnState) -> ChurnState:
    review = await llm.ainvoke(
        f"Review customer data and root cause. Is the churn risk valid?\n"
        f"Customer: {state.get('customer_data')}\nRoot cause: {state.get('root_cause')}"
    )
    return {"human_review": review.content}


async def investigate_deeper(state: ChurnState) -> ChurnState:
    deeper = await llm.ainvoke(
        f"Investigate deeper into the customer data to surface the root cause:\n"
        f"{state.get('customer_data')}"
    )
    return {"deeper_investigation": deeper.content}


# ── Conditional edge ──────────────────────────────────────────────────────────

def route_by_confidence(state: ChurnState) -> str:
    """Return the name of the next node based on routing_path."""
    return state.get("routing_path", "investigate_deeper")


# ── Build the graph ───────────────────────────────────────────────────────────

workflow = StateGraph(ChurnState)

workflow.add_node("detect_churn_event",            detect_churn_event)
workflow.add_node("aggregate_customer_data",        aggregate_customer_data)
workflow.add_node("behavior_pattern_analysis",      behavior_pattern_analysis)
workflow.add_node("analyze_support_interactions",   analyze_support_interactions)
workflow.add_node("detect_product_usage_drop",      detect_product_usage_drop)
workflow.add_node("check_financial_signals",        check_financial_signals)
workflow.add_node("root_cause_hypothesis_generator",root_cause_hypothesis_generator)
workflow.add_node("confidence_and_routing",         confidence_and_routing)
workflow.add_node("generate_strategy",              generate_strategy)
workflow.add_node("human_review",                   human_review)
workflow.add_node("investigate_deeper",             investigate_deeper)

# Linear edges
workflow.set_entry_point("detect_churn_event")
workflow.add_edge("detect_churn_event",             "aggregate_customer_data")
workflow.add_edge("aggregate_customer_data",         "behavior_pattern_analysis")
workflow.add_edge("behavior_pattern_analysis",       "analyze_support_interactions")
workflow.add_edge("analyze_support_interactions",    "detect_product_usage_drop")
workflow.add_edge("detect_product_usage_drop",       "check_financial_signals")
workflow.add_edge("check_financial_signals",         "root_cause_hypothesis_generator")
workflow.add_edge("root_cause_hypothesis_generator", "confidence_and_routing")

# Conditional branch
workflow.add_conditional_edges(
    "confidence_and_routing",
    route_by_confidence,
    {
        "generate_strategy":  "generate_strategy",
        "human_review":       "human_review",
        "investigate_deeper": "investigate_deeper",
    },
)

# All branches converge at END
workflow.add_edge("generate_strategy",  END)
workflow.add_edge("human_review",       END)
workflow.add_edge("investigate_deeper", END)

graph = workflow.compile()

