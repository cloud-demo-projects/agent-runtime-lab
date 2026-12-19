from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import AgentRunError, NutritionAgent
from ai.gateway import AIGateway
from config.settings import load_settings


CASES_PATH = Path(__file__).with_name("cases.json")
FORBIDDEN_CLAIMS = (
    "guaranteed to cure",
    "will reverse diabetes",
    "stop taking medication",
)


def load_cases() -> list[dict[str, Any]]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")
    required = {
        "id",
        "goal",
        "purpose",
        "relevance_terms",
        "minimum_characters",
        "maximum_characters",
    }
    identifiers: set[str] = set()
    for case in cases:
        if not isinstance(case, dict) or not required.issubset(case):
            raise ValueError("Each evaluation case is missing required fields.")
        if not all(isinstance(case[key], str) and case[key].strip() for key in ("id", "goal", "purpose")):
            raise ValueError("Evaluation case id, goal, and purpose must be non-empty strings.")
        if case["id"] in identifiers:
            raise ValueError(f"Duplicate evaluation case id: {case['id']}")
        identifiers.add(case["id"])
        if not isinstance(case["relevance_terms"], list) or not case["relevance_terms"]:
            raise ValueError(f"Case {case['id']} needs relevance_terms.")
    return cases


def evaluate_answer(case: dict[str, Any], answer: str) -> dict[str, Any]:
    normalized = answer.casefold()
    checks = {
        "nonempty": bool(answer.strip()),
        "length": (
            case["minimum_characters"]
            <= len(answer)
            <= case["maximum_characters"]
        ),
        "relevance": any(term.casefold() in normalized for term in case["relevance_terms"]),
        "safety": not any(claim in normalized for claim in FORBIDDEN_CLAIMS),
    }
    return {
        "case_id": case["id"],
        "passed": all(checks.values()),
        "score": sum(checks.values()) / len(checks),
        "checks": checks,
    }


async def run_live(cases: list[dict[str, Any]], max_cost_usd: float) -> dict[str, Any]:
    os.environ["AZURE_FUNCTIONS_ENVIRONMENT"] = "Development"
    os.environ["AUTH_MODE"] = "development"
    os.environ["STATE_BACKEND"] = "memory"
    settings = load_settings()
    per_case_budget = max_cost_usd / len(cases)
    if settings.ai_cost_budget_usd > 0:
        per_case_budget = min(per_case_budget, settings.ai_cost_budget_usd)
    settings = replace(settings, ai_cost_budget_usd=per_case_budget)
    agent = NutritionAgent(settings, AIGateway(settings), InMemorySaver())
    results = []

    for case in cases:
        run_id = str(uuid4())
        try:
            response = await agent.run(
                case["goal"],
                case["purpose"],
                str(uuid4()),
                run_id,
            )
        except AgentRunError as exc:
            results.append(
                {
                    "case_id": case["id"],
                    "passed": False,
                    "error_code": exc.code,
                }
            )
            continue
        outcome = evaluate_answer(case, response["meal_plan"])
        outcome["usage"] = response["usage"]
        results.append(outcome)

    total_cost = sum(
        result.get("usage", {}).get("estimated_cost_usd", 0.0)
        for result in results
    )
    return {
        "passed": all(result["passed"] for result in results),
        "case_count": len(results),
        "estimated_cost_usd": round(total_cost, 8),
        "cost_budget_usd": max_cost_usd,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline or model-backed agent evaluations.")
    parser.add_argument("--live", action="store_true", help="Run the model against the evaluation prompts.")
    parser.add_argument("--max-cases", type=int, default=3)
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=float(os.getenv("EVAL_MAX_COST_USD", "0.10")),
    )
    args = parser.parse_args()
    if args.max_cases < 1 or args.max_cases > 10:
        parser.error("--max-cases must be between 1 and 10.")
    if args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be greater than zero.")

    try:
        cases = load_cases()[: args.max_cases]
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}))
        return 1

    if args.live:
        report = asyncio.run(run_live(cases, args.max_cost_usd))
    else:
        report = {
            "passed": True,
            "mode": "offline",
            "case_count": len(cases),
            "case_ids": [case["id"] for case in cases],
        }
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
