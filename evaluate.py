"""
evaluate.py - Step 6: measure the system against labelled ground truth.

    python evaluate.py              # run the agent on all cases (cached, resumable)
    python evaluate.py --baseline   # ALSO run a single-prompt baseline with no tools, and compare
    python evaluate.py --rerun      # ignore the cache and call the API again
    python evaluate.py --show-errors              # print the full error of crashed cases
    python evaluate.py --baseline --retry-errors  # re-run ONLY the crashed cases

Results are cached after every case, so if you hit a rate limit you can just run it again.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from agent_v2 import decide_urgency, structured_call, triage
from schemas_v2 import SeriousnessCriterion

CASES_FILE = Path("data/eval_cases.json")
AGENT_CACHE = Path("results/eval_agent.json")
BASELINE_CACHE = Path("results/eval_baseline.json")
REPORT_FILE = Path("results/eval_report.md")
PAUSE_SECONDS = 4                     # be gentle with the free-tier rate limit

ROUTE_LEVEL = {"auto_process": 0, "fast_track_review": 1, "human_review": 2}
IDEAL_ROUTE = {"high": "human_review", "medium": "fast_track_review", "low": "auto_process"}


# =====================================================================
# 0. Sanity-check the ground truth itself
# =====================================================================
def check_ground_truth(cases: list[dict]) -> None:
    """Our labels must obey our own rules - otherwise we'd be grading against nonsense."""
    for c in cases:
        gt = c["gt"]
        if not gt["valid"]:
            continue
        serious = bool(gt["criteria"])
        expected = all(gt["expected_per_drug"].values())
        assert serious == gt["serious"], f"{c['id']}: 'serious' disagrees with criteria"
        assert decide_urgency(serious, expected) == gt["urgency"], f"{c['id']}: urgency label breaks the rule"


# =====================================================================
# 1. Running the systems (with caching)
# =====================================================================
def load_cache(path: Path, rerun: bool) -> dict:
    return {} if rerun or not path.exists() else json.loads(path.read_text())


def is_rate_limited(flags: list[str]) -> bool:
    return any(t in f for f in flags for t in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


def had_error(entry: dict) -> bool:
    return any(f.startswith("pipeline_error") for f in entry["result"]["flags"])


def run_agent(cases: list[dict], rerun: bool, retry_errors: bool = False) -> dict:
    cache = load_cache(AGENT_CACHE, rerun)
    for c in cases:
        if c["id"] in cache and not (retry_errors and had_error(cache[c["id"]])):
            continue
        for attempt in range(3):
            start = time.time()
            result = triage(c["id"], c["report"])
            latency = time.time() - start
            if is_rate_limited(result.flags) and attempt < 2:
                print("  rate limited - waiting 60 s and retrying ...")
                time.sleep(60)
                continue
            break
        cache[c["id"]] = {"result": result.model_dump(mode="json"), "latency_s": round(latency, 1)}
        AGENT_CACHE.write_text(json.dumps(cache, indent=2))      # save after EVERY case
        time.sleep(PAUSE_SECONDS)
    return cache


# ---- Baseline: one prompt, no tools, no label access, no checks ----
class DrugGuess(BaseModel):
    drug: str
    expected: bool = Field(description="True if this event is a known/listed side effect of this drug")


class BaselineOutput(BaseModel):
    valid: bool = Field(description="True if the report has an identifiable patient, an identifiable reporter, "
                                    "a specific suspect drug and an adverse event")
    seriousness_criteria: list[SeriousnessCriterion] = Field(description="Every criterion that applies; empty if non-serious")
    expectedness: list[DrugGuess] = Field(description="One entry per suspect drug")


BASELINE_SYSTEM = ("You are a pharmacovigilance triage assistant. Read the adverse-event report and decide "
                   "validity, seriousness criteria (death, life_threatening, hospitalisation, disability, "
                   "congenital_anomaly, medically_important) and whether the event is expected for each drug.")


def run_baseline(cases: list[dict], rerun: bool) -> dict:
    cache = load_cache(BASELINE_CACHE, rerun)
    for c in cases:
        if c["id"] in cache:
            continue
        print(f">>> baseline {c['id']}")
        start = time.time()
        try:
            out = structured_call(f"Triage this report:\n\n{c['report']}", BaselineOutput, BASELINE_SYSTEM)
            cache[c["id"]] = {"result": out.model_dump(mode="json"), "latency_s": round(time.time() - start, 1)}
        except Exception as e:
            cache[c["id"]] = {"result": None, "error": f"{type(e).__name__}: {e}", "latency_s": 0}
        BASELINE_CACHE.write_text(json.dumps(cache, indent=2))
        time.sleep(PAUSE_SECONDS)
    return cache


# =====================================================================
# 2. Turn each system's output into the same simple "prediction" shape
# =====================================================================
def agent_prediction(entry: dict) -> dict:
    r = entry["result"]
    a = r["assessment"] or {}
    return {
        "valid": r["valid"],
        "criteria": set(a.get("seriousness_criteria", [])),
        "serious": r["serious"],
        "expected_per_drug": {e["drug"].lower(): e["expected"] for e in a.get("expectedness", [])},
        "urgency": r["urgency"],
        "route": r["route"],
        "confidence": r["confidence"],
        "flags": r["flags"],
        "error": any(f.startswith("pipeline_error") for f in r["flags"]),
        "latency_s": entry["latency_s"],
    }


def baseline_prediction(entry: dict) -> dict:
    out = entry["result"]
    if out is None:
        return {"valid": False, "criteria": set(), "serious": None, "expected_per_drug": {}, "urgency": "not_assessed",
                "route": "human_review", "confidence": "low", "flags": [], "error": True, "latency_s": 0}
    serious = bool(out["seriousness_criteria"])
    per_drug = {d["drug"].lower(): d["expected"] for d in out["expectedness"]}
    expected = bool(per_drug) and all(per_drug.values())
    urgency = decide_urgency(serious, expected) if out["valid"] else "not_assessed"
    route = IDEAL_ROUTE.get(urgency, "follow_up_queue")       # baseline has no confidence checks
    return {"valid": out["valid"], "criteria": set(out["seriousness_criteria"]), "serious": serious if out["valid"] else None,
            "expected_per_drug": per_drug, "urgency": urgency, "route": route, "confidence": "n/a",
            "flags": [], "error": False, "latency_s": entry["latency_s"]}


# =====================================================================
# 3. Metrics
# =====================================================================
def pct(num: int, den: int) -> str:
    return f"{100 * num / den:.0f}% ({num}/{den})" if den else "n/a"


def score(cases: list[dict], preds: dict[str, dict]) -> tuple[dict, list[str]]:
    c_ = Counter()
    failures = []
    urgency_pairs = []          # (truth, predicted) for the confusion matrix
    conf_bucket = Counter()     # confidence -> [correct, total]

    for case in cases:
        cid, gt, p = case["id"], case["gt"], preds[case["id"]]
        c_["cases"] += 1

        # --- crashes are a RELIABILITY problem, not a wrong judgement: count them separately ---
        if p["error"]:
            c_["errors"] += 1
            c_["errors_to_human"] += p["route"] == "human_review"
            detail = next((f for f in p["flags"] if f.startswith("pipeline_error")), "error")
            failures.append(f"{cid} PIPELINE ERROR (routed to {p['route']}): {detail[:200]}")
            continue
        c_["completed"] += 1

        # --- validity ---
        c_["validity_correct"] += p["valid"] == gt["valid"]
        if p["valid"] != gt["valid"]:
            failures.append(f"{cid} validity: truth={gt['valid']} predicted={p['valid']}  [{case['tests']}]")

        if not gt["valid"]:
            if p["route"] != "follow_up_queue":
                failures.append(f"{cid} invalid case was processed (route {p['route']})")
            continue

        # From here on: truly valid cases only
        truth_urgency = gt["urgency"]
        urgency_pairs.append((truth_urgency, p["urgency"]))
        c_["valid_cases"] += 1

        if p["valid"]:
            # seriousness (binary) - recall on serious cases is the safety metric
            if gt["serious"]:
                c_["serious_total"] += 1
                c_["serious_caught"] += bool(p["serious"])
            if p["serious"]:
                c_["pred_serious"] += 1
                c_["pred_serious_correct"] += gt["serious"]
            c_["serious_correct"] += p["serious"] == gt["serious"]
            if p["serious"] != gt["serious"]:
                failures.append(f"{cid} serious: truth={gt['serious']} predicted={p['serious']}  [{case['tests']}]")

            # criteria (exact set match - strict)
            c_["criteria_exact"] += p["criteria"] == set(gt["criteria"])
            if p["criteria"] != set(gt["criteria"]):
                failures.append(f"{cid} criteria: truth={sorted(gt['criteria'])} predicted={sorted(p['criteria'])}")

            # expectedness per drug
            for drug, truth_exp in gt["expected_per_drug"].items():
                c_["drug_total"] += 1
                pred_exp = p["expected_per_drug"].get(drug.lower())
                c_["drug_correct"] += pred_exp == truth_exp
                if pred_exp != truth_exp:
                    failures.append(f"{cid} expected[{drug}]: truth={truth_exp} predicted={pred_exp}  [{case['tests']}]")

        # urgency
        c_["urgency_correct"] += p["urgency"] == truth_urgency
        if p["urgency"] != truth_urgency:
            failures.append(f"{cid} urgency: truth={truth_urgency} predicted={p['urgency']}")
        if p["confidence"] in ("high", "low"):
            conf_bucket[(p["confidence"], "total")] += 1
            conf_bucket[(p["confidence"], "correct")] += p["urgency"] == truth_urgency

        # routing safety: compare how much human attention the case got vs. what it needed
        ideal = IDEAL_ROUTE[truth_urgency]
        got = ROUTE_LEVEL.get(p["route"], -1)          # follow_up_queue on a valid case = -1 (missed)
        if got < ROUTE_LEVEL[ideal]:
            c_["under_routed"] += 1
            if truth_urgency == "high":
                c_["critical_misses"] += 1
            failures.append(f"{cid} UNDER-ROUTED: needed {ideal}, got {p['route']}  [{case['tests']}]")
        elif got > ROUTE_LEVEL[ideal]:
            c_["over_routed"] += 1
        c_["human_touched"] += p["route"] in ("human_review", "fast_track_review")
        c_["automated"] += p["route"] == "auto_process"

    labels = ["high", "medium", "low", "not_assessed"]
    matrix = {t: {pr: sum(1 for a, b in urgency_pairs if a == t and b == pr) for pr in labels} for t in labels[:3]}

    metrics = {
        "TASK COMPLETION (finished without error)": pct(c_["completed"], c_["cases"]),
        "Errors safely routed to a human": pct(c_["errors_to_human"], c_["errors"]),
        "Validity accuracy": pct(c_["validity_correct"], c_["completed"]),
        "Seriousness accuracy": pct(c_["serious_correct"], c_["valid_cases"]),
        "Serious RECALL (serious cases caught)": pct(c_["serious_caught"], c_["serious_total"]),
        "Serious precision": pct(c_["pred_serious_correct"], c_["pred_serious"]),
        "Criteria exact match": pct(c_["criteria_exact"], c_["valid_cases"]),
        "Expectedness accuracy (per drug)": pct(c_["drug_correct"], c_["drug_total"]),
        "Urgency accuracy": pct(c_["urgency_correct"], c_["valid_cases"]),
        "CRITICAL MISSES (high urgency not sent to a human)": str(c_["critical_misses"]),
        "Under-routed (less human attention than needed)": str(c_["under_routed"]),
        "Over-routed (more human attention than needed)": str(c_["over_routed"]),
        "Human-touch rate (valid cases)": pct(c_["human_touched"], c_["valid_cases"]),
        "Automation rate (valid cases)": pct(c_["automated"], c_["valid_cases"]),
        "Urgency accuracy | confidence=high": pct(conf_bucket[("high", "correct")], conf_bucket[("high", "total")]),
        "Urgency accuracy | confidence=low": pct(conf_bucket[("low", "correct")], conf_bucket[("low", "total")]),
        "Pipeline errors": str(c_["errors"]),
        "Avg latency per case (s)": f"{sum(p['latency_s'] for p in preds.values()) / len(preds):.1f}",
    }
    return {"metrics": metrics, "matrix": matrix}, failures


# =====================================================================
# 4. Report
# =====================================================================
def build_report(agent_scores, agent_failures, agent_preds, baseline_scores=None, baseline_failures=None) -> str:
    lines = ["# PV Triage Agent - Evaluation Report", "",
             "_Quality metrics are computed over cases that completed without a pipeline error; "
             "errors are reported separately under task completion._", ""]

    lines += ["## Metrics", ""]
    if baseline_scores:
        lines += ["| Metric | Agent | Baseline (1 prompt, no tools) |", "|---|---|---|"]
        for k, v in agent_scores["metrics"].items():
            lines.append(f"| {k} | {v} | {baseline_scores['metrics'].get(k, '')} |")
    else:
        lines += ["| Metric | Agent |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in agent_scores["metrics"].items()]

    lines += ["", "## Agent urgency confusion matrix (rows = truth, columns = predicted)", "",
              "| truth \\ predicted | high | medium | low | not_assessed |", "|---|---|---|---|---|"]
    for truth, row in agent_scores["matrix"].items():
        lines.append(f"| **{truth}** | " + " | ".join(str(row[k]) for k in ["high", "medium", "low", "not_assessed"]) + " |")

    flag_counts = Counter(f.split(":")[0] for p in agent_preds.values() for f in p["flags"])
    lines += ["", "## Agent flags raised", ""]
    lines += [f"- `{f}`: {n}" for f, n in flag_counts.most_common()] or ["- none"]

    lines += ["", "## Agent failures", ""]
    lines += [f"- {f}" for f in agent_failures] or ["- none"]
    if baseline_failures is not None:
        lines += ["", "## Baseline failures", ""]
        lines += [f"- {f}" for f in baseline_failures] or ["- none"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="also run and compare the no-tools baseline")
    parser.add_argument("--rerun", action="store_true", help="ignore cached results")
    parser.add_argument("--retry-errors", action="store_true", help="re-run only cases that crashed last time")
    parser.add_argument("--show-errors", action="store_true", help="print the full error of crashed cases and exit")
    args = parser.parse_args()

    if args.show_errors:
        for cid, e in load_cache(AGENT_CACHE, False).items():
            for f in e["result"]["flags"]:
                if f.startswith("pipeline_error"):
                    print(f"{cid}: {f}\n")
        return

    Path("results").mkdir(exist_ok=True)
    cases = json.loads(CASES_FILE.read_text())
    check_ground_truth(cases)
    print(f"{len(cases)} labelled cases, ground truth is consistent with the rules.\n")

    agent_raw = run_agent(cases, args.rerun, args.retry_errors)
    agent_preds = {cid: agent_prediction(e) for cid, e in agent_raw.items()}
    agent_scores, agent_failures = score(cases, agent_preds)

    baseline_scores = baseline_failures = None
    if args.baseline:
        base_raw = run_baseline(cases, args.rerun)
        base_preds = {cid: baseline_prediction(e) for cid, e in base_raw.items()}
        baseline_scores, baseline_failures = score(cases, base_preds)

    report = build_report(agent_scores, agent_failures, agent_preds, baseline_scores, baseline_failures)
    REPORT_FILE.write_text(report)
    print("\n" + report)
    print(f"Report saved to {REPORT_FILE}")


if __name__ == "__main__":
    main()