"""
review.py - Step 5: the human-in-the-loop review console.

Reads the agent's results, builds the review queue, lets a human act on each case,
and logs every decision (the audit trail).

    python review.py                  # normal run (10% audit of auto-processed cases)
    python review.py --audit-rate 1   # audit EVERY auto-processed case (to try the flow)
"""

import argparse
import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from agent_v2 import decide_urgency

RESULTS_FILE = Path("results/v2_results.json")
LOG_FILE = Path("results/review_log.jsonl")      # one JSON line per human decision
STATUS_FILE = Path("results/case_status.json")   # where every case ended up

CRITERIA = ["death", "life_threatening", "hospitalisation", "disability",
            "congenital_anomaly", "medically_important"]
REJECT_REASONS = {"1": "duplicate of an existing case", "2": "not an adverse event", "3": "other"}
QUEUE_PRIORITY = {"high": 0, "medium": 1, "low": 2, "not_assessed": 3}


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def ask(prompt: str, options: list[str]) -> str:
    while True:
        answer = input(prompt).strip().lower()
        if answer in options:
            return answer
        print(f"   please type one of: {', '.join(options)}")


def snapshot(r: dict) -> dict:
    """The fields a reviewer can confirm or change."""
    a = r["assessment"] or {}
    return {
        "seriousness_criteria": list(a.get("seriousness_criteria", [])),
        "expected_per_drug": {e["drug"]: e["expected"] for e in a.get("expectedness", [])},
        "serious": r["serious"],
        "expected": r["expected"],
        "urgency": r["urgency"],
    }


def log_decision(entry: dict) -> None:
    entry["timestamp"] = datetime.now(timezone.utc).isoformat()
    with LOG_FILE.open("a") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------
# Display one case: the agent's DRAFT, with its evidence
# ---------------------------------------------------------------------
def show_case(r: dict, queue_reason: str) -> None:
    ex, a = r["extraction"] or {}, r["assessment"] or {}
    print("\n" + "=" * 80)
    print(f"CASE {r['case_id']}   |   queue reason: {queue_reason}")
    print("=" * 80)
    print(f"REPORT:\n  {r['report']}\n")
    print(f"Reporter : {ex.get('reporter_type')}  ->  \"{ex.get('reporter_evidence')}\"")
    print(f"Patient  : age={ex.get('patient_age')}, sex={ex.get('patient_sex')}  ->  \"{ex.get('patient_evidence')}\"")
    print(f"Drugs    : {ex.get('suspect_drugs')}")
    print(f"Event    : {ex.get('adverse_event')}  ->  \"{ex.get('event_evidence')}\"")
    print("-" * 80)
    print(f"SERIOUS  : {r['serious']}  {a.get('seriousness_criteria')}  ->  \"{a.get('seriousness_evidence')}\"")
    for e in a.get("expectedness", []):
        term = f"matches label term '{e['matching_label_term']}'" if e["expected"] else "not on label"
        print(f"EXPECTED : {e['drug']}: {e['expected']}  ({term})")
    print(f"URGENCY  : {r['urgency']}      CONFIDENCE: {r['confidence']}")
    if r["flags"]:
        print(f"FLAGS    : {r['flags']}")
    print(f"AGENT    : {a.get('reasoning')}")
    print("-" * 80)


# ---------------------------------------------------------------------
# Edit: the reviewer corrects the agent's assessment
# ---------------------------------------------------------------------
def edit_case(r: dict) -> dict:
    a = r["assessment"]
    print("\nSeriousness criteria (Enter = keep current):")
    for i, c in enumerate(CRITERIA, 1):
        mark = "x" if c in a["seriousness_criteria"] else " "
        print(f"  [{mark}] {i}. {c}")
    # Strict input: only Enter, 0, or valid numbers. Anything else is re-asked, NEVER guessed.
    while True:
        raw = input("New criteria numbers, comma-separated (0 = none, Enter = keep): ").strip()
        if raw == "":
            break
        if raw == "0":
            a["seriousness_criteria"] = []
            break
        parts = [p.strip() for p in raw.split(",")]
        if all(p.isdigit() and 1 <= int(p) <= len(CRITERIA) for p in parts):
            a["seriousness_criteria"] = [CRITERIA[int(p) - 1] for p in dict.fromkeys(parts)]
            break
        print(f"   invalid input '{raw}'. Type numbers 1-{len(CRITERIA)} separated by commas, 0, or just Enter.")

    for e in a["expectedness"]:
        current = "y" if e["expected"] else "n"
        ans = ask(f"Expected for {e['drug']}? (currently {current}) [y/n/Enter]: ", ["y", "n", ""])
        if ans:
            e["expected"] = ans == "y"

    # Re-apply the SAME rules the pipeline uses, on the corrected values
    r["serious"] = len(a["seriousness_criteria"]) > 0
    r["expected"] = bool(a["expectedness"]) and all(e["expected"] for e in a["expectedness"])
    r["urgency"] = decide_urgency(r["serious"], r["expected"])
    return r


def changed_fields(before: dict, after: dict) -> dict:
    return {k: {"agent": before[k], "human": after[k]} for k in before if before[k] != after[k]}


def is_downgrade(before: dict, after: dict) -> bool:
    """True if a human edit LOWERS the risk of a case (the dangerous direction)."""
    less_urgent = QUEUE_PRIORITY[after["urgency"]] > QUEUE_PRIORITY[before["urgency"]]
    lost_seriousness = bool(before["serious"]) and not after["serious"]
    return less_urgent or lost_seriousness


def final_status(r: dict) -> str:
    if r["urgency"] == "high":
        return "approved -> safety database -> EXPEDITED 15-day regulatory report"
    return "approved -> safety database"


# ---------------------------------------------------------------------
# Main review session
# ---------------------------------------------------------------------
def main(audit_rate: float) -> None:
    results = json.loads(RESULTS_FILE.read_text())
    rng = random.Random(42)              # fixed seed -> the same audit sample every run
    status: dict[str, str] = {}
    queue: list[tuple[dict, str]] = []

    # ---- Build the queue ----
    for r in results:
        if r["route"] in ("human_review", "fast_track_review"):
            queue.append((r, r["route_reason"]))
        elif r["route"] == "auto_process":
            if rng.random() < audit_rate:
                queue.append((r, "Random audit sample (human ON the loop)"))
            else:
                status[r["case_id"]] = "processed automatically"
        elif r["route"] == "follow_up_queue":
            status[r["case_id"]] = f"on hold: follow-up needed ({', '.join(r['missing_elements'])})"

    queue.sort(key=lambda item: QUEUE_PRIORITY[item[0]["urgency"]])   # most urgent first
    print(f"\n{len(queue)} case(s) need review. {len(results) - len(queue)} handled without review.")
    if not queue:
        print("Nothing to review. Try: python review.py --audit-rate 1")

    reviewer = input("Reviewer name: ").strip() or "reviewer"

    # ---- Review each case ----
    for r, queue_reason in queue:
        show_case(r, queue_reason)
        before = snapshot(r)
        entry = {"case_id": r["case_id"], "reviewer": reviewer, "queue_reason": queue_reason,
                 "agent_confidence": r["confidence"], "agent_flags": r["flags"]}

        while True:   # loop so a discarded edit returns the reviewer to the action prompt
            action = ask("[a]pprove  [e]dit  [f]ollow-up  [r]eject  > ", ["a", "e", "f", "r"])
            if action != "e":
                break

            original = copy.deepcopy(r)
            r = edit_case(r)
            after = snapshot(r)
            changes = changed_fields(before, after)
            print("\n   Changes:")
            for field, diff in changes.items():
                print(f"     {field}: {diff['agent']}  ->  {diff['human']}")
            if not changes:
                print("     (none)")

            justification = ""
            if is_downgrade(before, after):
                print(f"\n   WARNING: this edit LOWERS the risk of the case "
                      f"(urgency {before['urgency']} -> {after['urgency']}, serious {before['serious']} -> {after['serious']}).")
                if ask("   Confirm this downgrade? [y/n] > ", ["y", "n"]) == "n":
                    r = original
                    print("   Edit discarded. Back to the action menu.")
                    continue
                while not justification:
                    justification = input("   Justification (required): ").strip()

            entry.update(action="edit", agent_output=before, final=after, changes=changes,
                         downgrade=bool(justification), justification=justification)
            status[r["case_id"]] = final_status(r) + "  (edited by reviewer)"
            print(f"   urgency now: {r['urgency']}")
            break

        if action == "a":
            entry.update(action="approve", agent_output=before, final=before, changes={})
            status[r["case_id"]] = final_status(r)

        elif action == "e":
            pass  # already handled inside the loop above

        elif action == "f":
            note = input("What information is needed from the reporter? ").strip()
            entry.update(action="follow_up", agent_output=before, note=note)
            status[r["case_id"]] = f"on hold: follow-up requested ({note})"

        else:
            choice = ask("Reason: 1) duplicate  2) not an adverse event  3) other  > ", list(REJECT_REASONS))
            reason = REJECT_REASONS[choice]
            if choice == "3":
                reason = input("Describe the reason: ").strip() or "other"
            entry.update(action="reject", agent_output=before, note=reason)
            status[r["case_id"]] = f"archived (not reportable): {reason}"   # kept, never deleted

        log_decision(entry)

    # ---- Summary ----
    STATUS_FILE.write_text(json.dumps(status, indent=2))
    print("\n" + "=" * 80 + "\nWHERE EVERY CASE ENDED UP\n" + "=" * 80)
    for cid, s in status.items():
        print(f"{cid:24} {s}")
    print(f"\nDecisions logged to {LOG_FILE}  |  statuses saved to {STATUS_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-rate", type=float, default=0.10,
                        help="Fraction of auto-processed cases sent for a random human audit")
    main(parser.parse_args().audit_rate)