"""
agent_v2.py - The PV triage pipeline (v2: stores report text for the review console).

    report
      │
      ▼
 [1] EXTRACT        LLM, structured output        -> Extraction
      │
 [2] VALIDITY       code rule                     -> invalid? -> follow_up_queue
      │
 [3] ASSESS         AGENT LOOP with tools         -> Assessment
      │             (labels + seriousness criteria)
 [4] CHECKS         code: grounding / consistency -> flags -> confidence
      │
 [5] URGENCY+ROUTE  code rules                    -> TriageResult

The order of stages is fixed in code. Only stage 3 is agentic.
"""

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from schemas_v2 import Assessment, Extraction, TriageResult
from tools import TOOL_DECLARATIONS, check_validity, run_tool, search_drug_label

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 6

TRANSIENT_CODES = {429, 500, 503, 504}   # rate limit / server overloaded / timeout -> worth retrying
RETRY_WAITS = [5, 15, 45]                # exponential backoff, in seconds


# =====================================================================
# Helpers
# =====================================================================
def generate(**kwargs):
    """generate_content with retries for TRANSIENT errors only.
    Permanent errors (bad request, model not found ...) are raised immediately."""
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            return client.models.generate_content(**kwargs)
        except errors.APIError as e:
            if e.code not in TRANSIENT_CODES or attempt == len(RETRY_WAITS):
                raise
            wait = RETRY_WAITS[attempt]
            print(f"    transient error {e.code} - retrying in {wait}s (attempt {attempt + 1}/{len(RETRY_WAITS)})")
            time.sleep(wait)


def structured_call(prompt: str, schema, system: str):
    """One LLM call whose answer must match `schema`. Raises if it doesn't."""
    response = generate(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0,
        ),
    )
    if response.parsed is not None:
        return response.parsed
    return schema.model_validate_json(response.text)  # raises ValidationError if malformed


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .,;:'\"")


def is_grounded(quote: str, report: str) -> bool:
    """True if the quote really appears in the report (catches hallucinated evidence)."""
    return bool(quote.strip()) and _norm(quote) in _norm(report)


# =====================================================================
# Stage 1 - Extraction (single structured LLM call)
# =====================================================================
EXTRACT_SYSTEM = (
    "You extract facts from adverse-event reports for drug-safety professionals. "
    "Use ONLY what the report states; never guess. "
    "All *_evidence fields must be EXACT quotes copied character-for-character from the report."
)


def extract(report: str) -> Extraction:
    return structured_call(f"Extract the case facts from this report:\n\n{report}", Extraction, EXTRACT_SYSTEM)


# =====================================================================
# Stage 3 - Assessment (the agent loop)
# =====================================================================
ASSESS_SYSTEM = """You are a pharmacovigilance assessment agent used by drug-safety professionals.
Never give medical advice.
Use your tools: get_seriousness_criteria once, and search_drug_label for EVERY suspect drug.
Match events to label terms by medical meaning, not exact wording.
When you have all the information, reply with a short plain-text note of your conclusions
(seriousness criteria + evidence, and expectedness per drug with the matching label term)."""

agent_config = types.GenerateContentConfig(
    system_instruction=ASSESS_SYSTEM,
    tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0,
)


def run_assessment_agent(report: str, ex: Extraction) -> tuple[str, list[dict], bool]:
    """ReAct loop. Returns (agent notes, tool trace, hit_step_limit)."""
    task = (
        f"REPORT:\n{report}\n\n"
        f"Suspect drugs: {ex.suspect_drugs}\nAdverse event: {ex.adverse_event}\n\n"
        "Assess seriousness and expectedness."
    )
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]
    trace = []

    for step in range(1, MAX_STEPS + 1):
        response = generate(model=MODEL, contents=contents, config=agent_config)
        contents.append(response.candidates[0].content)

        if not response.function_calls:
            return response.text or "", trace, False

        parts = []
        for call in response.function_calls:
            args = dict(call.args or {})
            result = run_tool(call.name, args)
            trace.append({"step": step, "tool": call.name, "args": args, "result": result})
            print(f"    [step {step}] {call.name}({args})")
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=parts))

    return "", trace, True


FINALIZE_SYSTEM = (
    "You convert a pharmacovigilance agent's investigation into a final structured assessment. "
    "Use ONLY the report, the tool results and the agent's notes. "
    "seriousness_evidence must be an EXACT quote from the report. "
    "matching_label_term must be copied exactly from the drug's listed_adverse_events."
)


def finalize_assessment(report: str, ex: Extraction, notes: str, trace: list[dict]) -> Assessment:
    """Turn the agent's free-text conclusion + evidence into a validated Assessment."""
    prompt = (
        f"REPORT:\n{report}\n\n"
        f"TOOL RESULTS:\n{json.dumps(trace, indent=1)}\n\n"
        f"AGENT NOTES:\n{notes}\n\n"
        f"Give one expectedness entry for each of these suspect drugs: {ex.suspect_drugs}"
    )
    return structured_call(prompt, Assessment, FINALIZE_SYSTEM)


# =====================================================================
# Stage 4 - Code checks that decide confidence
# =====================================================================
def run_checks(report: str, ex: Extraction, a: Assessment, trace: list[dict], hit_limit: bool) -> list[str]:
    flags = []

    # Is the evidence really in the report? (hallucination check)
    if not is_grounded(ex.event_evidence, report):
        flags.append("event_evidence_not_in_report")
    if ex.patient_identifiable and not is_grounded(ex.patient_evidence, report):
        flags.append("patient_evidence_not_in_report")
    if ex.reporter_identifiable and not is_grounded(ex.reporter_evidence, report):
        flags.append("reporter_evidence_not_in_report")
    if a.seriousness_criteria and not is_grounded(a.seriousness_evidence, report):
        flags.append("seriousness_evidence_not_in_report")

    # Did the agent do its job?
    if hit_limit:
        flags.append("agent_hit_step_limit")
    looked_up = {t["args"].get("drug_name", "").lower() for t in trace if t["tool"] == "search_drug_label"}
    assessed = {e.drug.lower() for e in a.expectedness}
    for drug in ex.suspect_drugs:
        if drug.lower() not in looked_up:
            flags.append(f"label_not_checked:{drug}")
        if drug.lower() not in assessed:
            flags.append(f"expectedness_missing:{drug}")

    # Is every "expected" claim backed by a real label term?
    for e in a.expectedness:
        if not e.label_found:
            flags.append(f"drug_not_in_repository:{e.drug}")
        if e.expected:
            terms = [t.lower() for t in search_drug_label(e.drug).get("listed_adverse_events", [])]
            if e.matching_label_term.lower() not in terms:
                flags.append(f"claimed_label_term_not_on_label:{e.drug}")

    return flags


# =====================================================================
# Stage 5 - Urgency and routing rules
# =====================================================================
def decide_urgency(serious: bool, expected: bool) -> str:
    if serious and not expected:
        return "high"     # serious + unexpected -> 15-day expedited report
    if serious:
        return "medium"
    return "low"


def decide_route(urgency: str, confidence: str) -> tuple[str, str]:
    if urgency == "high":
        return "human_review", "Serious and unexpected: always reviewed by a human"
    if confidence == "low":
        return "human_review", "Automatic checks raised flags"
    if urgency == "medium":
        return "fast_track_review", "Serious but expected, all checks passed"
    return "auto_process", "Non-serious, all checks passed (random audit sample)"


# =====================================================================
# The full pipeline
# =====================================================================
def triage(case_id: str, report: str) -> TriageResult:
    print(f"\n>>> {case_id}")
    trace: list[dict] = []
    try:
        # [1] Extract
        print("  [1] extracting ...")
        ex = extract(report)

        # [2] Validity (code)
        valid, missing = check_validity(ex)
        if not valid:
            return TriageResult(
                case_id=case_id, report=report, valid=False, missing_elements=missing, extraction=ex, assessment=None,
                serious=None, expected=None, urgency="not_assessed", confidence="high", flags=[],
                route="follow_up_queue", route_reason=f"Missing: {', '.join(missing)}", tool_trace=[],
            )

        # [3] Agent assessment
        print("  [3] agent assessing ...")
        notes, trace, hit_limit = run_assessment_agent(report, ex)
        assessment = finalize_assessment(report, ex, notes, trace)

        # [4] Checks
        flags = run_checks(report, ex, assessment, trace, hit_limit)
        confidence = "low" if flags else "high"

        # [5] Urgency + route
        serious = len(assessment.seriousness_criteria) > 0
        # Conservative: unexpected for ANY suspect drug -> treat case as unexpected
        expected = bool(assessment.expectedness) and all(e.expected for e in assessment.expectedness)
        urgency = decide_urgency(serious, expected)
        route, reason = decide_route(urgency, confidence)

        return TriageResult(
            case_id=case_id, report=report, valid=True, missing_elements=[], extraction=ex, assessment=assessment,
            serious=serious, expected=expected, urgency=urgency, confidence=confidence, flags=flags,
            route=route, route_reason=reason, tool_trace=trace,
        )

    except Exception as e:
        # Anything breaks -> never guess, hand to a human
        return TriageResult(
            case_id=case_id, report=report, valid=False, missing_elements=[], extraction=None, assessment=None,
            serious=None, expected=None, urgency="not_assessed", confidence="low",
            flags=[f"pipeline_error: {type(e).__name__}: {e}"],
            route="human_review", route_reason="Pipeline error", tool_trace=trace,
        )


# =====================================================================
# Demo
# =====================================================================
DEMO_CASES = {
    "A_neurovane_sjs": (
        "Reported by Dr. R. Mehta, neurologist. A 34-year-old woman taking Neurovane 200 mg and Cardiolex 5 mg "
        "developed a widespread blistering rash with skin peeling two weeks after starting Neurovane. "
        "She was admitted to the burns unit for 6 days."
    ),
    "B_invalid": "Saw a post online saying some blood pressure pill makes people feel weird.",
    "C_glucorin_nausea": (
        "Mrs. S.K., aged 61, called our patient helpline: since starting Glucorin last month she has had "
        "mild nausea most mornings. No other problems and she is continuing the medicine."
    ),
    "D_cardiolex_swelling": (
        "Pharmacist A. Rao reports that a 58-year-old man on Cardiolex 10 mg developed swelling of the lips "
        "and tongue on day 3 of treatment and was admitted overnight for observation. He has recovered."
    ),
}

if __name__ == "__main__":
    results = [triage(cid, rep) for cid, rep in DEMO_CASES.items()]

    print("\n" + "=" * 90)
    for r in results:
        criteria = r.assessment.seriousness_criteria if r.assessment else []
        print(f"{r.case_id:22} valid={r.valid!s:5} serious={r.serious!s:5} {criteria}  expected={r.expected!s:5} "
              f"urgency={r.urgency:12} conf={r.confidence:4} -> {r.route}")
        if r.flags:
            print(f"{'':22} flags: {r.flags}")
        if r.missing_elements:
            print(f"{'':22} missing: {r.missing_elements}")

    Path("results").mkdir(exist_ok=True)
    out = Path("results/v2_results.json")
    out.write_text(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    print(f"\nFull audit log saved to {out}")