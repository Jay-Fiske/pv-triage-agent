"""
Step 3: The agent loop (ReAct: Reason -> Act -> Observe -> repeat).

Step 2 handled exactly ONE tool call. Here the model can call tools as many
times as it needs (several in parallel, or one after another) until it decides
it has enough information to give a final answer. That loop is the agent.
"""

import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 6  # safety limit: the agent may never loop forever

with open("data/drug_labels.json") as f:
    DRUG_LABELS = json.load(f)


# =====================================================================
# TOOLS (plain Python functions)
# =====================================================================
def search_drug_label(drug_name: str) -> dict:
    """Look up a drug's label. Case-insensitive."""
    for name, label in DRUG_LABELS.items():
        if name.lower() == drug_name.strip().lower():
            return {"found": True, "drug": name, **label}
    return {"found": False, "drug": drug_name, "message": "Drug not in label repository"}


def check_case_validity(
    has_identifiable_patient: bool,
    has_identifiable_reporter: bool,
    suspect_drug: str,
    adverse_event: str,
) -> dict:
    """Deterministic rule: a case is valid only if all 4 minimum elements are present."""
    missing = []
    if not has_identifiable_patient:
        missing.append("identifiable patient")
    if not has_identifiable_reporter:
        missing.append("identifiable reporter")
    if not suspect_drug.strip():
        missing.append("suspect drug")
    if not adverse_event.strip():
        missing.append("adverse event")
    return {"valid": len(missing) == 0, "missing_elements": missing}


def get_seriousness_criteria() -> dict:
    """Returns the regulatory seriousness criteria (our mini 'guideline document')."""
    return {
        "rule": "An event is SERIOUS if ANY of these criteria apply. Several can apply at once.",
        "criteria": {
            "death": "The patient died.",
            "life_threatening": "Patient was at real risk of dying at the time of the event.",
            "hospitalisation": "Required inpatient hospital admission or prolonged an existing stay.",
            "disability": "Resulted in persistent or significant disability or incapacity.",
            "congenital_anomaly": "A birth defect in a child exposed to the drug.",
            "medically_important": "Not covered above, but judged medically significant (e.g. needed intervention to prevent one of the above).",
        },
    }


TOOLS_REGISTRY = {
    "search_drug_label": search_drug_label,
    "check_case_validity": check_case_validity,
    "get_seriousness_criteria": get_seriousness_criteria,
}


# =====================================================================
# TOOL DECLARATIONS (what the model sees)
# =====================================================================
S = types.Schema
T = types.Type

declarations = [
    types.FunctionDeclaration(
        name="search_drug_label",
        description="Look up a marketed drug's official label: its indication and the adverse "
                    "events already listed (expected). Call once per suspect drug.",
        parameters=S(type=T.OBJECT,
                     properties={"drug_name": S(type=T.STRING, description="Brand name of the drug")},
                     required=["drug_name"]),
    ),
    types.FunctionDeclaration(
        name="check_case_validity",
        description="Check whether a report has the 4 minimum elements of a valid safety case. "
                    "Call this FIRST, after reading the report. Pass empty strings for anything missing.",
        parameters=S(type=T.OBJECT, properties={
            "has_identifiable_patient": S(type=T.BOOLEAN, description="True if at least one of age, sex or initials is given"),
            "has_identifiable_reporter": S(type=T.BOOLEAN, description="True if the reporter is identifiable/contactable (doctor, patient, relative...)"),
            "suspect_drug": S(type=T.STRING, description="Suspect drug name, or empty string"),
            "adverse_event": S(type=T.STRING, description="Adverse event, or empty string"),
        }, required=["has_identifiable_patient", "has_identifiable_reporter", "suspect_drug", "adverse_event"]),
    ),
    types.FunctionDeclaration(
        name="get_seriousness_criteria",
        description="Get the official regulatory criteria for deciding whether an event is serious.",
        parameters=S(type=T.OBJECT, properties={}),
    ),
]

SYSTEM_INSTRUCTION = """You are a pharmacovigilance case-triage assistant used by drug-safety professionals.
You are NOT talking to patients: never give medical advice.

For each adverse-event report:
1. Call check_case_validity. If the case is invalid, stop and list the missing elements.
2. Call get_seriousness_criteria and decide which criteria apply (zero, one or several).
3. Call search_drug_label for EVERY suspect drug and decide if the event is listed (expected) or not.
   Match by medical meaning, not exact words.
4. Base every conclusion only on the report and tool results. Never invent facts.

Final answer format (short):
VALID: yes/no (missing: ...)
SERIOUS: yes/no - criteria: [...]
EXPECTED: per drug, yes/no with the matching label term
REASONING: 2-3 lines quoting the report as evidence"""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[types.Tool(function_declarations=declarations)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0,
)


# =====================================================================
# THE AGENT LOOP
# =====================================================================
def run_tool(call) -> dict:
    """Execute one tool call safely. Errors are returned as data, never crash the loop."""
    func = TOOLS_REGISTRY.get(call.name)
    if func is None:
        return {"error": f"Unknown tool '{call.name}'"}
    try:
        return func(**(call.args or {}))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_agent(report: str) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=f"Triage this report:\n\n{report}")])]

    for step in range(1, MAX_STEPS + 1):
        response = client.models.generate_content(model=MODEL, contents=contents, config=config)
        contents.append(response.candidates[0].content)          # remember what the model said

        # No tool requested -> the model is done. This is the loop's exit.
        if not response.function_calls:
            print(f"  [step {step}] final answer")
            return response.text

        # The model may request SEVERAL tools in one turn (parallel calls).
        result_parts = []
        for call in response.function_calls:
            result = run_tool(call)
            print(f"  [step {step}] ACT: {call.name}({dict(call.args or {})})")
            print(f"           OBSERVE: {result}")
            result_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))

        # All results of this turn go back together in ONE message.
        contents.append(types.Content(role="user", parts=result_parts))

    # Hit the step limit without an answer: do NOT guess. Hand over to a human.
    return "ESCALATE: agent did not finish within the step limit - route to human review."


if __name__ == "__main__":
    reports = {
        "Case A (valid, two drugs, serious)": (
            "Reported by Dr. R. Mehta, neurologist. A 34-year-old woman taking Neurovane 200 mg "
            "and Cardiolex 5 mg developed a widespread blistering rash with skin peeling two weeks "
            "after starting Neurovane. She was admitted to the burns unit for 6 days."
        ),
        "Case B (invalid)": (
            "Saw a post online saying some blood pressure pill makes people feel weird."
        ),
    }
    for title, report in reports.items():
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        print(run_agent(report))