"""
tools.py - Plain Python: label lookup, seriousness guideline, validity rule.

Two kinds of functions live here:
  * TOOLS the agent may choose to call (search_drug_label, get_seriousness_criteria)
  * RULES that our code always runs itself (check_validity) - the LLM never controls these
"""

import json
from pathlib import Path

from google.genai import types

from schemas import Extraction

LABELS_PATH = Path(__file__).parent / "data" / "drug_labels.json"
DRUG_LABELS = json.loads(LABELS_PATH.read_text())


# =====================================================================
# Tools the agent can call
# =====================================================================
def search_drug_label(drug_name: str) -> dict:
    for name, label in DRUG_LABELS.items():
        if name.lower() == drug_name.strip().lower():
            return {"found": True, "drug": name, **label}
    return {"found": False, "drug": drug_name, "message": "Drug not in label repository"}


SERIOUSNESS_CRITERIA = {
    "death": "The patient died.",
    "life_threatening": "The report states or clearly implies the patient was at immediate risk of death "
                        "(e.g. needed resuscitation, intensive care, or had airway compromise).",
    "hospitalisation": "Required inpatient hospital admission (including overnight admission) "
                       "or prolonged an existing stay.",
    "disability": "Resulted in persistent or significant disability or incapacity.",
    "congenital_anomaly": "A birth defect in a child exposed to the drug.",
    "medically_important": "Use ONLY if none of the criteria above apply, but the event is still medically "
                           "significant (e.g. needed urgent treatment to prevent one of the above).",
}


def get_seriousness_criteria() -> dict:
    return {
        "rule": "An event is SERIOUS if ANY criterion applies. Several can apply at once. "
                "If none apply, the event is non-serious.",
        "criteria": SERIOUSNESS_CRITERIA,
    }


TOOLS_REGISTRY = {
    "search_drug_label": search_drug_label,
    "get_seriousness_criteria": get_seriousness_criteria,
}

S, T = types.Schema, types.Type
TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="search_drug_label",
        description="Look up a marketed drug's official label: indication and the adverse events already "
                    "listed (i.e. expected). Call once for EVERY suspect drug.",
        parameters=S(type=T.OBJECT,
                     properties={"drug_name": S(type=T.STRING, description="Drug name exactly as in the report")},
                     required=["drug_name"]),
    ),
    types.FunctionDeclaration(
        name="get_seriousness_criteria",
        description="Get the official regulatory criteria for deciding whether an event is serious.",
        parameters=S(type=T.OBJECT, properties={}),
    ),
]


def run_tool(name: str, args: dict) -> dict:
    """Execute a tool safely: errors come back as data so the agent can react."""
    func = TOOLS_REGISTRY.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'"}
    try:
        return func(**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# =====================================================================
# Rule run by OUR code (not offered to the LLM)
# =====================================================================
def check_validity(ex: Extraction) -> tuple[bool, list[str]]:
    """A case is valid only if all 4 minimum elements are present."""
    missing = []
    if not ex.patient_identifiable:
        missing.append("identifiable patient")
    if not ex.reporter_identifiable:
        missing.append("identifiable reporter")
    if not ex.suspect_drugs:
        missing.append("suspect drug")
    if not ex.adverse_event.strip():
        missing.append("adverse event")
    return len(missing) == 0, missing