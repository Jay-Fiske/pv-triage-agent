"""
schemas_v2.py - Every data shape (v2: TriageResult also stores the report text).

The LLM is forced to answer in these shapes, and Pydantic validates them.
"""

from typing import Literal
from pydantic import BaseModel, Field

SeriousnessCriterion = Literal[
    "death", "life_threatening", "hospitalisation",
    "disability", "congenital_anomaly", "medically_important",
]


# ---------- Stage 1 output: facts pulled from the report ----------
class Extraction(BaseModel):
    patient_identifiable: bool = Field(description="True if at least one of the patient's age, sex or initials is stated")
    patient_age: int | None = Field(description="Age in years, or null if not stated")
    patient_sex: Literal["male", "female", "unknown"]
    patient_evidence: str = Field(description="EXACT quote from the report that identifies the patient, or empty string")

    reporter_identifiable: bool = Field(
        description="True if a real, contactable reporter is named or described (doctor, pharmacist, "
                    "patient, relative). Anonymous internet posts or hearsay do NOT count."
    )
    reporter_type: Literal["healthcare_professional", "consumer", "unknown"]
    reporter_evidence: str = Field(description="EXACT quote from the report that identifies the reporter, or empty string")

    suspect_drugs: list[str] = Field(
        description="Specific drug names only (brand or generic). Vague descriptions such as "
                    "'a blood pressure pill' are NOT drug names - return an empty list for those."
    )
    adverse_event: str = Field(description="The adverse event in the reporter's words, or empty string")
    event_evidence: str = Field(description="EXACT quote from the report describing the event, or empty string")
    outcome: str = Field(description="Outcome if stated (recovered, ongoing, died ...), otherwise 'unknown'")


# ---------- Stage 3 output: the agent's medical assessment ----------
class DrugExpectedness(BaseModel):
    drug: str
    label_found: bool = Field(description="True if search_drug_label found this drug")
    expected: bool = Field(description="True ONLY if the event is listed on this drug's label (match by medical meaning)")
    matching_label_term: str = Field(description="The exact term copied from the label that matches the event, or empty string")


class Assessment(BaseModel):
    seriousness_criteria: list[SeriousnessCriterion] = Field(description="Every criterion that applies; empty list if non-serious")
    seriousness_evidence: str = Field(description="EXACT quote from the report that supports seriousness, or empty string")
    expectedness: list[DrugExpectedness] = Field(description="One entry per suspect drug")
    reasoning: str = Field(description="2-3 sentences explaining the assessment")


# ---------- Final output of the whole pipeline ----------
class TriageResult(BaseModel):
    case_id: str
    report: str
    valid: bool
    missing_elements: list[str]
    extraction: Extraction | None
    assessment: Assessment | None
    serious: bool | None
    expected: bool | None
    urgency: Literal["high", "medium", "low", "not_assessed"]
    confidence: Literal["high", "low"]
    flags: list[str]
    route: Literal["follow_up_queue", "human_review", "fast_track_review", "auto_process"]
    route_reason: str
    tool_trace: list[dict]