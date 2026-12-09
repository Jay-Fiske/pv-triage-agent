"""
Step 1: First contact with Gemini.
  Part A - list the models your API key can use
  Part B - a plain text call
  Part C - a structured (JSON) call validated by Pydantic
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ---------- Setup ----------
load_dotenv()  # reads GEMINI_API_KEY (and optional GEMINI_MODEL) from .env
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ---------- Part A: which models can I use? ----------
print("=== Models that support generateContent ===")
for m in client.models.list():
    actions = m.supported_actions or []
    if "generateContent" in actions:
        print(m.name)
print(f"\nUsing model: {MODEL}\n")


# ---------- Part B: plain text call ----------
print("=== Plain text call ===")
response = client.models.generate_content(
    model=MODEL,
    contents="In two sentences, what is pharmacovigilance?",
)
print(response.text, "\n")


# ---------- Part C: structured output ----------
# We describe the shape we want as a Pydantic class.
class AdverseEventExtraction(BaseModel):
    suspect_drug: str = Field(description="Name of the drug suspected of causing the event")
    adverse_event: str = Field(description="The medical event the patient experienced")
    patient_age: int | None = Field(description="Age in years, or null if not mentioned")
    hospitalized: bool = Field(description="True if the patient was admitted to hospital")


report = (
    "A 58-year-old man started Cardiolex 10 mg daily for blood pressure. "
    "Three days later he developed severe swelling of the lips and tongue "
    "and was admitted to the emergency ward overnight."
)

print("=== Structured call ===")
response = client.models.generate_content(
    model=MODEL,
    contents=f"Extract the adverse event details from this report:\n\n{report}",
    config=types.GenerateContentConfig(
        response_mime_type="application/json",   # force JSON, not prose
        response_schema=AdverseEventExtraction,  # force THIS shape
        temperature=0,                           # same input -> (nearly) same output
    ),
)

print("Raw JSON text :", response.text)
case: AdverseEventExtraction = response.parsed  # already a Python object
print("Parsed object :", case)
print("Drug          :", case.suspect_drug)
print("Hospitalized? :", case.hospitalized)