"""
Step 2: Tool calling (function calling), done by hand.

Flow for ONE question:
  1. We send: question + description of our tool
  2. Model replies: either a final answer, OR "please call search_drug_label(drug_name=...)"
  3. If it asked for the tool, WE run the Python function
  4. We send the tool's result back
  5. Model writes the final answer using that result
"""

import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# ---------- The "repository" of drug labels ----------
with open("data/drug_labels.json") as f:
    DRUG_LABELS = json.load(f)


# ---------- 1. The real Python function (the tool) ----------
def search_drug_label(drug_name: str) -> dict:
    """Look up a drug's official label. Case-insensitive."""
    for name, label in DRUG_LABELS.items():
        if name.lower() == drug_name.strip().lower():
            return {"found": True, "drug": name, **label}
    return {"found": False, "drug": drug_name, "message": "Drug not in label repository"}


# ---------- 2. The tool's DESCRIPTION (this is all the model ever sees) ----------
search_drug_label_decl = types.FunctionDeclaration(
    name="search_drug_label",
    description=(
        "Look up the official label of a marketed drug. Returns its indication and the "
        "list of adverse events already listed (i.e. expected) on the label. "
        "Use this whenever you need to know whether a side effect is expected for a drug."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "drug_name": types.Schema(type=types.Type.STRING, description="Brand name of the drug"),
        },
        required=["drug_name"],
    ),
)

# Maps the name the model asks for -> the Python function we actually run
TOOLS_REGISTRY = {"search_drug_label": search_drug_label}

config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=[search_drug_label_decl])],
    # The SDK can call tools for us automatically. We switch that OFF to see every step.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0,
)


def ask(question: str) -> str:
    print(f"\nUSER: {question}")
    # Conversation history: a list of messages we keep appending to
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]

    # ---- Call 1: model decides whether it needs the tool ----
    response = client.models.generate_content(model=MODEL, contents=contents, config=config)

    if not response.function_calls:
        print("MODEL: (answered directly, no tool needed)")
        return response.text

    # ---- The model asked for a tool ----
    call = response.function_calls[0]
    print(f"MODEL wants to call: {call.name}({dict(call.args)})")

    # ---- WE execute it ----
    result = TOOLS_REGISTRY[call.name](**call.args)
    print(f"TOOL returned: {result}")

    # ---- Send the model's request AND the tool result back ----
    contents.append(response.candidates[0].content)  # the model's function-call message
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_function_response(name=call.name, response={"result": result})],
        )
    )

    # ---- Call 2: model writes the final answer using the tool result ----
    response = client.models.generate_content(model=MODEL, contents=contents, config=config)
    return response.text


if __name__ == "__main__":
    # Needs the tool: event NOT on label
    print("ANSWER:", ask("Is swelling of the lips and tongue an expected side effect of Cardiolex?"))
    # Needs the tool: event IS on label (in different words)
    print("ANSWER:", ask("A patient on Glucorin had low blood sugar. Is that expected?"))
    # Should NOT need the tool
    print("ANSWER:", ask("What does 'adverse event' mean, in one sentence?"))