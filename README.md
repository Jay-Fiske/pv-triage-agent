# PV Triage Agent

A human-in-the-loop AI agent that triages **adverse-event reports** for drug safety (pharmacovigilance).
It reads a free-text report, decides whether it is a valid safety case, assesses seriousness and
expectedness against the drug's label, sets an urgency level and routes the case to the right level
of human oversight, with every decision logged for audit.

> All drugs, labels and reports in this project are **fictional / synthetic**. This is a learning and
> demonstration project, not a medical device and not medical advice.

---

## The problem

After a medicine is on the market, companies receive large volumes of adverse-event reports from
doctors, pharmacists, patients and relatives. Every report must be triaged by trained staff:

1. **Is it a valid case?** It must have 4 minimum elements: an identifiable patient, an identifiable
   reporter, a suspect drug and an adverse event.
2. **Is it serious?** Regulatory criteria: death, life-threatening, hospitalisation, disability,
   congenital anomaly, or medically important.
3. **Is it expected?** Is the event already listed on the drug's label?
4. **How urgent is it?** Serious **and** unexpected cases must reach regulators within 15 days.

This project redesigns that workflow around **human-agent collaboration**: the agent produces an
evidence-backed draft, and humans verify it, with the amount of human attention set by risk.

---

## Architecture

```
 report
   │
   ▼
 [1] EXTRACT          LLM + structured output (Pydantic)   facts + exact evidence quotes
   │
 [2] VALIDITY         deterministic rule                   invalid ──► follow-up queue
   │
 [3] ASSESS           AGENT LOOP (ReAct) with tools:       seriousness + expectedness
   │                    • search_drug_label   (retrieval)
   │                    • get_seriousness_criteria (guideline retrieval)
   │
 [4] CHECKS           deterministic verification           flags ──► confidence high / low
   │
 [5] URGENCY + ROUTE  deterministic rules
   │
   ├── high urgency (serious + unexpected) ──► human review (always)
   ├── any flag / low confidence ───────────► human review
   ├── medium urgency, confident ───────────► fast-track review
   └── low urgency, confident ──────────────► auto-processed + random audit sample
                                                         │
                                              review console (approve / edit /
                                              follow-up / reject) ──► audit log
```

### Key design decisions

| Decision | Why |
|---|---|
| **Agent inside a fixed workflow** | Only the investigation step is agentic (the model decides which labels and guidelines to fetch). Validity, urgency and routing are code, so they behave the same every time and are explainable to an inspector. A prompt can *ask* for an order of steps; code *enforces* it. |
| **Compound AI** | The LLM handles language understanding, the agent handles open-ended lookup, and plain rules handle anything with a right answer. Each part does what it is best at. |
| **Confidence from verifiable checks, not self-reported confidence** | LLMs can be confidently wrong. Confidence is lowered by checks that code can verify: evidence quotes must appear verbatim in the report, every suspect drug must have been looked up, and any label term the model cites must really be on the label. |
| **Risk-based human oversight** | Serious unexpected cases always get a human (human *in* the loop). Routine, confident cases are automated with a random audit (human *on* the loop). The costs of errors are asymmetric, so oversight is too. |
| **Guardrails on the human side too** | Reviewer input is strictly validated, and any edit that *lowers* a case's risk needs confirmation and a written justification. Human edits go back through the same urgency rules. |
| **Fail safe** | Transient API errors (429/500/503/504) are retried with exponential backoff. Anything that still fails goes to human review; a case is never silently dropped. |
| **Full audit trail** | Every result stores the extraction, tool trace, flags and route. Every human decision is logged with a field-level diff of agent vs human output. |

---

## Results

Evaluated on **20 labelled synthetic cases** designed around specific failure modes (semantic
matching, severity traps, seriousness edge cases, invalid reports, multiple drugs, an unknown drug),
compared with a **baseline**: a single prompt with no tools, no label access and no checks.

| Metric | Agent | Baseline |
|---|---|---|
| Task completion | 100% (20/20) | 100% (20/20) |
| Validity accuracy | 100% (20/20) | 100% (20/20) |
| Serious recall (serious cases caught) | 100% (11/11) | 100% (11/11) |
| Seriousness criteria, exact match | **100%** (17/17) | 65% (11/17) |
| Expectedness accuracy, per drug | **100%** (19/19) | 79% (15/19) |
| Urgency accuracy | **100%** (17/17) | 88% (15/17) |
| Critical misses (high urgency not sent to a human) | 0 | 0 |
| Automation rate (valid cases) | 35% | 29% |
| Average latency per case | 4.6 s | 2.3 s |

### What the evaluation showed

- **Retrieval is where the agent adds value.** Without label access the baseline guessed
  expectedness and got 21% wrong, defaulting to "unexpected" for events that are on the label
  (pneumonia vs "serious infections", raised ALT vs "elevated liver enzymes").
- **Retrieving the organisation's own guideline matters.** The baseline added "medically important"
  on top of other criteria in 5 cases; the agent followed the retrieved rule ("use only if no other
  criterion applies") every time.
- **An LLM alone already reads reports well.** The baseline matched the agent on validity and serious
  recall. The agent's advantage is grounding facts the model cannot know, not reading.
- **The confidence checks carry signal.** In the first run, high-confidence cases were 100% correct
  while low-confidence cases were 50% correct, which supports automating only confident cases.
- **Reliability is measured separately from accuracy.** The first run had two failures that turned out
  to be `503` server overloads, not wrong judgements. Both were safely routed to a human; adding
  backoff retries fixed them.
- **Cost:** the agent takes about twice as long and makes more API calls than the baseline.

### Limitations (read before trusting the numbers)

- **Small test set.** 0 errors on 17 valid cases still allows a true error rate of up to about 18%
  (95% upper bound, "rule of three"). The results show the design works, not that it is production-ready.
- **The same author wrote the test cases and the prompts,** so there is a risk the prompts are tuned to
  the test set. A fair evaluation needs cases written by others, ideally real, de-identified reports.
- **Single run.** Outputs can vary between runs even at temperature 0; repeated runs would measure consistency.
- **Every drug in a report is treated as a suspect.** Real triage distinguishes suspect from concomitant
  drugs, and expectedness and urgency should only count suspect drugs.
- **The grounding check uses exact matching.** It flagged one correct case because of a small change in
  wording. That is a deliberate trade-off: occasional extra reviews instead of letting an altered quote through.

### Next steps

- Extract each drug's role (suspect / concomitant) and assess only suspect drugs.
- Evaluate on a larger, independently labelled set; run each case several times to measure consistency.
- Use reviewer edits from `results/review_log.jsonl` as new test cases and to tune the routing thresholds.
- Rebuild the pipeline as a LangGraph state graph, with the human review step as a graph interrupt.
- Replace the JSON label file with retrieval over full label documents (MedDRA-coded terms in a real system).

---

## Project structure

```
pv-triage-agent/
├── data/
│   ├── drug_labels.json      # label repository: 5 fictional drugs, one per therapeutic area
│   └── eval_cases.json       # 20 labelled evaluation cases (each says what it tests)
├── schemas_v2.py             # Pydantic data shapes: Extraction, Assessment, TriageResult
├── tools.py                  # agent tools (label + guideline lookup) and the validity rule
├── agent_v2.py               # the 5-stage triage pipeline, with retry/backoff
├── review.py                 # human-in-the-loop review console + audit log
├── evaluate.py               # evaluation vs ground truth and the no-tools baseline
│
├── step1_first_call.py       # learning steps, kept to show how the system was built:
├── step2_tool_calling.py     #   1. structured output   2. one tool call by hand
├── step3_agent_loop.py       #   3. the ReAct agent loop
├── agent.py, schemas.py      #   4. first version of the pipeline (v1)
│
├── requirements.txt
└── .env.example
```

---

## Setup

Requires Python 3.10+ and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
git clone <this-repo-url>
cd pv-triage-agent
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then paste your API key into .env
```

## Usage

```bash
python agent_v2.py                       # triage the 4 demo cases -> results/v2_results.json
python review.py --audit-rate 1          # review them as a human (approve / edit / follow-up / reject)
python evaluate.py --baseline            # evaluate on 20 labelled cases vs the baseline
python evaluate.py --show-errors         # show the full error of any crashed case
python evaluate.py --baseline --retry-errors   # re-run only the crashed cases
```

Model names change over time. If you get a `404 model not found`, list the available models with
`python step1_first_call.py` and set `GEMINI_MODEL` in `.env`.

---

## Tech

Python · Google Gemini API (`google-genai`) · function calling · Pydantic structured outputs ·
ReAct agent loop · retrieval-augmented tools · deterministic rules · human-in-the-loop review ·
evaluation against a baseline