# PV Triage Agent - Evaluation Report

_Quality metrics are computed over cases that completed without a pipeline error; errors are reported separately under task completion._

## Metrics

| Metric | Agent | Baseline (1 prompt, no tools) |
|---|---|---|
| TASK COMPLETION (finished without error) | 100% (20/20) | 100% (20/20) |
| Errors safely routed to a human | n/a | n/a |
| Validity accuracy | 100% (20/20) | 100% (20/20) |
| Seriousness accuracy | 100% (17/17) | 94% (16/17) |
| Serious RECALL (serious cases caught) | 100% (11/11) | 100% (11/11) |
| Serious precision | 100% (11/11) | 92% (11/12) |
| Criteria exact match | 100% (17/17) | 65% (11/17) |
| Expectedness accuracy (per drug) | 100% (19/19) | 79% (15/19) |
| Urgency accuracy | 100% (17/17) | 88% (15/17) |
| CRITICAL MISSES (high urgency not sent to a human) | 0 | 0 |
| Under-routed (less human attention than needed) | 0 | 0 |
| Over-routed (more human attention than needed) | 1 | 2 |
| Human-touch rate (valid cases) | 65% (11/17) | 71% (12/17) |
| Automation rate (valid cases) | 35% (6/17) | 29% (5/17) |
| Urgency accuracy | confidence=high | 100% (15/15) | n/a |
| Urgency accuracy | confidence=low | 100% (2/2) | n/a |
| Pipeline errors | 0 | 0 |
| Avg latency per case (s) | 4.6 | 2.3 |

## Agent urgency confusion matrix (rows = truth, columns = predicted)

| truth \ predicted | high | medium | low | not_assessed |
|---|---|---|---|---|
| **high** | 6 | 0 | 0 | 0 |
| **medium** | 0 | 5 | 0 | 0 |
| **low** | 0 | 0 | 6 | 0 |

## Agent flags raised

- `seriousness_evidence_not_in_report`: 1
- `drug_not_in_repository`: 1

## Agent failures

- none

## Baseline failures

- E03 expected[Immunexa]: truth=True predicted=False  [semantic match: pneumonia -> 'serious infections']
- E03 urgency: truth=medium predicted=high
- E04 criteria: truth=['hospitalisation'] predicted=['hospitalisation', 'medically_important']
- E07 criteria: truth=['death'] predicted=['death', 'life_threatening']
- E09 serious: truth=False predicted=True  [lab value: raised ALT -> 'elevated liver enzymes']
- E09 criteria: truth=[] predicted=['medically_important']
- E09 expected[Immunexa]: truth=True predicted=False  [lab value: raised ALT -> 'elevated liver enzymes']
- E09 urgency: truth=low predicted=high
- E10 criteria: truth=['disability'] predicted=['disability', 'medically_important']
- E16 expected[Cardiolex]: truth=True predicted=False  [two drugs, event on both labels]
- E16 expected[Neurovane]: truth=True predicted=False  [two drugs, event on both labels]
- E19 criteria: truth=['hospitalisation'] predicted=['hospitalisation', 'medically_important']
- E20 criteria: truth=['hospitalisation', 'life_threatening'] predicted=['hospitalisation', 'life_threatening', 'medically_important']
