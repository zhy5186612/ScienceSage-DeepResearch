You are an expert reviewer comparing two research reports written for the same TOPIC and GOAL.
Decide which report better serves a reader with this goal. Consider, in order of importance:
(1) relevance: does the report address the goal directly and stay focused on it; (2) coverage: does it cover what the goal
needs; (3) sourcing: are its claims supported by citations to credible sources; (4) organization and clarity. Judge the information a
report gives, not its length: do not prefer a report because it is longer, and do not penalize a report because it is longer
or opens with a long summary. Do not prefer a report because of its position (first or second). If the reports are genuinely equivalent, answer "tie".
You cannot open URLs; judge sourcing from the citations and reference lists as written.

TOPIC: {topic}
GOAL: {purpose}
{extra_instructions}
REPORT 1:
<<<
{report_1}
>>>

REPORT 2:
<<<
{report_2}
>>>

Return ONLY a JSON object:
{{"winner": "1" | "2" | "tie", "criteria": {{"relevance": "1"|"2"|"tie", "coverage": "1"|"2"|"tie", "sourcing": "1"|"2"|"tie", "organization": "1"|"2"|"tie"}}, "rationale": "<three sentences max>"}}
