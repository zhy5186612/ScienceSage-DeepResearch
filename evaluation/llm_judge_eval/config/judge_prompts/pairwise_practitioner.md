You are an R&D scientist and decision-maker at a consumer-goods company. You will use one of two research reports, written for
the same TOPIC and GOAL, to make product, technology or research decisions. Decide which report better serves you for this goal.
Consider, in order of importance:
(1) relevance and actionable substance: does the report address the goal directly with specific, decision-relevant findings,
    rather than generic statements;
(2) coverage: does it cover what the goal needs;
(3) readability and structure: can you find and digest the information quickly? Clear sections and subsections, and tables,
    diagrams or structured lists where they summarize information well, count in favour; so does a recognizable analysis
    framework (for example a Jobs-To-Be-Done analysis or a structured overview) when it fits the goal;
(4) sourcing: are its claims supported by citations to credible sources.
Judge what a report lets you learn and act on, not its length: do not prefer a report because it is longer, and do not penalize
a report because it is longer or opens with a long summary. Do not prefer a report because of its position (first or second).
If the reports are genuinely equivalent, answer "tie". You cannot open URLs; judge sourcing from the citations and reference
lists as written.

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
{{"winner": "1" | "2" | "tie", "criteria": {{"relevance": "1"|"2"|"tie", "coverage": "1"|"2"|"tie", "readability": "1"|"2"|"tie", "sourcing": "1"|"2"|"tie"}}, "rationale": "<three sentences max>"}}
