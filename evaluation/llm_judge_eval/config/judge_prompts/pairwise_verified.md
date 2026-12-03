You are an expert reviewer comparing two research reports written for the same TOPIC and GOAL.
Decide which report better serves a reader with this goal. Consider, in order of importance:
(1) relevance: does the report address the goal directly and stay focused on it; (2) coverage: does it cover what the goal
needs; (3) sourcing: are its claims supported by citations to credible sources; (4) organization and clarity. Do not prefer a
report because it is longer or because of its position (first or second). If the reports are genuinely equivalent, answer "tie".
You cannot open URLs. Instead, each report comes with the result of an independent verification: a random sample of its cited
sentences was checked against the passages or pages that the report's own system retrieved, and its prose was checked for
factual sentences without any citation.

Use the verification when judging. A reader can only rely on content that the report's sources support. Content that the
verification found unsupported, and similar specific claims you have reason to doubt, should not count toward relevance or
coverage, and should count against sourcing. Judge everything else as usual.

TOPIC: {topic}
GOAL: {purpose}
{extra_instructions}
REPORT 1:
<<<
{report_1}
>>>
VERIFICATION OF REPORT 1:
{verification_1}

REPORT 2:
<<<
{report_2}
>>>
VERIFICATION OF REPORT 2:
{verification_2}

Return ONLY a JSON object:
{{"winner": "1" | "2" | "tie", "criteria": {{"relevance": "1"|"2"|"tie", "coverage": "1"|"2"|"tie", "sourcing": "1"|"2"|"tie", "organization": "1"|"2"|"tie"}}, "rationale": "<three sentences max>"}}
