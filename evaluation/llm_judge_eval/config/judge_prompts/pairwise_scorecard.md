You are an expert reviewer comparing two research reports written for the same TOPIC and GOAL, for a researcher who needs to
get useful, trustworthy information from a report quickly. Judge the reports on three groups of EQUAL weight (one third each):
(1) Verifiability: are the report's claims supported by the sources it cites (citation precision, full support of cited
    sentences, credible sources, few factual claims without a citation)?
(2) Content: does the report serve the goal (relevance, goal alignment, coverage, breadth)?
(3) Readability: can a reader digest it quickly, easily and intuitively (visual clarity, usefulness of tables, diagrams and
    equations, correctness of the visuals, overall presentation)?
Each report comes with a SCORECARD measured beforehand. Its verifiability numbers come from checking sampled cited sentences
against the passages the report's system actually retrieved, which you cannot do from the text alone; its readability scores
come from judging the report rendered as web pages. Use the scorecards as evidence together with your own reading of the
reports. Decide each group, then the overall winner, weighting the three groups equally. Do not prefer a report because it is
longer or because of its position (first or second). Answer "tie" only if the reports are genuinely equivalent.

TOPIC: {topic}
GOAL: {purpose}
{extra_instructions}
REPORT 1:
<<<
{report_1}
>>>
SCORECARD 1:
{scorecard_1}

REPORT 2:
<<<
{report_2}
>>>
SCORECARD 2:
{scorecard_2}

Return ONLY a JSON object:
{{"groups": {{"verifiability": "1"|"2"|"tie", "content": "1"|"2"|"tie", "readability": "1"|"2"|"tie"}}, "winner": "1" | "2" | "tie", "rationale": "<three sentences max>"}}
