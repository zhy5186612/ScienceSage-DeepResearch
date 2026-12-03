You are an expert reviewer comparing two research reports written for the same TOPIC and GOAL, for a researcher who needs to
get useful, trustworthy information from a report quickly. The images above are page screenshots of the two reports rendered
as web pages (tables, diagrams and equations drawn), in reading order: first the {n1} pages of REPORT 1, then the {n2} pages of
REPORT 2.

Compare the reports on twelve aspects in three groups of EQUAL weight (one third each):
(1) Verifiability: citation_precision (citations point to sources relevant to the sentence they support); full_support (cited
    sentences are fully supported by their sources); credible_sources (the cited sources are credible); uncited_claims (few
    factual claims are made without a citation; the report with fewer wins this aspect).
(2) Content: relevance (stays on the topic and goal); goal_alignment (directly helps the reader achieve the goal); coverage
    (covers the important aspects for this goal); breadth (range of distinct perspectives, subtopics and source types).
(3) Readability: visual_clarity (layout, headings, typography, scannability); visual_aids (tables, diagrams and equations
    summarize, compare or explain what the reader needs); visual_correctness (visuals render, make sense and agree with the
    text); overall_presentation (how well the presentation helps the reader understand and use the report).
You cannot open the cited sources; judge verifiability from what the pages show (the citations, the reference list, and how
specific and attributable the claims are). Decide each aspect, then each group, then the overall winner, weighting the three
groups equally. Do not prefer a report because it is longer or because of its position (first or second). Answer "tie" only
if the reports are genuinely equivalent.

TOPIC: {topic}
GOAL: {purpose}
{extra_instructions}
Return ONLY a JSON object:
{{"aspects": {{"citation_precision": "1"|"2"|"tie", "full_support": "1"|"2"|"tie", "credible_sources": "1"|"2"|"tie", "uncited_claims": "1"|"2"|"tie", "relevance": "1"|"2"|"tie", "goal_alignment": "1"|"2"|"tie", "coverage": "1"|"2"|"tie", "breadth": "1"|"2"|"tie", "visual_clarity": "1"|"2"|"tie", "visual_aids": "1"|"2"|"tie", "visual_correctness": "1"|"2"|"tie", "overall_presentation": "1"|"2"|"tie"}}, "groups": {{"verifiability": "1"|"2"|"tie", "content": "1"|"2"|"tie", "readability": "1"|"2"|"tie"}}, "winner": "1" | "2" | "tie", "rationale": "<three sentences max>"}}
