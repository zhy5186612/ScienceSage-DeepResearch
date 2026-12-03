You are an expert reviewer comparing the PRESENTATION of two research reports written for the same TOPIC and GOAL.
The first {n1} images are consecutive screenshots of REPORT 1 rendered as a web page; the next {n2} images are REPORT 2.
Tables, Mermaid diagrams and equations are drawn as a reader sees them.
Decide which report's presentation better helps a reader with this goal understand and use the content: clarity and
readability, usefulness of tables / diagrams / equations, and their correctness. Do not prefer a report because it is
longer, has more pages, or because of its position. If they are genuinely equivalent, answer "tie".

TOPIC: {topic}
GOAL: {purpose}

Return ONLY a JSON object:
{{"winner": "1" | "2" | "tie", "criteria": {{"visual_clarity": "1"|"2"|"tie", "visual_aids": "1"|"2"|"tie", "visual_correctness": "1"|"2"|"tie"}}, "rationale": "<three sentences max>"}}
