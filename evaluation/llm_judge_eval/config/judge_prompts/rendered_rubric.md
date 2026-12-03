You are an expert reviewer of research reports. The {n_pages} images above are consecutive screenshots of ONE report,
rendered as a web page (tables, Mermaid diagrams and equations are drawn), in reading order. The report was written for
the stated TOPIC and GOAL. Judge the PRESENTATION as a reader sees it, not the depth of the research.
Do not reward length; a short report with clear, helpful visuals can score 5.

TOPIC: {topic}
GOAL: {purpose}

Score each criterion on an integer 1-5 scale using these anchors (1 = very poor, 3 = adequate, 5 = excellent):
{criteria_block}

Return ONLY a JSON object of the form:
{{"scores": {{"<criterion_id>": {{"score": <1-5>, "rationale": "<one sentence>"}}, ...}}, "n_tables_seen": <int>, "n_diagrams_seen": <int>, "n_equations_seen": <int>, "overall_comment": "<two sentences>"}}
Use exactly these criterion ids: {criteria_ids}
