You are an expert reviewer of long-form research reports. Evaluate the REPORT below for the stated TOPIC and GOAL.
Judge only what is on the page. Do not reward length for its own sake; reward substance, accuracy and usefulness.
You cannot open URLs; judge sourcing from the citations and reference list as written.

TOPIC: {topic}
GOAL: {purpose}

Score each criterion on an integer 1-5 scale using these anchors (1 = very poor, 3 = adequate, 5 = excellent):
{criteria_block}

Return ONLY a JSON object of the form:
{{"scores": {{"<criterion_id>": {{"score": <1-5>, "rationale": "<one sentence>"}}, ...}}, "overall_comment": "<two sentences>"}}
Use exactly these criterion ids: {criteria_ids}

REPORT:
<<<
{report}
>>>
