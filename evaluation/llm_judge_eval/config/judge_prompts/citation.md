You are verifying citations in a research report (ALCE-style attribution check).
For each numbered CLAIM below you are given the sentence from the report and, for each citation it uses, the source's domain
and passages.
For each claim decide:
- "support": "full" if the cited passages together fully support the claim, "partial" if they support only part of it, "none" otherwise.
- for each citation id: "relevant": true if that passage supports at least part of the claim, else false; and "credible": true if the
  source is credible for this kind of claim (peer-reviewed or scholarly work, patents, government or standards bodies, established
  organizations, companies' own technical documentation, reputable news), false for forums, social media, anonymous or promotional
  blogs, content farms or unknown low-quality sites.
Use only the provided passages for support, not outside knowledge. A passage that is empty or unrelated does not support anything.

{claims_block}

Return ONLY a JSON object:
{{"claims": [{{"claim_id": <int>, "support": "full"|"partial"|"none", "citations": {{"<citation id>": {{"relevant": true|false, "credible": true|false}}, ...}}}}, ...]}}
