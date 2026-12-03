"""Fixed-scaffold enforcement for styles with ``outline.style: fixed_scaffold``.

A scaffolded style (e.g. ``JTBDbyConsumer``) fixes the report's top-level
sections. This module turns that declaration into behaviour:

- :func:`get_scaffold_spec` reads the active style and returns a
  :class:`ScaffoldSpec` (or ``None`` for freeform styles such as ``wikipedia``,
  so every caller can keep its existing code path unchanged).
- :func:`enforce_outline` repairs a STORM outline so its ``#`` headings are
  exactly the scaffold sections, in order. Non-scaffold top-level headings are
  moved under the best-matching scaffold section (LLM mapping call with a
  lexical fallback); missing sections are added.
- :func:`enforce_article_tree` applies the same rule to an assembled
  article tree (deterministic, no LLM).
- :func:`build_units` / :func:`assign_units` map Co-STORM mind-map nodes onto
  scaffold sections for the CoPilot report.

The module is deliberately free of dspy / litellm imports: any LLM is passed in
as a plain ``llm_fn(prompt: str) -> str`` callable, so it is unit-testable
without network access.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_logger = logging.getLogger(__name__)

LLMFn = Callable[[str], str]

SUMMARY_ROLE = "executive_summary"
GUIDANCE_HEADER = "## Section-Specific Guidance:"

# Leading section numbering: roman ("IV."), arabic ("4." / "4)"), or "§IV".
_NUMBER_PREFIX_RE = re.compile(
    r"^\s*(?:§\s*)?(?P<num>[ivxlcdm]+|\d+)\s*[\.\):\-]\s+", re.IGNORECASE
)
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_HEADING_RE = re.compile(r"^(#{1,6})\s*(.*?)\s*#*\s*$")
_SUMMARY_TITLES = {"executive summary", "summary", "overview", "lead", "introduction"}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "into", "is", "it", "its", "of", "on", "or", "the", "their", "this", "to",
    "use", "used", "using", "vs", "what", "when", "where", "which", "who",
    "why", "with", "within", "each", "per", "e", "g", "eg", "etc", "do", "not",
    "add", "if", "so", "can", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii",
    "ix", "x", "see", "section", "sections", "subsection", "subsections",
    "include", "including", "cover", "use", "markdown", "table", "tables",
    "mermaid", "diagram", "brief", "report", "rest", "top", "most", "more",
}


# ---------------------------------------------------------------------------
# Title helpers
# ---------------------------------------------------------------------------


def _clean_heading_text(title: Any) -> str:
    text = str(title or "").strip()
    text = text.lstrip("#").strip()
    text = text.replace("**", "").replace("__", "").strip()
    return text.rstrip(":").strip()


def number_prefix(title: Any) -> str:
    """Return the lower-cased leading section number (``"iv"``, ``"4"``) or ``""``."""
    match = _NUMBER_PREFIX_RE.match(_clean_heading_text(title))
    return match.group("num").lower() if match else ""


def normalize_title(title: Any) -> str:
    """Lower-case, strip numbering / markdown / punctuation, collapse spaces."""
    text = _clean_heading_text(title)
    text = _NUMBER_PREFIX_RE.sub("", text, count=1)
    text = text.lower().replace("&", " and ")
    text = _NON_WORD_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _tokens(text: Any) -> List[str]:
    return [
        tok
        for tok in normalize_title(text).split()
        if tok and tok not in _STOPWORDS and len(tok) > 1
    ]


def _stem(token: str) -> str:
    return token[:5] if len(token) > 5 else token.rstrip("s") or token


def _roman_to_int(value: str) -> Optional[int]:
    numerals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    value = value.lower()
    if value.isdigit():
        return int(value)
    if not value or any(ch not in numerals for ch in value):
        return None
    total = 0
    for idx, ch in enumerate(value):
        cur = numerals[ch]
        nxt = numerals[value[idx + 1]] if idx + 1 < len(value) else 0
        total += -cur if cur < nxt else cur
    return total


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


@dataclass
class ScaffoldSpec:
    titles: List[str]
    guidelines: Dict[str, str] = field(default_factory=dict)
    keywords: Dict[str, List[str]] = field(default_factory=dict)
    summary_index: Optional[int] = None

    def __post_init__(self) -> None:
        self._norm = [normalize_title(t) for t in self.titles]
        self._numbers = [number_prefix(t) for t in self.titles]

    # ----- lookup ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self.titles)

    @property
    def summary_title(self) -> Optional[str]:
        if self.summary_index is None:
            return None
        return self.titles[self.summary_index]

    def body_indices(self) -> List[int]:
        return [i for i in range(len(self.titles)) if i != self.summary_index]

    def default_index(self) -> int:
        body = self.body_indices()
        return body[0] if body else 0

    def match_index(self, title: Any) -> Optional[int]:
        """Index of the scaffold section that ``title`` names, or ``None``.

        Matching is deliberately conservative so that a generic heading like
        "Market" is *moved under* a section rather than silently merged into it:
          1. normalized equality ("IV. Jobs-To-Be-Done" == "jobs to be done");
          2. one normalized title contains the other as whole words, and the
             shorter one has at least two tokens;
          3. same leading section number AND at least one shared content token.
        """
        norm = normalize_title(title)
        if not norm:
            return None
        for idx, cand in enumerate(self._norm):
            if norm == cand:
                return idx
        if self.summary_index is not None and norm in _SUMMARY_TITLES:
            return self.summary_index
        for idx, cand in enumerate(self._norm):
            shorter, longer = (norm, cand) if len(norm) <= len(cand) else (cand, norm)
            if len(shorter.split()) >= 2 and f" {shorter} " in f" {longer} ":
                return idx
        num = number_prefix(title)
        if num:
            toks = set(_tokens(title))
            num_val = _roman_to_int(num)
            for idx, cand_num in enumerate(self._numbers):
                if not cand_num:
                    continue
                if cand_num == num or (
                    num_val is not None and _roman_to_int(cand_num) == num_val
                ):
                    if toks & set(_tokens(self.titles[idx])):
                        return idx
        return None

    def guideline_for(self, title: Any) -> str:
        """Section guideline for a scaffold section title (tolerant match)."""
        idx = self.match_index(title)
        if idx is None:
            return ""
        return self.guidelines.get(self.titles[idx], "")

    def is_summary(self, title: Any) -> bool:
        return self.summary_index is not None and self.match_index(title) == self.summary_index

    # ----- lexical fallback ----------------------------------------------

    def lexical_scores(self, text: Any) -> List[float]:
        stems = [_stem(tok) for tok in _tokens(text)]
        scores: List[float] = []
        for title in self.titles:
            title_stems = {_stem(t) for t in _tokens(title)}
            kw_stems = set()
            for kw in self.keywords.get(title, []):
                kw_stems.update(_stem(t) for t in _tokens(kw))
            guide_stems = {_stem(t) for t in _tokens(self.guidelines.get(title, ""))}
            score = 0.0
            for stem in stems:
                if stem in title_stems:
                    score += 3.0
                elif stem in kw_stems:
                    score += 2.0
                elif stem in guide_stems:
                    score += 0.5
            scores.append(score)
        return scores

    def lexical_assign(self, text: Any, allow_summary: bool = False) -> int:
        """Best-matching section index by token overlap (never fails)."""
        scores = self.lexical_scores(text)
        candidates = (
            list(range(len(self.titles))) if allow_summary else self.body_indices()
        )
        if not candidates:
            return 0
        best = max(candidates, key=lambda i: (scores[i], -i))
        if scores[best] <= 0:
            return self.default_index()
        return best


def _entry_title(entry: Any) -> str:
    if isinstance(entry, dict):
        return str(entry.get("title") or "").strip()
    return str(entry or "").strip()


def spec_from_style(style: Any) -> Optional[ScaffoldSpec]:
    """Build a :class:`ScaffoldSpec` from a ``Style`` (``None`` if freeform)."""
    if style is None:
        return None
    if str(getattr(style, "outline_style", "freeform")).lower() != "fixed_scaffold":
        return None
    entries = list(getattr(style, "scaffold", []) or [])
    titles = [_entry_title(e) for e in entries]
    titles = [t for t in titles if t]
    if not titles:
        return None
    guidelines: Dict[str, str] = {}
    keywords: Dict[str, List[str]] = {}
    summary_index: Optional[int] = None
    getter = getattr(style, "get_section_guideline", None)
    for entry in entries:
        title = _entry_title(entry)
        if not title:
            continue
        if callable(getter):
            guidelines[title] = str(getter(title) or "")
        if isinstance(entry, dict):
            kws = entry.get("keywords") or []
            if isinstance(kws, str):
                kws = [kws]
            keywords[title] = [str(k) for k in kws]
            if str(entry.get("role") or "").strip().lower() == SUMMARY_ROLE:
                summary_index = titles.index(title)
    if summary_index is None:
        for idx, title in enumerate(titles):
            if normalize_title(title) in _SUMMARY_TITLES:
                summary_index = idx
                break
    return ScaffoldSpec(
        titles=titles,
        guidelines=guidelines,
        keywords=keywords,
        summary_index=summary_index,
    )


def get_scaffold_spec(style: Any = None) -> Optional[ScaffoldSpec]:
    """Spec of ``style`` (default: the active style), or ``None`` if freeform."""
    if style is None:
        try:
            from . import get_active_style

            style = get_active_style()
        except Exception as exc:  # pragma: no cover - defensive
            _logger.warning("scaffold: could not resolve active style: %s", exc)
            return None
    try:
        return spec_from_style(style)
    except Exception as exc:  # pragma: no cover - defensive
        _logger.warning("scaffold: invalid scaffold declaration: %s", exc)
        return None


def append_guideline(instructions: str, guideline: str) -> str:
    """Append a section guideline to a signature's instructions."""
    guideline = str(guideline or "").strip()
    if not guideline:
        return instructions
    return f"{str(instructions or '').rstrip()}\n\n{GUIDANCE_HEADER}\n{guideline}"


# ---------------------------------------------------------------------------
# LLM mapping (shared by STORM and Co-STORM)
# ---------------------------------------------------------------------------


@dataclass
class MappingItem:
    item_id: str
    title: str
    context: List[str] = field(default_factory=list)


def build_mapping_prompt(items: Sequence[MappingItem], spec: ScaffoldSpec) -> str:
    lines = [
        "You are organising a report whose top-level sections are FIXED, in this order:",
    ]
    for idx, title in enumerate(spec.titles):
        note = ""
        if idx == spec.summary_index:
            note = "  (written last from the whole report; do NOT assign items here)"
        lines.append(f"{idx + 1}. {title}{note}")
        guide = " ".join(str(spec.guidelines.get(title, "")).split())
        if guide:
            lines.append(f"   scope: {guide[:240]}")
    lines.append("")
    lines.append(
        "Assign every item below to the ONE section number whose scope fits the item best."
    )
    lines.append("Items:")
    for item in items:
        ctx = "; ".join(c for c in item.context if c)[:300]
        lines.append(f"{item.item_id}: {item.title}" + (f"  [contains: {ctx}]" if ctx else ""))
    lines.append("")
    example = ", ".join(
        f'"{item.item_id}": {spec.default_index() + 1}' for item in list(items)[:2]
    )
    lines.append(
        "Return ONLY a JSON object that maps each item id to a section number, "
        f"for example {{{example}}}. No prose, no code fences."
    )
    return "\n".join(lines)


def _coerce_section_index(value: Any, spec: ScaffoldSpec) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        idx = int(value) - 1
        return idx if 0 <= idx < len(spec) else None
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d+", text):
        idx = int(text) - 1
        return idx if 0 <= idx < len(spec) else None
    match = spec.match_index(text)
    if match is not None:
        return match
    roman = _roman_to_int(text.rstrip("."))
    if roman is not None and 1 <= roman <= len(spec):
        return roman - 1
    return None


def parse_assignments(
    text: Any, item_ids: Iterable[str], spec: ScaffoldSpec
) -> Dict[str, int]:
    """Parse the mapper's JSON into ``{item_id: section_index}`` (0-based).

    Tolerates code fences, prose around the JSON, a nested ``assignments`` key
    and list-of-objects output. Unknown ids / invalid sections are dropped, as
    is any assignment to the executive-summary section.
    """
    wanted = {str(i) for i in item_ids}
    raw = str(text or "")
    data: Any = None
    spans = []
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = raw.find(open_ch), raw.rfind(close_ch)
        if start != -1 and end > start:
            spans.append((start, end))
    # Try the outermost JSON value first (a list of objects starts with "[").
    for start, end in sorted(spans):
        try:
            data = json.loads(raw[start : end + 1])
            break
        except Exception:
            data = None
    if isinstance(data, dict) and isinstance(data.get("assignments"), (dict, list)):
        data = data["assignments"]
    pairs: List[Tuple[Any, Any]] = []
    if isinstance(data, dict):
        pairs = list(data.items())
    elif isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                key = entry.get("id", entry.get("item"))
                val = entry.get("section", entry.get("section_number"))
                pairs.append((key, val))
    result: Dict[str, int] = {}
    for key, val in pairs:
        key = str(key).strip()
        if key not in wanted:
            continue
        idx = _coerce_section_index(val, spec)
        if idx is None or idx == spec.summary_index:
            continue
        result[key] = idx
    return result


def map_items(
    items: Sequence[MappingItem],
    spec: ScaffoldSpec,
    llm_fn: Optional[LLMFn] = None,
) -> Tuple[Dict[str, int], Dict[str, str]]:
    """Map items to scaffold indices: one LLM call, lexical fallback per item.

    Returns ``(assignments, method)`` where ``method[item_id]`` is ``"llm"`` or
    ``"lexical"``.
    """
    assignments: Dict[str, int] = {}
    method: Dict[str, str] = {}
    if not items:
        return assignments, method
    if llm_fn is not None:
        try:
            raw = llm_fn(build_mapping_prompt(items, spec))
            parsed = parse_assignments(raw, [i.item_id for i in items], spec)
            for key, idx in parsed.items():
                assignments[key] = idx
                method[key] = "llm"
            if len(parsed) < len(items):
                _logger.info(
                    "scaffold: LLM mapping covered %d/%d items; using lexical fallback for the rest",
                    len(parsed),
                    len(items),
                )
        except Exception as exc:
            _logger.warning("scaffold: LLM mapping failed (%s); using lexical fallback", exc)
    for item in items:
        if item.item_id in assignments:
            continue
        assignments[item.item_id] = spec.lexical_assign(
            " ".join([item.title] + list(item.context))
        )
        method[item.item_id] = "lexical"
    return assignments, method


def make_llm_fn(lm: Any, max_tokens: Optional[int] = None) -> Optional[LLMFn]:
    """Wrap a knowledge_storm / dspy LM object as ``llm_fn(prompt) -> str``."""
    if lm is None:
        return None

    def _fn(prompt: str) -> str:
        kwargs: Dict[str, Any] = {}
        if max_tokens:
            kwargs["max_tokens"] = int(max_tokens)
        out = lm(prompt=prompt, **kwargs)
        if isinstance(out, (list, tuple)):
            out = out[0] if out else ""
        return str(out or "")

    return _fn


# ---------------------------------------------------------------------------
# STORM outline enforcement
# ---------------------------------------------------------------------------


@dataclass
class _Block:
    title: str
    children: List[Tuple[int, str]] = field(default_factory=list)  # (level>=2, title)


def _parse_outline(outline: str) -> Tuple[List[_Block], List[Tuple[int, str]]]:
    """Return top-level blocks and any orphan sub-headings before the first H1."""
    headings: List[Tuple[int, str]] = []
    for line in str(outline or "").splitlines():
        match = _HEADING_RE.match(line.strip())
        if not match or not line.strip().startswith("#"):
            continue
        title = _clean_heading_text(match.group(2))
        if title:
            headings.append((len(match.group(1)), title))
    if not headings:
        return [], []
    shift = min(level for level, _ in headings) - 1
    headings = [(level - shift, title) for level, title in headings]
    blocks: List[_Block] = []
    orphans: List[Tuple[int, str]] = []
    for level, title in headings:
        if level == 1:
            blocks.append(_Block(title=title))
        elif blocks:
            blocks[-1].children.append((level, title))
        else:
            orphans.append((level, title))
    return blocks, orphans


def _dedupe_children(children: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """Drop a level-2 group whose normalized title already appeared."""
    out: List[Tuple[int, str]] = []
    seen: set = set()
    skip_level: Optional[int] = None
    for level, title in children:
        if skip_level is not None:
            if level > skip_level:
                continue
            skip_level = None
        if level == 2:
            key = normalize_title(title)
            if key in seen:
                skip_level = level
                continue
            seen.add(key)
        out.append((level, title))
    return out


@dataclass
class EnforcementReport:
    moved: Dict[str, str] = field(default_factory=dict)
    merged: Dict[str, str] = field(default_factory=dict)
    added: List[str] = field(default_factory=list)
    dropped_summary_children: int = 0
    reordered: bool = False
    mapping_method: Dict[str, str] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(
            self.moved
            or self.merged
            or self.added
            or self.dropped_summary_children
            or self.reordered
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "moved": dict(self.moved),
            "merged": dict(self.merged),
            "added": list(self.added),
            "dropped_summary_children": self.dropped_summary_children,
            "reordered": self.reordered,
            "mapping_method": dict(self.mapping_method),
        }


def enforce_outline(
    outline: str,
    spec: ScaffoldSpec,
    llm_fn: Optional[LLMFn] = None,
    keep_summary_children: bool = False,
) -> Tuple[str, EnforcementReport]:
    """Return ``outline`` with exactly the scaffold sections as ``#`` headings.

    - Top-level headings that name a scaffold section keep their sub-headings
      (renamed to the canonical scaffold title).
    - Other top-level headings become ``##`` sub-headings (their own children
      shift down one level) under the best-matching scaffold section, chosen by
      one LLM mapping call (if ``llm_fn`` is given) with a lexical fallback.
    - Missing scaffold sections are added; order follows the scaffold.
    - Sub-headings under the executive-summary section are dropped unless
      ``keep_summary_children`` (the summary is synthesised as prose).
    """
    report = EnforcementReport()
    blocks, orphans = _parse_outline(outline)
    buckets: List[List[Tuple[int, str]]] = [[] for _ in spec.titles]
    present: List[bool] = [False] * len(spec.titles)
    matched_order: List[int] = []
    extras: List[_Block] = []

    if orphans:
        extras.append(_Block(title=orphans[0][1], children=orphans[1:]))

    for block in blocks:
        idx = spec.match_index(block.title)
        if idx is None:
            extras.append(block)
            continue
        if present[idx]:
            report.merged[block.title] = spec.titles[idx]
        present[idx] = True
        matched_order.append(idx)
        buckets[idx].extend(block.children)

    if matched_order != sorted(matched_order) or len(set(matched_order)) != len(matched_order):
        report.reordered = True

    if extras:
        items = [
            MappingItem(
                item_id=f"h{n + 1}",
                title=block.title,
                context=[title for _, title in block.children[:8]],
            )
            for n, block in enumerate(extras)
        ]
        assignments, method = map_items(items, spec, llm_fn)
        for item, block in zip(items, extras):
            idx = assignments[item.item_id]
            buckets[idx].append((2, block.title))
            buckets[idx].extend((min(level + 1, 6), title) for level, title in block.children)
            report.moved[block.title] = spec.titles[idx]
            report.mapping_method[block.title] = method[item.item_id]

    for idx, title in enumerate(spec.titles):
        if not present[idx]:
            report.added.append(title)

    lines: List[str] = []
    for idx, title in enumerate(spec.titles):
        lines.append(f"# {title}")
        children = buckets[idx]
        if idx == spec.summary_index and not keep_summary_children:
            report.dropped_summary_children += len(children)
            children = []
        for level, child in _dedupe_children(children):
            lines.append(f"{'#' * level} {child}")
    if report.changed:
        _logger.info("scaffold: outline repaired: %s", report.as_dict())
    return "\n".join(lines), report


def top_level_titles(markdown: str) -> List[str]:
    """``#`` headings of a markdown document, ignoring fenced code blocks."""
    titles: List[str] = []
    in_fence = False
    for line in str(markdown or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if re.match(r"^#\s+\S", stripped):
            titles.append(stripped[1:].strip())
    return titles


# ---------------------------------------------------------------------------
# Section text helpers
# ---------------------------------------------------------------------------


def force_section_heading(text: str, title: str) -> str:
    """Make ``# {title}`` the only ``#`` heading of a written section.

    Drops a leading heading line that names the section (any level), then
    demotes any remaining ``#`` heading to ``##`` (outside code fences), and
    prepends the canonical heading.
    """
    body = demote_h1(strip_leading_title(text, title))
    return f"# {title}\n\n{body}".rstrip() if body else f"# {title}"


def strip_leading_title(text: str, title: str) -> str:
    lines = str(text or "").strip().split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        first = lines[0].strip()
        candidate = first.lstrip("#").replace("*", "").strip()
        if first.startswith("#") and (
            normalize_title(candidate) == normalize_title(title)
            or (first.startswith("# ") and not first.startswith("##"))
        ):
            lines = lines[1:]
        elif normalize_title(candidate) == normalize_title(title):
            lines = lines[1:]
    return "\n".join(lines).strip()


def demote_h1(text: str) -> str:
    out: List[str] = []
    in_fence = False
    for line in str(text or "").split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence and re.match(r"^#\s+\S", stripped):
            out.append("#" + stripped)
            continue
        out.append(line)
    return "\n".join(out)


def drop_unknown_citations(text: str, valid: Iterable[int]) -> str:
    """Remove ``[n]`` markers whose index is not in ``valid`` (outside fences)."""
    valid_set = {int(v) for v in valid}
    out: List[str] = []
    in_fence = False
    for line in str(text or "").split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        cleaned = re.sub(
            r"\[(\d+)\]",
            lambda m: m.group(0) if int(m.group(1)) in valid_set else "",
            line,
        )
        if cleaned != line:
            cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        out.append(cleaned)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Article tree enforcement (STORM, deterministic)
# ---------------------------------------------------------------------------


def enforce_article_tree(
    root: Any,
    spec: ScaffoldSpec,
    node_factory: Callable[[str], Any],
) -> EnforcementReport:
    """Reorder/repair ``root.children`` (``ArticleSectionNode``-like) in place.

    Nodes expose ``section_name``, ``content`` and ``children``. Scaffold
    sections end up as the only top-level nodes, in scaffold order; other
    top-level nodes move under the lexically best section; missing sections
    are created empty.
    """
    report = EnforcementReport()
    slots: List[Any] = [None] * len(spec.titles)
    extras: List[Any] = []
    order: List[int] = []
    for node in list(root.children):
        idx = spec.match_index(getattr(node, "section_name", ""))
        if idx is None:
            extras.append(node)
            continue
        order.append(idx)
        if slots[idx] is None:
            if node.section_name != spec.titles[idx]:
                node.section_name = spec.titles[idx]
            slots[idx] = node
        else:
            keep = slots[idx]
            extra_content = str(getattr(node, "content", "") or "").strip()
            if extra_content:
                keep.content = (str(keep.content or "").rstrip() + "\n\n" + extra_content).strip()
            keep.children.extend(node.children)
            report.merged[node.section_name] = spec.titles[idx]
    if order != sorted(order):
        report.reordered = True
    for idx, title in enumerate(spec.titles):
        if slots[idx] is None:
            slots[idx] = node_factory(title)
            report.added.append(title)
    for node in extras:
        text = " ".join(
            [str(node.section_name)]
            + [str(getattr(c, "section_name", "")) for c in getattr(node, "children", [])]
        )
        idx = spec.lexical_assign(text)
        slots[idx].children.append(node)
        report.moved[node.section_name] = spec.titles[idx]
        report.mapping_method[node.section_name] = "lexical"
    root.children = slots
    if report.changed:
        _logger.info("scaffold: article tree repaired: %s", report.as_dict())
    return report


# ---------------------------------------------------------------------------
# Co-STORM mind-map mapping
# ---------------------------------------------------------------------------


@dataclass
class Unit:
    """A slice of the mind map assigned to one scaffold section."""

    unit_id: str
    path: List[str]
    citations: List[int]
    child_names: List[str] = field(default_factory=list)
    preassigned: Optional[int] = None

    @property
    def title(self) -> str:
        return self.path[-1] if self.path else ""


def _subtree_citations(node: Any) -> set:
    found = set(getattr(node, "content", None) or [])
    for child in getattr(node, "children", None) or []:
        found |= _subtree_citations(child)
    return found


def build_units(root: Any, spec: ScaffoldSpec) -> List[Unit]:
    """Split the mind map (``KnowledgeNode``-like tree) into mappable units.

    - A top-level node whose name is a (non-summary) scaffold section is one
      pre-assigned unit.
    - Otherwise each child of a top-level node is a unit (path ``top > child``),
      plus a unit for the top-level node's own information if any.
    - A childless top-level node is one unit.
    Units without any citation are skipped.
    """
    units: List[Unit] = []

    def _add(path: List[str], citations: Iterable[int], node: Any, pre: Optional[int]) -> None:
        cites = sorted({int(c) for c in citations})
        if not cites:
            return
        units.append(
            Unit(
                unit_id=f"n{len(units) + 1}",
                path=path,
                citations=cites,
                child_names=[str(getattr(c, "name", "")) for c in getattr(node, "children", None) or []][:8],
                preassigned=pre,
            )
        )

    for top in getattr(root, "children", None) or []:
        name = str(getattr(top, "name", ""))
        idx = spec.match_index(name)
        if idx is not None and idx != spec.summary_index:
            _add([name], _subtree_citations(top), top, idx)
            continue
        children = getattr(top, "children", None) or []
        if children:
            own = getattr(top, "content", None) or []
            if own:
                units.append(
                    Unit(
                        unit_id=f"n{len(units) + 1}",
                        path=[name],
                        citations=sorted({int(c) for c in own}),
                        child_names=[],
                    )
                )
            for child in children:
                _add([name, str(getattr(child, "name", ""))], _subtree_citations(child), child, None)
        else:
            _add([name], _subtree_citations(top), top, None)
    return units


def assign_units(
    units: Sequence[Unit],
    spec: ScaffoldSpec,
    llm_fn: Optional[LLMFn] = None,
) -> Tuple[Dict[int, List[Unit]], Dict[str, str]]:
    """Group units by scaffold index (tree order preserved within a section).

    Pre-assigned units skip the LLM. The remaining units are mapped with ONE
    JSON-returning LLM call; anything it misses (or a failed call) falls back
    to lexical matching. Units are never assigned to the summary section.
    """
    to_map = [u for u in units if u.preassigned is None]
    items = [
        MappingItem(
            item_id=u.unit_id,
            title=" > ".join(u.path),
            context=list(u.child_names),
        )
        for u in to_map
    ]
    assignments, method = map_items(items, spec, llm_fn)
    grouped: Dict[int, List[Unit]] = {idx: [] for idx in range(len(spec.titles))}
    for unit in units:
        if unit.preassigned is not None:
            grouped[unit.preassigned].append(unit)
            method[unit.unit_id] = "title"
        else:
            grouped[assignments[unit.unit_id]].append(unit)
    return grouped, method


__all__ = [
    "GUIDANCE_HEADER",
    "SUMMARY_ROLE",
    "ScaffoldSpec",
    "MappingItem",
    "EnforcementReport",
    "Unit",
    "normalize_title",
    "number_prefix",
    "spec_from_style",
    "get_scaffold_spec",
    "append_guideline",
    "build_mapping_prompt",
    "parse_assignments",
    "map_items",
    "make_llm_fn",
    "enforce_outline",
    "enforce_article_tree",
    "top_level_titles",
    "force_section_heading",
    "strip_leading_title",
    "demote_h1",
    "drop_unknown_citations",
    "build_units",
    "assign_units",
]
