"""Prompt-Style management for STORM / Co-STORM.

A *style* is a YAML file in this directory that bundles together:

- ``meta``        – id, display name, description (used by UI/API/logs).
- ``outline``     – freeform vs. fixed_scaffold; optional scaffold tree;
                    human-intervention policy (Co-STORM only).
- ``discussion``  – scope flags driving STORM/Co-STORM iteration behaviour.
- ``polish``      – toggles for the article-polish stage.
- ``writing``     – word-target ranges, citation conventions, references.
- ``rich_content``– booleans driving the shared rich-format prompt block.
- ``prompts``     – natural-language prompts for every dspy.Signature, plus
                    optional ``section_guidelines`` keyed by section title.

The codebase is style-agnostic: all behavioural variation is expressed
declaratively in YAML. Engine code never branches on ``style.id`` for
behaviour (it may, however, surface ``style.id`` / ``meta.display_name``
to the UI, persist them in run metadata, or log them).

A new style can be added by dropping a new ``<id>.yaml`` file in this
directory; no Python code change is required.
"""

from __future__ import annotations

import copy
import os
import threading
from typing import Any, Dict, List, Optional

import yaml


_STYLES_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_STYLE_ID = "wikipedia"

# Process-wide active style. Guarded by a lock so concurrent test runs
# don't race when activating different styles.
_active_lock = threading.RLock()
_active_style: Optional["Style"] = None


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------


class Style:
    """In-memory representation of a fully-resolved style YAML."""

    def __init__(self, data: Dict[str, Any], source_path: str):
        self._data = data
        self._source_path = source_path

        meta = data.get("meta", {}) or {}
        self.id: str = str(meta.get("id") or "")
        self.display_name: str = str(meta.get("display_name") or self.id)
        self.description: str = str(meta.get("description") or "")
        self.version = meta.get("version", 1)
        # Hidden styles (``meta.hidden: true``) load by id but are not offered in the UI dropdown.
        self.hidden: bool = bool(meta.get("hidden", False))
        # Position in the UI dropdown (ascending); the default Wiki style comes first unless set otherwise.
        self.order = meta.get("order", 0 if self.id == "wikipedia" else 100)

        # Sub-sections exposed as plain dicts; engines read declarative fields.
        self.outline: Dict[str, Any] = data.get("outline", {}) or {}
        self.discussion: Dict[str, Any] = data.get("discussion", {}) or {}
        self.polish: Dict[str, Any] = data.get("polish", {}) or {}
        self.writing: Dict[str, Any] = data.get("writing", {}) or {}
        self.rich_content: Dict[str, Any] = data.get("rich_content", {}) or {}

        prompts = data.get("prompts", {}) or {}
        # Separate `section_guidelines` from regular signature prompts.
        self._section_guidelines: Dict[str, str] = {
            str(k): str(v) for k, v in (prompts.get("section_guidelines") or {}).items()
        }
        self._prompts: Dict[str, str] = {
            str(k): str(v)
            for k, v in prompts.items()
            if k != "section_guidelines"
        }

    # ----- Accessors -------------------------------------------------------

    @property
    def source_path(self) -> str:
        return self._source_path

    @property
    def outline_style(self) -> str:
        """Either ``freeform`` or ``fixed_scaffold``."""
        return str(self.outline.get("style", "freeform")).lower()

    @property
    def scaffold(self) -> List[Dict[str, Any]]:
        return list(self.outline.get("scaffold") or [])

    @property
    def allow_dynamic_modification(self) -> bool:
        return bool(self.outline.get("allow_dynamic_modification", True))

    def prompt(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Look up a prompt by dotted key (e.g. ``storm_wiki.article_generation.WriteSection.intro``).

        Returns ``default`` (which itself defaults to ``None``) if the key is
        absent. Callers can fall back to the in-code docstring when a style
        chooses not to override a particular signature.
        """
        return self._prompts.get(key, default)

    def has_prompt(self, key: str) -> bool:
        return key in self._prompts

    def get_section_guideline(self, section_title: str) -> str:
        """Look up a per-section guideline for the given section title.

        Matching strategy:
          1. exact case-insensitive match,
          2. substring match (key contained in the title or vice versa).

        Returns an empty string if nothing matches.
        """
        if not section_title:
            return ""
        target = section_title.strip().lower()
        for key, value in self._section_guidelines.items():
            if key.strip().lower() == target:
                return value
        for key, value in self._section_guidelines.items():
            k = key.strip().lower()
            if k and (k in target or target in k):
                return value
        return ""

    def to_meta_dict(self) -> Dict[str, Any]:
        """Lightweight summary suitable for ``GET /styles`` and persisted run metadata."""
        return {
            "id": self.id,
            "display_name": self.display_name,
            "description": self.description,
            "version": self.version,
            "outline_style": self.outline_style,
        }


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _styles_dir() -> str:
    return _STYLES_DIR


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Style YAML at {path} must be a mapping at top level.")
    return loaded


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive deep merge. ``override`` wins on scalar / list collisions."""
    result: Dict[str, Any] = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if (
            k in result
            and isinstance(result[k], dict)
            and isinstance(v, dict)
        ):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _resolve(style_id: str, _seen: Optional[set] = None) -> Dict[str, Any]:
    """Resolve a style id to a flattened dict, honouring ``extends:`` chains."""
    seen = _seen or set()
    if style_id in seen:
        raise ValueError(f"Circular `extends` chain detected at style '{style_id}'.")
    seen.add(style_id)

    path = os.path.join(_styles_dir(), f"{style_id}.yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Style '{style_id}' not found in {_styles_dir()} (expected {path})."
        )
    raw = _load_yaml(path)
    parent_id = raw.get("extends")
    if parent_id:
        parent = _resolve(str(parent_id), _seen=seen)
        merged = _deep_merge(parent, raw)
        merged.pop("extends", None)
    else:
        merged = raw
    # Make sure meta.id reflects the *requested* style, not any parent.
    merged.setdefault("meta", {})
    merged["meta"]["id"] = style_id
    return merged


def _validate(data: Dict[str, Any], style_id: str) -> None:
    outline = data.get("outline") or {}
    o_style = str(outline.get("style", "freeform")).lower()
    if o_style not in ("freeform", "fixed_scaffold"):
        raise ValueError(
            f"Style '{style_id}': outline.style must be 'freeform' or "
            f"'fixed_scaffold' (got '{o_style}')."
        )
    if o_style == "fixed_scaffold":
        scaffold = outline.get("scaffold")
        if not scaffold or not isinstance(scaffold, list):
            raise ValueError(
                f"Style '{style_id}': outline.scaffold must be a non-empty "
                f"list when outline.style == 'fixed_scaffold'."
            )


def load(style_id: Optional[str] = None) -> Style:
    """Load a style by id. Defaults to the package's default style."""
    sid = style_id or _DEFAULT_STYLE_ID
    data = _resolve(sid)
    _validate(data, sid)
    return Style(data, source_path=os.path.join(_styles_dir(), f"{sid}.yaml"))


def list_styles(include_hidden: bool = False) -> List[Dict[str, Any]]:
    """List every style YAML in the package directory.

    Returns a list of meta dicts (id, display_name, description, version,
    outline_style), ordered by ``meta.order`` (Wiki first). Suitable for
    surfacing in a UI dropdown. Styles marked ``meta.hidden: true``
    (experimental) are skipped unless ``include_hidden``.
    """
    entries: List[Any] = []
    for filename in sorted(os.listdir(_styles_dir())):
        if not filename.endswith(".yaml"):
            continue
        sid = filename[: -len(".yaml")]
        try:
            style = load(sid)
            if style.hidden and not include_hidden:
                continue
            entries.append(style)
        except Exception:
            # A broken YAML in the directory should not poison the list call.
            continue
    entries.sort(key=lambda st: (st.order, st.id.lower()))
    return [st.to_meta_dict() for st in entries]


# ---------------------------------------------------------------------------
# Active-style API
# ---------------------------------------------------------------------------


def activate(style: Style) -> Style:
    """Set the process-wide active style and apply its prompt overrides.

    Applying the style overwrites the ``__doc__`` of every dspy.Signature
    referenced by the style YAML. dspy reads ``__doc__`` for instructions,
    so subsequent ``dspy.Predict`` / ``ChainOfThought`` calls automatically
    pick up the style's prompts without per-call-site plumbing.
    """
    global _active_style
    with _active_lock:
        _active_style = style
    # Imported here (not at module top) to break the import cycle with the
    # activator, which itself imports `Style` from this module.
    from . import _activator  # noqa: WPS433
    _activator.apply_style(style)
    return style


def get_active_style() -> Style:
    """Return the currently active style, lazily loading the default if needed."""
    global _active_style
    with _active_lock:
        if _active_style is None:
            _active_style = load()
        return _active_style


__all__ = [
    "Style",
    "load",
    "list_styles",
    "activate",
    "get_active_style",
]