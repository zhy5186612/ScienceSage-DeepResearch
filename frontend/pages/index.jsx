import Head from "next/head";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import katex from "katex";
import { Route, Globe, ScrollText, GraduationCap, Database, SendHorizontal } from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";
const RETRIEVER_OPTIONS = [
  { value: "Auto", label: "Auto", Icon: Route },
  { value: "Web", label: "Web", Icon: Globe },
  { value: "Paper", label: "Paper", Icon: GraduationCap },
  { value: "Patent", label: "Patent", Icon: ScrollText },
  { value: "SLR", label: "SLR", Icon: Database },
];
const MODE_OPTIONS = ["Storm", "Co-Storm"];

const normalizeModeLabel = (value) => {
  const mode = String(value || "").trim().toLowerCase();
  if (mode === "storm") {
    return "Storm";
  }
  return "Co-Storm";
};

// User-facing display labels for the two internal modes. The internal canonical
// values ("Co-Storm"/"Storm") remain unchanged so all backend logic and saved
// library items keep working; only what the user sees changes.
const MODE_DISPLAY_LABELS = { "Co-Storm": "CoPilot", "Storm": "AutoPilot" };
const toModeDisplayLabel = (value) => MODE_DISPLAY_LABELS[normalizeModeLabel(value)];

const parseStormExpertRole = (rawRole) => {
  const roleText = String(rawRole || "").trim();
  if (!roleText) {
    return { expertName: "Expert", expertDescription: "" };
  }
  const dividerIndex = roleText.indexOf(":");
  if (dividerIndex <= 0) {
    return { expertName: roleText, expertDescription: "" };
  }
  const expertName = roleText.slice(0, dividerIndex).trim() || "Expert";
  const expertDescription = roleText.slice(dividerIndex + 1).trim();
  return { expertName, expertDescription };
};

const STARTUP_PROGRESS_STEPS = [
  "Start getting familiar with the topic by chatting with multiple LLM experts (Step 1 / 5)",
  "Organizing collected information (Step 2 / 5)",
  "Inserting collected information into knowledge base (Step 3 / 5)",
  "Synthesizing background information discussion utterances (Step 4 / 5)",
  "Compiling the final report (Step 5 / 5)",
];
const STARTUP_PROGRESS_DEFAULT_DETAILS = {
  1: "Collecting expert perspectives and browsing supporting sources.",
  2: "Structuring and deduplicating collected evidence.",
  3: "Injecting vetted information into the knowledge base.",
  4: "Drafting background discussion utterances from the knowledge base.",
  5: "Compiling and formatting the report output.",
};
const STORM_STARTUP_PROGRESS_STEPS = [
  "Researching the topic by chatting with multiple LLM experts (Step 1 / 5)",
  "Generating the article outline (Step 2 / 5)",
  "Drafting the article from collected information (Step 3 / 5)",
  "Polishing the article (Step 4 / 5)",
  "Compiling the final report (Step 5 / 5)",
];
const STORM_STARTUP_PROGRESS_DEFAULT_DETAILS = {
  1: "Collecting expert perspectives and browsing supporting sources.",
  2: "Structuring section headings from collected evidence.",
  3: "Drafting the article with inline citations.",
  4: "Polishing the draft and finalizing formatting.",
  5: "Compiling the final report and saving artifacts.",
};
// Phrase patterns used to advance step counters when parsing Storm log lines.
// Order matters: each line is tested against every rule and the highest matched
// step wins (so later-stage markers override earlier ones for the same line).
const STORM_STEP_PHRASE_RULES = [
  { step: 1, pattern: /Researching the topic by chatting with multiple LLM experts/i },
  { step: 1, pattern: /Step\s*1\s*\/\s*5/i },
  { step: 1, pattern: /Collecting expert perspectives/i },
  { step: 1, pattern: /Generated\s+\d+\s+expert persona/i },
  { step: 1, pattern: /Identified\s+\d+\s+expert persona/i },
  { step: 1, pattern: /Identifying expert perspectives/i },
  { step: 1, pattern: /^Persona:\s/i },
  { step: 1, pattern: /Persona\s+'.+?'\s+completed/i },
  { step: 1, pattern: /Retrieved\s+\d+\s+unique supporting source/i },
  { step: 1, pattern: /Information gathering started/i },
  { step: 1, pattern: /Information gathering complete/i },
  { step: 1, pattern: /^Q&A turn\s+\d+/i },
  { step: 1, pattern: /Finish browsing\s+\S+/i },
  { step: 1, pattern: /…and\s+\d+\s+more source\(s\)\s+browsed/i },
  { step: 2, pattern: /Organizing collected information into a knowledge base/i },
  { step: 2, pattern: /Direct outline drafted/i },
  { step: 2, pattern: /Outline refined/i },
  { step: 2, pattern: /Generating the article outline/i },
  { step: 2, pattern: /Step\s*2\s*\/\s*5/i },
  { step: 2, pattern: /Outline generated with\s+\d+\s+section heading/i },
  { step: 2, pattern: /^Section:\s/i },
  { step: 2, pattern: /…and\s+\d+\s+more section/i },
  { step: 3, pattern: /Drafting the article from collected information/i },
  { step: 3, pattern: /Step\s*3\s*\/\s*5/i },
  { step: 3, pattern: /Drafted\s+\d+\s+section\(s\)\s+totaling/i },
  { step: 3, pattern: /Inline citations used/i },
  { step: 3, pattern: /^Drafted section:\s/i },
  { step: 4, pattern: /Polishing the article/i },
  { step: 4, pattern: /Step\s*4\s*\/\s*5/i },
  { step: 4, pattern: /Polished article from\s+~?\d+/i },
  { step: 4, pattern: /Polished article\s+\(/i },
  { step: 4, pattern: /Added the lead section/i },
  { step: 4, pattern: /Final citations retained/i },
  { step: 5, pattern: /Compiling the final report/i },
  { step: 5, pattern: /Step\s*5\s*\/\s*5/i },
  { step: 5, pattern: /Saved report\.md/i },
  { step: 5, pattern: /Compiled\s+\d+\s+reference entry/i },
  { step: 5, pattern: /Saved storm_conversation\.json/i },
  { step: 5, pattern: /Saved instance_dump\.json/i },
  { step: 5, pattern: /Storm pipeline finished/i },
];
const GKP_PROGRESS_STEPS = [
  "Deciding utterance intent",
  "Drafting utterance",
  "Reviewing discourse history",
  "Browsing the Internet",
  "Start polishing utterance",
  "Start inserting information into mind map",
  "Generating a new conversational turn",
];
const MODERATOR_PROGRESS_STEPS = [
  "Generating a new conversation turn",
  "Start re-organizing mind map",
];
const EXPERT_PROGRESS_STEPS = [
  "Deciding utterance intent",
  "Drafting utterance",
  "Reviewing discourse history",
  "Browsing the Internet",
  "Start polishing utterance",
  "Start inserting information into mind map",
  "Generating a new conversational turn",
];
const PROCEED_KEYWORDS = new Set([
  "proceed",
  "next",
  "continue",
  "ok",
  "okay",
  "yes",
  "y",
  "done",
  "satisfied",
  "good",
]);
const REPORT_KEYWORDS = new Set([
  "report",
  "show report",
  "proceed to report",
  "go to report",
]);
const PERSONA_NAME_COLORS = [
  "#1d4ed8",
  "#0f766e",
  "#b45309",
  "#7c3aed",
  "#be123c",
  "#0369a1",
  "#15803d",
  "#7f1d1d",
  "#4338ca",
  "#9a3412",
  "#065f46",
  "#4c1d95",
];
const MODERATOR_TITLE_COLOR = "#e11d48";
const POST_TURN_UPDATING_MIN_MS = 900;
const POST_TURN_SYNC_MAX_WAIT_MS = 12000;
const POST_TURN_SYNC_FORCE_COMPLETE_MS = 45000;
const POST_TURN_SYNC_ABSOLUTE_MAX_MS = 60000;
const TERMINAL_RUN_STATUSES = new Set(["failed", "finished", "stopped"]);
const isTerminalRunStatus = (value) => TERMINAL_RUN_STATUSES.has(String(value || "").toLowerCase());
const THUMBS_UP_REASON_OPTIONS = [
  { id: "accurate", label: "Accurate" },
  { id: "helpful", label: "Helpful" },
  { id: "clear_explanation", label: "Clear explanation" },
  { id: "well_formatted", label: "Well formatted" },
  { id: "good_examples", label: "Good examples" },
  { id: "easy_to_understand", label: "Easy to understand" },
  { id: "relevant", label: "Relevant to my question" },
  { id: "good_code_solution", label: "Good code solution" },
  { id: "insightful", label: "Insightful or informative" },
];
const THUMBS_DOWN_REASON_OPTIONS = [
  { id: "incorrect_answer", label: "Incorrect answer" },
  { id: "missing_details", label: "Missing details" },
  { id: "irrelevant", label: "Irrelevant" },
  { id: "confusing_explanation", label: "Confusing explanation" },
  { id: "code_error", label: "Code error" },
  { id: "too_verbose", label: "Too verbose" },
  { id: "flowchart_simple_linear", label: "Flowchart too simple or linear" },
];
const createPersonaActionState = () => ({
  vote: null,
  feedbackPanelVisible: false,
  comment: "",
  draft: "",
  commentTouched: false,
  editing: false,
  likedReasons: {},
  likedOther: "",
  likeSubmitted: false,
  lastLikeNotes: [],
  dislikedReasons: {},
  dislikedOther: "",
  dislikeSubmitted: false,
  lastDislikeNotes: [],
});

const buildArtifactSignature = (value) => {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
};


const escapeHtml = (value) =>
  value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

const slugifyHeading = (value) => {
  // Unicode-aware slug: keep letters/digits across all scripts (CJK, Cyrillic,
  // Arabic, Thai, ...) so non-Latin headings produce stable, distinct anchors.
  // The previous ASCII-only regex collapsed every CJK heading to "section",
  // which broke left-panel navigation. Falls back to an encoded form, then a
  // stable hash, so a non-empty heading never yields an empty/duplicate slug.
  const raw = String(value || "").trim().toLowerCase();
  if (!raw) {
    return "section";
  }
  let slug = "";
  try {
    // \p{L} letters and \p{N} numbers require the unicode flag.
    slug = raw
      .replace(/[^\p{L}\p{N}]+/gu, "-")
      .replace(/^-+|-+$/g, "");
  } catch (err) {
    // Older engines without unicode property escapes: keep ASCII alnum plus any
    // non-ASCII char (so CJK is preserved), then collapse separators.
    slug = raw
      .replace(/[^a-z0-9\u0080-\uffff]+/g, "-")
      .replace(/^-+|-+$/g, "");
  }
  if (slug) {
    // Encode so the id is always a valid, ASCII-safe anchor target while still
    // being unique per distinct heading.
    return encodeURIComponent(slug);
  }
  // Last-resort stable hash so distinct non-empty headings don't collide.
  let hash = 0;
  for (let i = 0; i < raw.length; i += 1) {
    hash = (hash * 31 + raw.charCodeAt(i)) >>> 0;
  }
  return `section-${hash.toString(36)}`;
};

const buildHeadingMap = (reportText) => {
  const headings = [];
  const slugCounts = {};
  reportText.split("\n").forEach((line) => {
    const match = line.match(/^(#{1,6})\s+(.+)$/);
    if (!match) {
      return;
    }
    const level = match[1].length;
    const title = match[2].trim();
    const slugBase = slugifyHeading(title);
    slugCounts[slugBase] = (slugCounts[slugBase] || 0) + 1;
    let slug = slugBase;
    if (slugCounts[slugBase] > 1) {
      slug = `${slugBase}-${slugCounts[slugBase]}`;
    }
    headings.push({ title, id: slug, level });
  });
  return headings;
};

const CJK_REF_PATTERN = /[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]/;

const extractReferenceUrlsFromLogs = (logs, maxItems = 80) => {
  const results = [];
  const seen = new Set();
  (logs || []).forEach((raw) => {
    const line = String(raw || "").trim();
    if (!line) {
      return;
    }
    const match = line.match(/Finish browsing\s+(\S+)/i);
    if (!match || !match[1]) {
      return;
    }
    const url = match[1].replace(/[),.;]+$/g, "").trim();
    if (!url || seen.has(url)) {
      return;
    }
    seen.add(url);
    results.push(url);
  });
  if (results.length <= maxItems) {
    return results;
  }
  return results.slice(0, maxItems);
};

const buildFallbackReferenceTitle = (url, cite) => {
  const patentMatch = String(url || "").match(/\/patent\/([^/?#]+)/i);
  if (patentMatch && patentMatch[1]) {
    return `Patent ${String(patentMatch[1]).trim()}`;
  }
  return `Reference ${cite}`;
};

const normalizeUrlKey = (url) =>
  String(url || "")
    .trim()
    .toLowerCase()
    .replace(/[?#].*$/, "")
    .replace(/\/+$/, "");

const pickUnusedFallbackUrl = (fallbackUrls, usedUrlKeys, cursorRef) => {
  const urls = Array.isArray(fallbackUrls) ? fallbackUrls : [];
  const used = usedUrlKeys || new Set();
  const cursor = cursorRef || { index: 0 };
  while (cursor.index < urls.length) {
    const candidate = String(urls[cursor.index] || "").trim();
    cursor.index += 1;
    if (!candidate) {
      continue;
    }
    const key = normalizeUrlKey(candidate);
    if (key && used.has(key)) {
      continue;
    }
    if (key) {
      used.add(key);
    }
    return candidate;
  }
  return "";
};

const buildCitationMap = (instanceDump, reportText = "", retrieverMode = "websearch", startupLogs = []) => {
  const knowledgeBase = instanceDump?.knowledge_base || {};
  const infoDict = knowledgeBase.info_uuid_to_info_dict || {};
  const citationMap = {};
  if (infoDict && typeof infoDict === "object") {
    Object.values(infoDict).forEach((info) => {
      const citeValue = info.citation_uuid || info.citation_id || info.citation || "";
      const cite = Number.parseInt(citeValue, 10);
      if (!Number.isNaN(cite)) {
        const title = String(info.title || "").trim();
        const safeTitle = title && !CJK_REF_PATTERN.test(title)
          ? title
          : buildFallbackReferenceTitle(info.url || "", cite);
        citationMap[cite] = {
          url: info.url || "",
          title: safeTitle || info.url || `Reference ${cite}`,
        };
      }
    });
  }
  const citedNumbers = Array.from(extractCitations(reportText)).sort((a, b) => a - b);
  const fallbackUrls = extractReferenceUrlsFromLogs(startupLogs, 160);
  const usedUrlKeys = new Set(
    Object.values(citationMap)
      .map((entry) => normalizeUrlKey(entry?.url || ""))
      .filter(Boolean)
  );
  const fallbackCursor = { index: 0 };
  citedNumbers.forEach((cite) => {
    if (citationMap[cite]) {
      return;
    }
    const fallbackUrl = pickUnusedFallbackUrl(fallbackUrls, usedUrlKeys, fallbackCursor);
    citationMap[cite] = {
      url: fallbackUrl,
      title: buildFallbackReferenceTitle(fallbackUrl, cite),
    };
  });
  const seenCitesByUrl = {};
  citedNumbers.forEach((cite) => {
    const entry = citationMap[cite];
    const currentUrlKey = normalizeUrlKey(entry?.url || "");
    if (!currentUrlKey) {
      return;
    }
    if (!seenCitesByUrl[currentUrlKey]) {
      seenCitesByUrl[currentUrlKey] = cite;
      return;
    }
    const replacementUrl = pickUnusedFallbackUrl(fallbackUrls, usedUrlKeys, fallbackCursor);
    if (!replacementUrl) {
      return;
    }
    citationMap[cite] = {
      ...entry,
      url: replacementUrl,
      title: buildFallbackReferenceTitle(replacementUrl, cite),
    };
  });
  if (String(retrieverMode || "").toLowerCase() === "patent") {
    let nextCite = Math.max(
      0,
      ...Object.keys(citationMap)
        .map((key) => Number.parseInt(key, 10))
        .filter((value) => Number.isFinite(value))
    );
    fallbackUrls.forEach((url) => {
      const normalized = normalizeUrlKey(url);
      if (!normalized || usedUrlKeys.has(normalized)) {
        return;
      }
      usedUrlKeys.add(normalized);
      nextCite += 1;
      citationMap[nextCite] = {
        url,
        title: buildFallbackReferenceTitle(url, nextCite),
      };
    });
  }
  return citationMap;
};
const getCitationUrl = (entry, cite) => {
  if (entry && entry.url) {
    const url = String(entry.url).trim();
    if (url.toLowerCase().startsWith("weaviate://")) {
      return "";
    }
    if (/^https?:\/\//i.test(url)) {
      return url;
    }
  }
  const title = entry && entry.title ? String(entry.title).trim() : "";
  if (!title || /^Reference\s+\d+$/i.test(title)) {
    return "";
  }
  const query = title;
  return `https://scholar.google.com/scholar?q=${encodeURIComponent(query)}`;
};

// Collapse immediately-repeated identical citation markers, e.g. "[5][5]" ->
// "[5]", while preserving distinct adjacent markers like "[5][11]" and
// "[1][2]". The backend now dedupes at generation time, but legacy/in-flight
// conversations may still contain identical repeats, so we defensively clean
// them on render too.
const dedupeAdjacentCitations = (text) => {
  if (!text || text.indexOf("[") === -1) {
    return text;
  }
  return text.replace(/(?:\[\d+\])+/g, (run) => {
    const seen = new Set();
    const ordered = [];
    const indices = run.match(/\[(\d+)\]/g) || [];
    indices.forEach((marker) => {
      const idx = marker.slice(1, -1);
      if (!seen.has(idx)) {
        seen.add(idx);
        ordered.push(idx);
      }
    });
    return ordered.map((idx) => `[${idx}]`).join("");
  });
};

const linkifyCitations = (text, citationMap) =>
  text.replace(/\[(\d+)\]/g, (match, raw) => {
    const cite = Number.parseInt(raw, 10);
    const entry = citationMap[cite];
    const url = getCitationUrl(entry, cite);
    if (url) {
      return `<a href="${url}" target="_blank" rel="noreferrer">[${cite}]</a>`;
    }
    return match;
  });

const applyEmphasis = (text) =>
  text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/\*([^*]+)\*/g, "<em>$1</em>");

const findNextInlineDollar = (text, from) => {
  let idx = text.indexOf("$", from);
  while (idx != -1) {
    if (text[idx - 1] != "\\" && text[idx + 1] != "$") {
      return idx;
    }
    idx = text.indexOf("$", idx + 1);
  }
  return -1;
};

const findClosingDollar = (text, from) => {
  let idx = text.indexOf("$", from);
  while (idx != -1) {
    if (text[idx - 1] != "\\" && text[idx + 1] != "$") {
      return idx;
    }
    idx = text.indexOf("$", idx + 1);
  }
  return -1;
};

const splitInlineMathSegments = (text) => {
  const segments = [];
  let cursor = 0;
  while (cursor < text.length) {
    const dollarIndex = findNextInlineDollar(text, cursor);
    const parenIndex = text.indexOf("\\(", cursor);
    let nextIndex = -1;
    let startDelim = "";
    let endDelim = "";
    if (dollarIndex != -1 && (parenIndex == -1 || dollarIndex < parenIndex)) {
      nextIndex = dollarIndex;
      startDelim = "$";
      endDelim = "$";
    } else if (parenIndex != -1) {
      nextIndex = parenIndex;
      startDelim = "\\(";
      endDelim = "\\)";
    }
    if (nextIndex == -1) {
      segments.push({ type: "text", value: text.slice(cursor) });
      break;
    }
    if (nextIndex > cursor) {
      segments.push({ type: "text", value: text.slice(cursor, nextIndex) });
    }
    let endIndex = -1;
    if (startDelim == "$") {
      endIndex = findClosingDollar(text, nextIndex + 1);
    } else {
      endIndex = text.indexOf(endDelim, nextIndex + startDelim.length);
    }
    if (endIndex == -1) {
      segments.push({ type: "text", value: text.slice(nextIndex) });
      break;
    }
    const latex = text.slice(nextIndex + startDelim.length, endIndex);
    segments.push({ type: "math", value: latex });
    cursor = endIndex + endDelim.length;
  }
  return segments;
};

const splitBlockMathSegments = (text) => {
  const normalizeMalformedDisplayMath = (raw) => {
    const lines = (raw || "").split("\n");
    const normalized = [];
    const malformedFence = /^\s*\$\$\s*\$\$\s*$/;
    let i = 0;
    while (i < lines.length) {
      if (!malformedFence.test(lines[i])) {
        normalized.push(lines[i]);
        i += 1;
        continue;
      }
      let j = i + 1;
      while (j < lines.length && !malformedFence.test(lines[j])) {
        j += 1;
      }
      if (j < lines.length) {
        const inner = lines.slice(i + 1, j).join("\n").trim();
        if (inner) {
          normalized.push("$$");
          normalized.push(inner);
          normalized.push("$$");
        } else {
          normalized.push("$$");
          normalized.push("$$");
        }
        i = j + 1;
        continue;
      }
      normalized.push(lines[i]);
      i += 1;
    }
    return normalized.join("\n");
  };

  const normalizedText = normalizeMalformedDisplayMath(text || "");
  const segments = [];
  let cursor = 0;
  while (cursor < normalizedText.length) {
    const dollarIndex = normalizedText.indexOf("$$", cursor);
    const bracketIndex = normalizedText.indexOf("\\[", cursor);
    let nextIndex = -1;
    let startDelim = "";
    let endDelim = "";
    if (dollarIndex != -1 && (bracketIndex == -1 || dollarIndex < bracketIndex)) {
      nextIndex = dollarIndex;
      startDelim = "$$";
      endDelim = "$$";
    } else if (bracketIndex != -1) {
      nextIndex = bracketIndex;
      startDelim = "\\[";
      endDelim = "\\]";
    }
    if (nextIndex == -1) {
      segments.push({ type: "text", value: normalizedText.slice(cursor) });
      break;
    }
    if (nextIndex > cursor) {
      segments.push({ type: "text", value: normalizedText.slice(cursor, nextIndex) });
    }
    const endIndex = normalizedText.indexOf(endDelim, nextIndex + startDelim.length);
    if (endIndex == -1) {
      segments.push({ type: "text", value: normalizedText.slice(nextIndex) });
      break;
    }
    const latex = normalizedText.slice(nextIndex + startDelim.length, endIndex);
    segments.push({ type: "blockMath", value: latex });
    cursor = endIndex + endDelim.length;
  }
  return segments;
};

const extractEquationLabel = (latex) => {
  const match = latex.match(/\\label\{([^}]+)\}/);
  return match ? match[1] : null;
};

const stripEquationLabels = (latex) =>
  latex.replace(/\\label\{[^}]+\}/g, "").trim();

const collectEquationLabels = (segments) => {
  let counter = 0;
  const labelMap = {};
  segments.forEach((segment) => {
    if (segment.type != "blockMath") {
      return;
    }
    counter += 1;
    const label = extractEquationLabel(segment.value);
    if (label && !labelMap[label]) {
      labelMap[label] = counter;
    }
  });
  return labelMap;
};

const replaceEquationRefs = (text, labelMap) =>
  text.replace(/\\(eqref|ref)\{([^}]+)\}/g, (match, kind, label) => {
    const number = labelMap[label];
    if (!number) {
      return match;
    }
    return kind == "eqref" ? `(${number})` : `${number}`;
  });

const renderInlineMathHtml = (text, labelMap, citationMap) => {
  const resolved = replaceEquationRefs(text, labelMap);
  const segments = splitInlineMathSegments(resolved);
  return segments
    .map((segment) => {
      if (segment.type == "text") {
        const safeText = escapeHtml(segment.value);
        return applyEmphasis(linkifyCitations(safeText, citationMap));
      }
      try {
        return katex.renderToString(segment.value, { throwOnError: false });
      } catch (err) {
        return escapeHtml(segment.value);
      }
    })
    .join("");
};

const renderBlockEquationHtml = (latex, number, withNumber) => {
  const cleaned = stripEquationLabels(latex);
  let mathHtml = "";
  try {
    mathHtml = katex.renderToString(cleaned, { displayMode: true, throwOnError: false });
  } catch (err) {
    mathHtml = `<pre>${escapeHtml(cleaned)}</pre>`;
  }
  const numberHtml = withNumber ? `<div class=\"equation-number\">(${number})</div>` : "";
  return `<div class=\"equation\">${mathHtml}${numberHtml}</div>`;
};

const sanitizeMermaidLine = (line, options = {}) => {
  const forStart = Boolean(options.forStart);
  let cleaned = String(line || "").replace(/\r/g, "");
  cleaned = cleaned.replace(/^\s*>+\s*/, "");
  cleaned = cleaned.replace(/^\s*(?:[-*+]\s+|\d+[.)]\s+)/, "");
  cleaned = cleaned.replace(/^\s*[>"'`]+/, "");
  cleaned = cleaned.replace(/[>"'`]+\s*$/, "");
  cleaned = cleaned.trim();
  if (!forStart) {
    // Normalize Mermaid branch labels from: A -- "Yes" --> B  =>  A -->|Yes| B
    cleaned = cleaned.replace(/--\s*["']([^"'\n]+)["']\s*-->/g, (_m, label) => {
      const text = String(label || "")
        .replace(/\s+/g, " ")
        .replace(/["'`]/g, "")
        .trim();
      return text ? `-->|${text}|` : "-->";
    });
  }
  if (forStart) {
    const match = cleaned.match(/\b(graph|flowchart)\s+(TD|TB|BT|LR|RL)\b.*$/i);
    const startLine = match ? match[0].trim() : cleaned;
    return startLine.replace(/^graph\b/i, "flowchart");
  }
  return cleaned;
};

const looksLikeMermaidStart = (line) =>
  /\b(graph|flowchart)\s+(TD|TB|BT|LR|RL)\b/i.test(sanitizeMermaidLine(line, { forStart: true }));

const looksLikeMermaidBody = (line) => {
  const stripped = sanitizeMermaidLine(line);
  if (!stripped) {
    return false;
  }
  if (/^(%%|subgraph\b|end\b|classDef\b|class\b|style\b|linkStyle\b|click\b)/i.test(stripped)) {
    return true;
  }
  if (["-->", "---", "==>", "-.->", "<-->", ":::"] .some((token) => stripped.includes(token))) {
    return true;
  }
  if (/^[A-Za-z0-9_]+\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})\s*(:::[A-Za-z0-9_-]+)?\s*$/.test(stripped)) {
    return true;
  }
  if (/^[A-Za-z0-9_]+\s*-->/.test(stripped) || /^[A-Za-z0-9_]+\s*-.->/.test(stripped) || /^[A-Za-z0-9_]+\s*==>/.test(stripped)) {
    return true;
  }
  if (stripped.includes("|") && (stripped.includes("--") || stripped.includes("->"))) {
    return true;
  }
  return false;
};

const expandInlineMermaidLine = (line) => {
  const start = sanitizeMermaidLine(line, { forStart: true });
  const match = start.match(/^(?:flowchart|graph)\s+(TD|TB|BT|LR|RL)\b(.*)$/i);
  if (!match) {
    return [];
  }
  const direction = match[1].toUpperCase();
  let remainder = String(match[2] || "").trim();
  if (!remainder) {
    return [`flowchart ${direction}`];
  }
  // Normalize Mermaid's "-- label -->" syntax into edge-label form when present.
  remainder = remainder.replace(/\s+--\s+([^-\n][^>]*?)\s+-->\s+/g, (_m, label) => {
    const text = normalizeMermaidLabelText(label || "");
    return text ? ` -->|${text}| ` : " --> ";
  });
  const edgePattern = /([A-Za-z0-9_]+\s*(?:\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*(?:-->|-.->|==>|---|<-->)\s*(?:\|[^|]*\|\s*)?[A-Za-z0-9_]+\s*(?:\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?)/g;
  let edges = [];
  let edgeMatch;
  while ((edgeMatch = edgePattern.exec(remainder)) !== null) {
    const edgeLine = sanitizeMermaidLine(edgeMatch[1]);
    if (edgeLine) {
      edges.push(edgeLine);
    }
  }
  const splitInlineEdges = (source) => {
    const text = String(source || "").trim();
    if (!text) {
      return [];
    }
    const parts = [];
    let startIndex = 0;
    let squareDepth = 0;
    let parenDepth = 0;
    let curlyDepth = 0;
    const isEdgeStartAt = (idx) =>
      /^[A-Za-z0-9_]+\s*(?:-->|-.->|==>|---|<-->)/.test(text.slice(idx));
    for (let idx = 0; idx < text.length; idx += 1) {
      if (
        idx > startIndex
        && squareDepth === 0
        && parenDepth === 0
        && curlyDepth === 0
        && /\s/.test(text[idx - 1] || "")
        && isEdgeStartAt(idx)
      ) {
        const chunk = text.slice(startIndex, idx).trim();
        if (/(-->|-.->|==>|---|<-->)/.test(chunk)) {
          parts.push(chunk);
          startIndex = idx;
        }
      }
      const ch = text[idx];
      if (ch === "[") {
        squareDepth += 1;
      } else if (ch === "]") {
        squareDepth = Math.max(0, squareDepth - 1);
      } else if (ch === "(") {
        parenDepth += 1;
      } else if (ch === ")") {
        parenDepth = Math.max(0, parenDepth - 1);
      } else if (ch === "{") {
        curlyDepth += 1;
      } else if (ch === "}") {
        curlyDepth = Math.max(0, curlyDepth - 1);
      }
    }
    const tail = text.slice(startIndex).trim();
    if (/(-->|-.->|==>|---|<-->)/.test(tail)) {
      parts.push(tail);
    }
    return parts;
  };
  const arrowMatches = remainder.match(/-->|-.->|==>|---|<-->/g) || [];
  if (edges.length === 0 || (arrowMatches.length > 1 && edges.length < arrowMatches.length)) {
    const scannedEdges = splitInlineEdges(remainder)
      .map((item) => sanitizeMermaidLine(item))
      .filter(Boolean);
    if (scannedEdges.length > edges.length) {
      edges = scannedEdges;
    }
  }
  if (edges.length === 0) {
    return [start];
  }
  return [`flowchart ${direction}`, ...edges];
};

const normalizeMermaidFences = (text) => {
  const source = String(text || "");
  if (!source.includes("```")) {
    return source;
  }
  return source.replace(/```([^\n`]*)\n([\s\S]*?)\n```/g, (full, lang, body) => {
    const normalizedLang = String(lang || "").trim().toLowerCase();
    if (normalizedLang === "mermaid") {
      return full;
    }
    const lines = String(body || "").split("\n");
    let firstIdx = -1;
    for (let idx = 0; idx < lines.length; idx += 1) {
      if (sanitizeMermaidLine(lines[idx])) {
        firstIdx = idx;
        break;
      }
    }
    if (firstIdx < 0 || !looksLikeMermaidStart(lines[firstIdx])) {
      return full;
    }
    const hasBody = lines.slice(firstIdx + 1).some((line) => looksLikeMermaidBody(line));
    if (!hasBody) {
      const inlineExpanded = expandInlineMermaidLine(lines[firstIdx]);
      if (inlineExpanded.length >= 2) {
        return `\`\`\`mermaid\n${inlineExpanded.join("\n")}\n\`\`\``;
      }
      const startLine = sanitizeMermaidLine(lines[firstIdx], { forStart: true });
      if (startLine) {
        return `\`\`\`mermaid\n${startLine}\n\`\`\``;
      }
      return full;
    }
    const normalizedLines = [];
    lines.forEach((line, idx) => {
      const cleaned = idx === firstIdx
        ? sanitizeMermaidLine(line, { forStart: true })
        : sanitizeMermaidLine(line);
      if (!cleaned) {
        return;
      }
      if (idx === firstIdx || looksLikeMermaidBody(cleaned)) {
        normalizedLines.push(cleaned);
      }
    });
    if (normalizedLines.length < 2) {
      const inlineExpanded = expandInlineMermaidLine(lines[firstIdx]);
      if (inlineExpanded.length >= 2) {
        return `\`\`\`mermaid\n${inlineExpanded.join("\n")}\n\`\`\``;
      }
      const startLine = sanitizeMermaidLine(lines[firstIdx], { forStart: true });
      if (startLine) {
        return `\`\`\`mermaid\n${startLine}\n\`\`\``;
      }
      return full;
    }
    return `\`\`\`mermaid\n${normalizedLines.join("\n")}\n\`\`\``;
  });
};

const wrapPlainMermaidBlocks = (text) => {
  const lines = String(text || "").split("\n");
  const output = [];
  let i = 0;
  let inFence = false;

  while (i < lines.length) {
    const line = lines[i];
    const stripped = String(line || "").trim();

    if (stripped.startsWith("```")) {
      inFence = !inFence;
      output.push(line);
      i += 1;
      continue;
    }

    if (inFence || !looksLikeMermaidStart(line)) {
      output.push(line);
      i += 1;
      continue;
    }

    const block = [sanitizeMermaidLine(line, { forStart: true })];
    let j = i + 1;
    while (j < lines.length) {
      const nxt = lines[j];
      const nxtStripped = sanitizeMermaidLine(nxt);
      if (!nxtStripped || nxtStripped.startsWith("```") || /^#{1,6}\s+/.test(nxtStripped)) {
        break;
      }
      if (looksLikeMermaidBody(nxt)) {
        block.push(nxtStripped);
        j += 1;
        continue;
      }
      break;
    }

    if (block.length >= 2) {
      output.push("```mermaid");
      output.push(...block);
      output.push("```");
      i = j;
      continue;
    }

    const inlineExpanded = expandInlineMermaidLine(line);
    if (inlineExpanded.length >= 2) {
      output.push("```mermaid");
      output.push(...inlineExpanded);
      output.push("```");
      i += 1;
      continue;
    }

    const unresolvedInlineMermaid =
      /(?:-->|-.->|==>|---|<-->)/.test(sanitizeMermaidLine(line))
      && looksLikeMermaidStart(line);
    if (unresolvedInlineMermaid) {
      const startLine = sanitizeMermaidLine(line, { forStart: true });
      if (startLine) {
        output.push("```mermaid");
        output.push(startLine);
        output.push("```");
        i += 1;
        continue;
      }
    }

    output.push(line);
    i += 1;
  }

  return output.join("\n");
};

const splitMermaidSegments = (text) => {
  const normalizedText = wrapPlainMermaidBlocks(normalizeMermaidFences(text || ""));
  const segments = [];
  const pattern = /```mermaid\s*\n([\s\S]*?)\n```(?:\s*\n(?:\*([^*\n]+)\*|_([^_\n]+)_|(?:Caption|Figure)\s*:\s*([^\n]+)))?/gi;
  let lastIndex = 0;
  let match;
  while ((match = pattern.exec(normalizedText)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ type: "text", value: normalizedText.slice(lastIndex, match.index) });
    }
    const captionRaw = String(match[2] || match[3] || match[4] || "").trim();
    const normalizedCaption = captionRaw.replace(/^(?:caption|figure)\s*:\s*/i, "").trim();
    segments.push({
      type: "mermaid",
      diagram: (match[1] || "").trim(),
      caption: normalizedCaption,
    });
    lastIndex = pattern.lastIndex;
  }
  if (lastIndex < normalizedText.length) {
    segments.push({ type: "text", value: normalizedText.slice(lastIndex) });
  }
  return segments.length ? segments : [{ type: "text", value: normalizedText }];
};

// Normalize the various edge-label spellings the model emits into mermaid's
// canonical pipe form, and split a single physical line that chains multiple
// arrows (A --> B --> C) into one edge per line. Both are required so the
// canonical rebuild (single src->dst regex) does not silently drop nodes/edges.
const normalizeMermaidEdgeLine = (line) => {
  let cleaned = String(line || "");
  // "A -- label --> B"  ->  "A -->|label| B"  (unquoted/empty edge labels)
  cleaned = cleaned.replace(
    /\s--\s*([^->\n][^>\n]*?)?\s*-->\s/g,
    (_m, label) => {
      const text = normalizeMermaidLabelText(label || "");
      return text ? ` -->|${text}| ` : " --> ";
    }
  );
  // Collapse any stray empty "--  -->" left behind.
  cleaned = cleaned.replace(/\s--\s+-->\s/g, " --> ");
  return cleaned;
};

const splitChainedMermaidEdges = (line) => {
  const text = normalizeMermaidEdgeLine(line).trim();
  if (!text) {
    return [];
  }
  const arrows = text.match(/-->|-\.->|==>|---|<-->/g) || [];
  if (arrows.length <= 1) {
    return [text];
  }
  // Tokenize into [node][arrow][node][arrow]... respecting bracket depth so
  // arrows inside labels are never treated as separators.
  const tokenPattern =
    /([A-Za-z0-9_]+\s*(?:\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?)|(\|[^|]*\|)|(-->|-\.->|==>|---|<-->)/g;
  const nodes = [];
  const ops = [];
  let pendingLabel = "";
  let match;
  while ((match = tokenPattern.exec(text)) !== null) {
    if (match[1]) {
      nodes.push(match[1].trim());
    } else if (match[2]) {
      pendingLabel = match[2];
    } else if (match[3]) {
      ops.push({ op: match[3], label: pendingLabel });
      pendingLabel = "";
    }
  }
  if (nodes.length < 2 || ops.length < 1) {
    return [text];
  }
  const edges = [];
  for (let i = 0; i < ops.length && i + 1 < nodes.length; i += 1) {
    const { op, label } = ops[i];
    const labelPart = label ? `${label} ` : "";
    edges.push(`${nodes[i]} ${op} ${labelPart}${nodes[i + 1]}`.replace(/\s+/g, " ").trim());
  }
  return edges.length ? edges : [text];
};

const normalizeMermaidDiagram = (diagram) => {
  const lines = String(diagram || "").split("\n");
  let startIdx = -1;
  for (let idx = 0; idx < lines.length; idx += 1) {
    if (looksLikeMermaidStart(lines[idx])) {
      startIdx = idx;
      break;
    }
  }
  if (startIdx < 0) {
    return String(diagram || "").trim();
  }
  const normalized = [];
  for (let idx = startIdx; idx < lines.length; idx += 1) {
    if (idx === startIdx) {
      const startLine = sanitizeMermaidLine(lines[idx], { forStart: true });
      if (startLine) {
        normalized.push(startLine);
      }
      continue;
    }
    const cleaned = sanitizeMermaidLine(lines[idx]);
    if (!cleaned || !looksLikeMermaidBody(cleaned)) {
      continue;
    }
    // Expand chained edges and normalize edge-label spelling so each emitted
    // line is a single canonical edge / node declaration.
    const expanded = splitChainedMermaidEdges(cleaned);
    expanded.forEach((edge) => {
      if (edge) {
        normalized.push(edge);
      }
    });
  }
  return normalized.length >= 2 ? normalized.join("\n").trim() : String(diagram || "").trim();
};

const normalizeMermaidLabelText = (value, options = {}) => {
  const safeAscii = Boolean(options.safeAscii);
  let text = String(value || "");
  text = text.replace(/<br\s*\/?>/gi, " / ").replace(/&nbsp;/gi, " ");
  // Strip literal escape sequences (e.g. a backslash followed by n/t) and real
  // control whitespace that the model frequently injects inside node labels.
  // These break mermaid parsing when they appear within [...] / {...} / (...).
  text = text.replace(/\\[ntr]/g, " ").replace(/[\r\n\t]+/g, " ");
  text = text
    .replace(/[]/g, '"')
    .replace(/[]/g, "'")
    .replace(/[]/g, "-");
  // Inner structural delimiters are illegal inside an (even quoted) label and
  // routinely appear in generated labels such as "(///)(//)" or "[NielsenIQ/...]".
  // Neutralize them so the label renders as plain text.
  text = text
    .replace(/[\[\]{}]/g, " ")
    .replace(/[()]/g, " ")
    .replace(/\|/g, "/")
    .replace(/\\/g, "/");
  text = text.replace(/\s+/g, " ").trim();
  if (safeAscii) {
    text = text
      .replace(/\u2265/g, ">=")
      .replace(/\u2264/g, "<=")
      .replace(/\u03BC/g, "mu")
      .replace(/\u03C3/g, "sigma")
      .replace(/\u00B2/g, "^2")
      .replace(/[|]/g, " ")
      .replace(/[\[\]{}<>]/g, " ");
    if (typeof text.normalize === "function") {
      text = text.normalize("NFKD").replace(/[^\x00-\x7F]/g, "");
    }
    text = text.replace(/[^A-Za-z0-9\s.,;:!?\/()+\-=%]/g, " ");
    text = text.replace(/\s+/g, " ").trim();
  }
  return text.replace(/"/g, "'").replace(/`/g, "'");
};

const normalizeNodeShapeLabel = (rawLabel, options = {}) => {
  const label = String(rawLabel || "").trim();
  if (!label) {
    return "";
  }
  const open = label[0];
  const close = label[label.length - 1];
  const inner = label.length >= 2 ? label.slice(1, -1) : label;
  const normalizedInner = normalizeMermaidLabelText(inner, options);
  if (open === "{" && close === "}") {
    return `{"${normalizedInner}"}`;
  }
  if (open === "(" && close === ")") {
    return `("${normalizedInner}")`;
  }
  return `["${normalizedInner}"]`;
};

const quoteMermaidLabels = (diagram) => {
  const normalized = normalizeMermaidDiagram(diagram);
  if (!normalized) {
    return normalized;
  }
  let adjusted = normalized;
  adjusted = adjusted.replace(/\[([^\]\n]*)\]/g, (_m, label) => `["${normalizeMermaidLabelText(label)}"]`);
  adjusted = adjusted.replace(/\{([^}\n]*)\}/g, (_m, label) => `{"${normalizeMermaidLabelText(label)}"}`);
  adjusted = adjusted.replace(/\(([^)\n]*)\)/g, (_m, label) => `("${normalizeMermaidLabelText(label)}")`);
  return adjusted;
};

const buildCanonicalMermaidDiagram = (diagram, options = {}) => {
  const safeAscii = Boolean(options.safeAscii);
  const normalized = normalizeMermaidDiagram(diagram);
  if (!normalized) {
    return "";
  }
  const lines = normalized
    .split("\n")
    .map((line) => String(line || "").trim())
    .filter(Boolean);
  if (!lines.length) {
    return "";
  }
  const startMatch = lines[0].match(/^(?:flowchart|graph)\s+(TD|TB|BT|LR|RL)\b/i);
  const direction = startMatch ? startMatch[1].toUpperCase() : "TD";
  const nodeLabels = new Map();
  const edgeLines = [];
  const edgePattern = /^([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*(-->|-.->|==>|---|<-->)\s*(\|[^|]*\|)?\s*([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*$/;
  const nodePattern = /^([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})\s*$/;

  lines.slice(1).forEach((line) => {
    const edgeMatch = line.match(edgePattern);
    if (edgeMatch) {
      const [, src, srcLabel, op, edgeLabel, dst, dstLabel] = edgeMatch;
      if (srcLabel) {
        nodeLabels.set(src, normalizeNodeShapeLabel(srcLabel, { safeAscii }));
      }
      if (dstLabel) {
        nodeLabels.set(dst, normalizeNodeShapeLabel(dstLabel, { safeAscii }));
      }
      const edgeLabelText = edgeLabel
        ? normalizeMermaidLabelText(edgeLabel.slice(1, -1), { safeAscii })
        : "";
      const labelPart = edgeLabelText ? `|${edgeLabelText}| ` : "";
      edgeLines.push(`${src} ${op}${labelPart}${dst}`.trim());
      return;
    }
    const nodeMatch = line.match(nodePattern);
    if (nodeMatch) {
      const [, nodeId, nodeLabel] = nodeMatch;
      nodeLabels.set(nodeId, normalizeNodeShapeLabel(nodeLabel, { safeAscii }));
    }
  });

  if (!edgeLines.length) {
    return "";
  }
  const output = [`flowchart ${direction}`];
  nodeLabels.forEach((label, nodeId) => {
    output.push(`${nodeId}${label}`);
  });
  output.push(...edgeLines);
  return output.join("\n");
};

const buildUltraSafeMermaidDiagram = (diagram) =>
  buildCanonicalMermaidDiagram(diagram, { safeAscii: true });


const hasMeaningfulMermaidNodeLabels = (diagram) => {
  const source = String(diagram || "");
  if (!source) {
    return false;
  }
  const shapePattern = /(\[[^\]\n]*\]|\([^\)\n]*\)|\{[^}\n]*\})/g;
  let match;
  while ((match = shapePattern.exec(source)) !== null) {
    const raw = String(match[1] || "");
    const inner = raw.length >= 2 ? raw.slice(1, -1) : raw;
    const cleaned = normalizeMermaidLabelText(inner)
      .replace(/["'`]/g, "")
      .trim();
    if (/[A-Za-z0-9]/.test(cleaned)) {
      return true;
    }
  }
  return false;
};

const hasDescriptiveMermaidLabels = (diagram, minCount = 2) => {
  const source = String(diagram || "");
  if (!source) {
    return false;
  }
  const shapePattern = /(\[[^\]\n]*\]|\([^\)\n]*\)|\{[^}\n]*\})/g;
  let match;
  let count = 0;
  while ((match = shapePattern.exec(source)) !== null) {
    const raw = String(match[1] || "");
    const inner = raw.length >= 2 ? raw.slice(1, -1) : raw;
    const cleaned = normalizeMermaidLabelText(inner)
      .replace(/["'`]/g, "")
      .trim();
    const alnumOnly = cleaned.replace(/[^A-Za-z0-9]/g, "");
    const looksDescriptive = /[A-Za-z]/.test(cleaned) && (
      cleaned.split(/\s+/).length >= 2
      || alnumOnly.length >= 8
    );
    if (looksDescriptive) {
      count += 1;
      if (count >= minCount) {
        return true;
      }
    }
  }
  return false;
};

const hasGenericIdNodeLabels = (diagram) => {
  const source = String(diagram || "");
  if (!source) {
    return false;
  }
  const nodePattern = /([A-Za-z][A-Za-z0-9_]*)\s*(\[[^\]\n]*\]|\([^\)\n]*\)|\{[^}\n]*\})/g;
  let total = 0;
  let generic = 0;
  let match;
  while ((match = nodePattern.exec(source)) !== null) {
    const nodeId = String(match[1] || "").trim();
    const rawLabel = String(match[2] || "");
    const inner = rawLabel.length >= 2 ? rawLabel.slice(1, -1) : rawLabel;
    const cleaned = normalizeMermaidLabelText(inner)
      .replace(/["'`]/g, "")
      .trim();
    if (!cleaned) {
      continue;
    }
    total += 1;
    const compactLabel = cleaned.replace(/\s+/g, "");
    const isSameAsId = compactLabel.toLowerCase() === nodeId.toLowerCase();
    const isSingleLetter = /^[A-Za-z]$/.test(compactLabel);
    const isVeryShortToken = /^[A-Za-z0-9]{1,2}$/.test(compactLabel);
    if (isSameAsId || isSingleLetter || isVeryShortToken) {
      generic += 1;
    }
  }
  return total >= 2 && generic >= 2 && generic / total >= 0.5;
};

const isIdOnlyMermaidStructure = (diagram) => {
  const lines = String(diagram || "")
    .split("\n")
    .map((line) => String(line || "").trim())
    .filter(Boolean);
  if (lines.length < 2) {
    return false;
  }
  let hasEdge = false;
  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (/^(?:%%|subgraph\b|end\b|classDef\b|class\b|style\b|linkStyle\b|click\b)/i.test(line)) {
      return false;
    }
    if (/^[A-Za-z0-9_]+\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})\s*$/.test(line)) {
      return false;
    }
    if (/^[A-Za-z0-9_]+\s*(-->|-.->|==>|---|<-->)\s*(\|[^|]*\|\s*)?[A-Za-z0-9_]+\s*$/.test(line)) {
      hasEdge = true;
      continue;
    }
    return false;
  }
  return hasEdge;
};

const getMermaidGraphStats = (diagram) => {
  const lines = String(diagram || "")
    .split("\n")
    .map((line) => sanitizeMermaidLine(line))
    .filter(Boolean);
  const edgePattern = /^([A-Za-z0-9_]+)\s*(?:\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*(-->|-.->|==>|---|<-->)\s*(?:\|[^|]*\|\s*)?([A-Za-z0-9_]+)\s*(?:\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*$/;
  const nodePattern = /^([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})\s*$/;
  const nodes = new Set();
  const adjacency = new Map();
  let edgeCount = 0;
  for (let idx = 1; idx < lines.length; idx += 1) {
    const line = lines[idx];
    if (/^(?:%%|subgraph\b|end\b|classDef\b|class\b|style\b|linkStyle\b|click\b)/i.test(line)) {
      continue;
    }
    const edgeMatch = line.match(edgePattern);
    if (edgeMatch) {
      const src = edgeMatch[1];
      const dst = edgeMatch[3];
      nodes.add(src);
      nodes.add(dst);
      edgeCount += 1;
      if (!adjacency.has(src)) {
        adjacency.set(src, new Set());
      }
      if (!adjacency.has(dst)) {
        adjacency.set(dst, new Set());
      }
      adjacency.get(src).add(dst);
      adjacency.get(dst).add(src);
      continue;
    }
    const nodeMatch = line.match(nodePattern);
    if (nodeMatch) {
      const nodeId = nodeMatch[1];
      nodes.add(nodeId);
      if (!adjacency.has(nodeId)) {
        adjacency.set(nodeId, new Set());
      }
    }
  }
  let largestComponent = 0;
  const visited = new Set();
  nodes.forEach((startNode) => {
    if (visited.has(startNode)) {
      return;
    }
    const queue = [startNode];
    visited.add(startNode);
    let size = 0;
    while (queue.length) {
      const current = queue.shift();
      size += 1;
      const neighbors = adjacency.get(current) || new Set();
      neighbors.forEach((nextNode) => {
        if (!visited.has(nextNode)) {
          visited.add(nextNode);
          queue.push(nextNode);
        }
      });
    }
    largestComponent = Math.max(largestComponent, size);
  });
  const nodeCount = nodes.size;
  const connectivity = nodeCount > 0 ? largestComponent / nodeCount : 0;
  return { nodeCount, edgeCount, connectivity };
};

const isWellConnectedMermaidDiagram = (diagram) => {
  const stats = getMermaidGraphStats(diagram);
  if (stats.edgeCount < 2) {
    return false;
  }
  if (stats.nodeCount >= 4 && stats.connectivity < 0.65) {
    return false;
  }
  return true;
};

const getMermaidQualityScore = (diagram) => {
  const stats = getMermaidGraphStats(diagram);
  const descriptiveBoost = hasDescriptiveMermaidLabels(diagram) ? 35 : 0;
  const labelBoost = hasMeaningfulMermaidNodeLabels(diagram) ? 15 : 0;
  const edgeBoost = Math.min(25, stats.edgeCount * 2);
  const connectivityBoost = Math.round(stats.connectivity * 25);
  return descriptiveBoost + labelBoost + edgeBoost + connectivityBoost;
};

const buildMermaidCaptionFallback = (diagram) => {
  const lines = String(diagram || "")
    .split("\n")
    .map((line) => sanitizeMermaidLine(line))
    .filter(Boolean);
  if (lines.length < 2) {
    return "Workflow summarizing the key technical steps and decision logic.";
  }
  const nodeLabelMap = new Map();
  const indegree = new Map();
  const outdegree = new Map();
  const edgePattern = /^([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*(-->|-.->|==>|---|<-->)\s*(?:\|[^|]*\|\s*)?([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})?\s*$/;
  const nodePattern = /^([A-Za-z0-9_]+)\s*(\[[^\]]*\]|\([^\)]*\)|\{[^}]*\})\s*$/;
  const toLabel = (nodeId, shape) => {
    if (!shape) {
      return nodeId;
    }
    const inner = shape.length >= 2 ? shape.slice(1, -1) : shape;
    return normalizeMermaidLabelText(inner).replace(/["'`]/g, "").trim() || nodeId;
  };
  for (let idx = 1; idx < lines.length; idx += 1) {
    const line = lines[idx];
    const edgeMatch = line.match(edgePattern);
    if (edgeMatch) {
      const src = edgeMatch[1];
      const srcShape = edgeMatch[2];
      const dst = edgeMatch[4];
      const dstShape = edgeMatch[5];
      nodeLabelMap.set(src, toLabel(src, srcShape));
      nodeLabelMap.set(dst, toLabel(dst, dstShape));
      outdegree.set(src, (outdegree.get(src) || 0) + 1);
      indegree.set(dst, (indegree.get(dst) || 0) + 1);
      indegree.set(src, indegree.get(src) || 0);
      outdegree.set(dst, outdegree.get(dst) || 0);
      continue;
    }
    const nodeMatch = line.match(nodePattern);
    if (nodeMatch) {
      const nodeId = nodeMatch[1];
      nodeLabelMap.set(nodeId, toLabel(nodeId, nodeMatch[2]));
      indegree.set(nodeId, indegree.get(nodeId) || 0);
      outdegree.set(nodeId, outdegree.get(nodeId) || 0);
    }
  }
  const nodes = Array.from(nodeLabelMap.keys());
  const starts = nodes.filter((id) => (indegree.get(id) || 0) === 0);
  const ends = nodes.filter((id) => (outdegree.get(id) || 0) === 0);
  const startLabel = starts.length ? nodeLabelMap.get(starts[0]) : "";
  const endLabel = ends.length ? nodeLabelMap.get(ends[0]) : "";
  const hasDecision = lines.some((line) => /\{[^}]+\}/.test(line));
  const hasLoop = lines.some((line) => {
    const m = line.match(edgePattern);
    return m && m[1] && m[4] && m[1] === m[4];
  });
  if (startLabel && endLabel) {
    if (hasDecision || hasLoop) {
      return `Workflow from "${startLabel}" to "${endLabel}" with branching checks and iterative refinement.`;
    }
    return `Workflow from "${startLabel}" to "${endLabel}" summarizing the key execution path.`;
  }
  if (hasDecision || hasLoop) {
    return "Workflow showing branching decisions, feedback loops, and core implementation stages.";
  }
  return "Workflow summarizing the key technical steps and dependencies in this response.";
};

const isMermaidErrorSvg = (svgMarkup) => {
  const text = String(svgMarkup || "");
  if (!text) {
    return true;
  }
  return /syntax\s+error\s+in\s+text/i.test(text) || /mermaid\s+version\s*\d/i.test(text);
};

const isMermaidErrorText = (text) => {
  const value = String(text || "");
  if (!value) {
    return false;
  }
  return /syntax\s+error\s+in\s+text/i.test(value) || /mermaid\s+version\s*\d/i.test(value);
};

const removeMermaidErrorOverlays = (rootNode) => {
  if (typeof document === "undefined") {
    return;
  }
  const root = rootNode || document;
  const candidates = new Set();
  const collect = (selector, scope) => {
    try {
      Array.from(scope.querySelectorAll(selector)).forEach((node) => candidates.add(node));
    } catch {
      // no-op
    }
  };
  collect(".mermaid-error, [class*='mermaid-error'], [id*='mermaid-error']", root);
  collect(".mermaid-placeholder", root);
  collect(".error-text, .messageText", root);
  if (document.body) {
    collect(".mermaid-error, [class*='mermaid-error'], [id*='mermaid-error']", document.body);
    Array.from(document.body.children || []).forEach((node) => candidates.add(node));
  }
  candidates.forEach((node) => {
    if (!(node instanceof Element)) {
      return;
    }
    const text = (node.textContent || "").trim();
    if (!isMermaidErrorText(text)) {
      return;
    }
    const className = String(node.className || "").toLowerCase();
    const id = String(node.id || "").toLowerCase();
    const looksMermaidRelated =
      className.includes("mermaid")
      || className.includes("error")
      || id.includes("mermaid")
      || node.closest(".mermaid-placeholder")
      || node.querySelector("svg");
    if (!looksMermaidRelated) {
      return;
    }
    if (node.parentNode) {
      node.parentNode.removeChild(node);
      return;
    }
    node.textContent = "";
    node.setAttribute("aria-hidden", "true");
    node.setAttribute("hidden", "hidden");
    node.style.display = "none";
  });
};

const parseMarkdownTableRow = (line) =>
  line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());

const isLikelyMarkdownTableLine = (line) => {
  const trimmed = (line || "").trim();
  if (!trimmed || trimmed.startsWith("```")) {
    return false;
  }
  if (trimmed.startsWith("|")) {
    return true;
  }
  if (!trimmed.includes("|")) {
    return false;
  }
  const cells = trimmed.split("|").map((cell) => cell.trim()).filter(Boolean);
  return cells.length >= 2;
};

const isMarkdownTableSeparator = (line) => {
  const cells = parseMarkdownTableRow(line);
  return (
    cells.length > 0
    && cells.every((cell) => /^:?-{3,}:?$/.test(cell.replace(/\s+/g, "")))
  );
};

const renderMarkdownTableHtml = (lines, labelMap, citationMap) => {
  const normalized = lines.map((line) => line.trim()).filter(Boolean);
  if (normalized.length < 2 || !isMarkdownTableSeparator(normalized[1])) {
    return normalized
      .map((line) => `<p>${renderInlineMathHtml(line, labelMap, citationMap)}</p>`)
      .join("");
  }
  const headerCells = parseMarkdownTableRow(normalized[0]);
  const bodyRows = normalized.slice(2).map(parseMarkdownTableRow);
  const headerHtml = headerCells
    .map((cell) => `<th>${renderInlineMathHtml(cell, labelMap, citationMap)}</th>`)
    .join("");
  const bodyHtml = bodyRows
    .map((row) => {
      const padded = [...row];
      while (padded.length < headerCells.length) {
        padded.push("");
      }
      return `<tr>${padded
        .slice(0, headerCells.length)
        .map((cell) => `<td>${renderInlineMathHtml(cell, labelMap, citationMap)}</td>`)
        .join("")}</tr>`;
    })
    .join("");
  return `<div class="rich-table-wrap"><table class="rich-table"><thead><tr>${headerHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`;
};

const renderMermaidHtml = (diagram, caption, figureNumber, showFigureNumber = false) => {
  const titlePrefix = showFigureNumber ? `<strong>Figure ${figureNumber}.</strong> ` : "";
  const captionTextRaw = String(caption || "").trim();
  const cleanedCaption = captionTextRaw.replace(/^(?:caption|figure)\s*:\s*/i, "").trim();
  const resolvedCaption = cleanedCaption || buildMermaidCaptionFallback(diagram);
  const safeCaption = escapeHtml(resolvedCaption);
  return `<div class="mermaid-figure"><div class="mermaid-placeholder">${escapeHtml(
    diagram
  )}</div><div class="mermaid-caption">${titlePrefix}${safeCaption}</div></div>`;
};

const normalizeCodeLanguageClass = (language) =>
  (language || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");

const renderCodeBlockHtml = (lines, language = "") => {
  const code = Array.isArray(lines) ? lines.join("\n") : String(lines || "");
  const languageText = (language || "").trim();
  const languageLabel = languageText || "code";
  const languageClass = normalizeCodeLanguageClass(languageText);
  return `<div class="code-block"><div class="code-block-header"><span class="code-block-language">${escapeHtml(
    languageLabel
  )}</span><button type="button" class="code-copy-button" aria-label="Copy code">Copy</button></div><pre><code class="code-block-content${
    languageClass ? ` language-${languageClass}` : ""
  }">${escapeHtml(code)}</code></pre></div>`;
};

const copyTextToClipboard = async (text) => {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  if (typeof document === "undefined") {
    throw new Error("Clipboard API unavailable");
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "readonly");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  textarea.style.pointerEvents = "none";
  document.body.appendChild(textarea);
  textarea.select();
  const copied = document.execCommand("copy");
  document.body.removeChild(textarea);
  if (!copied) {
    throw new Error("Unable to copy text");
  }
};


const renderReportHtml = (reportText, headings, citationMap) => {
  let headingIndex = 0;
  let html = "";
  let listOpen = false;
  const segments = splitBlockMathSegments(reportText || "");
  const labelMap = collectEquationLabels(segments);
  let equationNumber = 0;
  let figureNumber = 0;
  let algorithmOpen = false;
  let algorithmLines = [];
  let codeOpen = false;
  let codeLanguage = "";
  let codeLines = [];
  let tableLines = [];

  const extractAlgorithmTitle = (lines) => {
    const firstIndex = lines.findIndex((line) => line.trim());
    if (firstIndex === -1) {
      return { title: "Algorithm", bodyLines: [] };
    }
    const firstLine = lines[firstIndex].trim();
    if (/^algorithm\b/i.test(firstLine)) {
      return { title: firstLine, bodyLines: lines.slice(firstIndex + 1) };
    }
    return { title: "Algorithm", bodyLines: lines.slice(firstIndex) };
  };

  const formatAlgorithmLine = (line) => {
    const trimmed = line.trim();
    if (!trimmed) {
      return '<div class="algorithm-line spacer"></div>';
    }
    const ioMatch = trimmed.match(/^(Inputs?|Outputs?)\s*:\s*(.*)$/i);
    if (ioMatch) {
      const label = ioMatch[1];
      const rest = ioMatch[2] || "";
      const restHtml = renderInlineMathHtml(rest, labelMap, citationMap);
      return `<div class="algorithm-line"><span class="algorithm-label">${escapeHtml(
        label
      )}:</span><span class="algorithm-text">${restHtml}</span></div>`;
    }
    const stepMatch = trimmed.match(/^(\d+)([).:])\s+(.*)$/);
    if (stepMatch) {
      const prefix = `${stepMatch[1]}${stepMatch[2]}`;
      const rest = stepMatch[3] || "";
      const restHtml = renderInlineMathHtml(rest, labelMap, citationMap);
      return `<div class="algorithm-line"><span class="algorithm-step">${escapeHtml(
        prefix
      )}</span><span class="algorithm-text">${restHtml}</span></div>`;
    }
    const lineHtml = renderInlineMathHtml(line, labelMap, citationMap);
    return `<div class="algorithm-line"><span class="algorithm-text">${lineHtml}</span></div>`;
  };

  const closeList = () => {
    if (listOpen) {
      html += "</ul>";
      listOpen = false;
    }
  };
  const closeTable = () => {
    if (tableLines.length) {
      html += renderMarkdownTableHtml(tableLines, labelMap, citationMap);
      tableLines = [];
    }
  };
  const closeAlgorithm = () => {
    if (!algorithmOpen) {
      return;
    }
    const { title, bodyLines } = extractAlgorithmTitle(algorithmLines);
    const titleHtml = renderInlineMathHtml(title, labelMap, citationMap);
    const bodyHtml = bodyLines.map(formatAlgorithmLine).join("");
    html += `<div class="algorithm-block"><div class="algorithm-title">${titleHtml}</div><div class="algorithm-body">${bodyHtml}</div></div>`;
    algorithmOpen = false;
    algorithmLines = [];
  };
  const closeCode = () => {
    if (!codeOpen) {
      return;
    }
    closeList();
    closeTable();
    html += renderCodeBlockHtml(codeLines, codeLanguage);
    codeOpen = false;
    codeLanguage = "";
    codeLines = [];
  };

  const appendLine = (line) => {
    const fenceMatch = line.trim().match(/^```([^`\s]+)?\s*$/);
    if (fenceMatch) {
      closeTable();
      const lang = (fenceMatch[1] || "").toLowerCase();
      if (algorithmOpen) {
        closeAlgorithm();
        return;
      }
      if (codeOpen) {
        closeCode();
        return;
      }
      if (lang === "algorithm") {
        closeList();
        algorithmOpen = true;
        algorithmLines = [];
        return;
      }
      closeList();
      codeOpen = true;
      codeLanguage = lang;
      codeLines = [];
      return;
    }
    if (algorithmOpen) {
      algorithmLines.push(line);
      return;
    }
    if (codeOpen) {
      codeLines.push(line);
      return;
    }
    if (isLikelyMarkdownTableLine(line)) {
      tableLines.push(line);
      return;
    }
    closeTable();
    const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);
    if (headingMatch) {
      closeList();
      closeAlgorithm();
      const level = headingMatch[1].length;
      const title = headingMatch[2].trim();
      const headingId =
        headings[headingIndex] && headings[headingIndex].id
          ? headings[headingIndex].id
          : slugifyHeading(title);
      headingIndex += 1;
      const headingHtml = renderInlineMathHtml(title, labelMap, citationMap);
      html += `<h${level} id=\"${headingId}\">${headingHtml}</h${level}>`;
      return;
    }

  const bulletMatch = line.match(/^\s*[-*]\s+(.+)$/);
  if (bulletMatch) {
    closeTable();
    if (!listOpen) {
      html += "<ul>";
      listOpen = true;
    }
    const bulletHtml = renderInlineMathHtml(bulletMatch[1], labelMap, citationMap);
    html += `<li>${bulletHtml}</li>`;
    return;
  }

  closeList();
  closeAlgorithm();
  closeTable();
  if (!line.trim()) {
    html += "<div class=\"report-spacer\"></div>";
    return;
  }
    const paragraphHtml = renderInlineMathHtml(line, labelMap, citationMap);
    html += `<p>${paragraphHtml}</p>`;
  };

  segments.forEach((segment) => {
    if (segment.type == "blockMath") {
      closeCode();
      closeList();
      closeAlgorithm();
      closeTable();
      equationNumber += 1;
      html += renderBlockEquationHtml(segment.value, equationNumber, true);
      return;
    }
    const mermaidSegments = splitMermaidSegments(segment.value);
    mermaidSegments.forEach((part) => {
      if (part.type === "mermaid") {
        closeCode();
        closeList();
        closeAlgorithm();
        closeTable();
        figureNumber += 1;
        html += renderMermaidHtml(part.diagram, part.caption, figureNumber, true);
        return;
      }
      part.value.split("\n").forEach(appendLine);
    });
  });

  closeList();
  closeAlgorithm();
  closeCode();
  closeTable();
  return html;
};

const renderConversationHtml = (text, citationMap) => {
  const segments = splitBlockMathSegments(dedupeAdjacentCitations(text || ""));
  const labelMap = collectEquationLabels(segments);
  let equationNumber = 0;
  let figureNumber = 0;
  let html = "";
  let codeOpen = false;
  let codeLanguage = "";
  let codeLines = [];
  let tableLines = [];
  const closeTable = () => {
    if (tableLines.length) {
      html += renderMarkdownTableHtml(tableLines, labelMap, citationMap);
      tableLines = [];
    }
  };
  const closeCode = () => {
    if (!codeOpen) {
      return;
    }
    closeTable();
    html += renderCodeBlockHtml(codeLines, codeLanguage);
    codeOpen = false;
    codeLanguage = "";
    codeLines = [];
  };
  const appendLine = (line) => {
    const fenceMatch = line.trim().match(/^```([^`\s]+)?\s*$/);
    if (fenceMatch) {
      if (codeOpen) {
        closeCode();
      } else {
        closeTable();
        codeOpen = true;
        codeLanguage = (fenceMatch[1] || "").toLowerCase();
        codeLines = [];
      }
      return;
    }
    if (codeOpen) {
      codeLines.push(line);
      return;
    }
    if (isLikelyMarkdownTableLine(line)) {
      tableLines.push(line);
      return;
    }
    closeTable();
    if (/^\s*(?:\*|_)?\s*(?:caption|figure)\s*:/i.test(line.trim())) {
      // Skip orphan caption lines in persona responses when no Mermaid block is present.
      return;
    }
    if (!line.trim()) {
      html += "<div class=\"report-spacer\"></div>";
      return;
    }
    const lineHtml = renderInlineMathHtml(line, labelMap, citationMap);
    html += `<p>${lineHtml}</p>`;
  };
  segments.forEach((segment) => {
    if (segment.type == "blockMath") {
      closeCode();
      closeTable();
      equationNumber += 1;
      html += renderBlockEquationHtml(segment.value, equationNumber, false);
      return;
    }
    const mermaidSegments = splitMermaidSegments(segment.value);
    mermaidSegments.forEach((part) => {
      if (part.type === "mermaid") {
        closeCode();
        closeTable();
        figureNumber += 1;
        html += renderMermaidHtml(part.diagram, part.caption, figureNumber, false);
        return;
      }
      part.value.split("\n").forEach(appendLine);
    });
  });
  closeCode();
  closeTable();
  return html;
};

const ensureMermaidLoaded = async () => {
  if (typeof window === "undefined") {
    return null;
  }
  if (window.mermaid) {
    return window.mermaid;
  }
  if (!window.__stormMermaidLoaderPromise) {
    window.__stormMermaidLoaderPromise = (async () => {
      const urls = [
        "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js",
        "https://unpkg.com/mermaid@10/dist/mermaid.min.js",
      ];
      for (let idx = 0; idx < urls.length; idx += 1) {
        const src = urls[idx];
        try {
          await new Promise((resolve, reject) => {
            const existing = document.querySelector(`script[data-storm-mermaid-src="${src}"]`);
            if (existing) {
              if (window.mermaid) {
                resolve(window.mermaid);
                return;
              }
              existing.addEventListener("load", () => resolve(window.mermaid));
              existing.addEventListener("error", reject);
              return;
            }
            const script = document.createElement("script");
            script.src = src;
            script.async = true;
            script.dataset.stormMermaid = "1";
            script.dataset.stormMermaidSrc = src;
            script.onload = () => resolve(window.mermaid);
            script.onerror = reject;
            document.body.appendChild(script);
          });
          if (window.mermaid) {
            return window.mermaid;
          }
        } catch (error) {
          // Try the next CDN.
        }
      }
      return null;
    })();
  }
  return window.__stormMermaidLoaderPromise;
};

const renderMermaidPlaceholders = async (rootNode, options = {}) => {
  if (typeof document === "undefined") {
    return;
  }
  const compact = Boolean(options.compact);
  const scale = Number.isFinite(options.scale) ? Math.max(0.25, Math.min(1, options.scale)) : 1;
  const preserveTextSize = Boolean(options.preserveTextSize);
  const htmlLabels = options.htmlLabels !== undefined ? Boolean(options.htmlLabels) : true;
  const fixedWidthPx = Number.isFinite(options.fixedWidthPx)
    ? Math.max(120, Math.round(options.fixedWidthPx))
    : null;
  const baseTextScale = compact ? 0.7 : 1;
  const textScale = preserveTextSize
    ? 1
    : Math.max(1.08, Math.min(2.2, (baseTextScale / Math.max(scale, 0.25))));
  const normalizeSvgSize = (svgNode) => {
    if (!svgNode) {
      return;
    }
    const rawWidth = Number.parseFloat(svgNode.getAttribute("width") || "");
    const rawHeight = Number.parseFloat(svgNode.getAttribute("height") || "");
    let hasViewBox = Boolean(svgNode.getAttribute("viewBox"));
    if (!hasViewBox
      && Number.isFinite(rawWidth)
      && Number.isFinite(rawHeight)
      && rawWidth > 0
      && rawHeight > 0) {
      svgNode.setAttribute("viewBox", `0 0 ${rawWidth} ${rawHeight}`);
      hasViewBox = true;
    }
    if (hasViewBox) {
      svgNode.removeAttribute("width");
      svgNode.removeAttribute("height");
    }
    if (fixedWidthPx) {
      svgNode.style.width = `${fixedWidthPx}px`;
      svgNode.style.maxWidth = `${fixedWidthPx}px`;
    } else {
      const scaledWidthPct = Math.round(scale * 100);
      svgNode.style.width = `${scaledWidthPct}%`;
      svgNode.style.maxWidth = `${scaledWidthPct}%`;
    }
    svgNode.style.height = "auto";
    svgNode.style.margin = "0 auto";
    svgNode.style.display = "block";
    if (!preserveTextSize && textScale > 1.01) {
      const textNodes = svgNode.querySelectorAll("text");
      textNodes.forEach((textNode) => {
        const current = Number.parseFloat(textNode.getAttribute("font-size") || "");
        if (Number.isFinite(current) && current > 0) {
          textNode.setAttribute("font-size", String(current * textScale));
        }
      });
    }
  };
  const root = rootNode || document;
  removeMermaidErrorOverlays(root);
  const placeholders = Array.from(root.querySelectorAll(".mermaid-placeholder"));
  if (!placeholders.length) {
    return;
  }
  const mermaid = await ensureMermaidLoaded();
  if (!mermaid) {
    return;
  }
  mermaid.initialize({
    startOnLoad: false,
    theme: "default",
    securityLevel: "loose",
    suppressErrorRendering: true,
    flowchart: {
      htmlLabels,
      curve: "basis",
      nodeSpacing: compact ? 28 : 60,
      rankSpacing: compact ? 40 : 80,
      padding: compact ? 8 : 20,
      useMaxWidth: true,
    },
    themeVariables: {
      fontSize: compact ? "10px" : "16px",
      fontFamily: "Arial, sans-serif",
    },
  });
  if (typeof mermaid.setParseErrorHandler === "function") {
    mermaid.setParseErrorHandler(() => {});
  }
  if (mermaid.mermaidAPI && typeof mermaid.mermaidAPI.setParseErrorHandler === "function") {
    mermaid.mermaidAPI.setParseErrorHandler(() => {});
  }
  if (typeof mermaid.parseError === "function") {
    mermaid.parseError = () => {};
  }
  if (mermaid.mermaidAPI && typeof mermaid.mermaidAPI.parseError === "function") {
    mermaid.mermaidAPI.parseError = () => {};
  }
  for (let index = 0; index < placeholders.length; index += 1) {
    const node = placeholders[index];
    if (!node) {
      continue;
    }
    if (compact) {
      normalizeSvgSize(node.querySelector("svg"));
    }
    if (node.getAttribute("data-rendered") === "1") {
      continue;
    }
    const diagram = (node.textContent || "").trim();
    if (!diagram) {
      continue;
    }
    const isConversationMermaid = Boolean(node.closest(".conversation-card"));
    if (isConversationMermaid) {
      const hasUsableLabels = hasMeaningfulMermaidNodeLabels(diagram);
      const hasGenericLabels = hasGenericIdNodeLabels(diagram);
      if (!hasUsableLabels || hasGenericLabels) {
        const figureNode = node.closest(".mermaid-figure");
        if (figureNode && figureNode.parentNode) {
          figureNode.parentNode.removeChild(figureNode);
        } else {
          node.innerHTML = "";
          node.style.display = "none";
          node.setAttribute("data-rendered", "error");
        }
        continue;
      }
    }
    node.dataset.diagramSource = diagram;
    const normalizedDiagram = normalizeMermaidDiagram(diagram);
    const quotedDiagram = quoteMermaidLabels(diagram);
    const candidates = [];
    const originalHasMeaningfulLabels = hasMeaningfulMermaidNodeLabels(diagram);
    const originalHasDescriptiveLabels = hasDescriptiveMermaidLabels(diagram);
    const canonicalDiagram = buildCanonicalMermaidDiagram(diagram);
    const ultraSafeDiagram = isConversationMermaid ? "" : buildUltraSafeMermaidDiagram(diagram);
    [diagram, normalizedDiagram, quotedDiagram, canonicalDiagram, ultraSafeDiagram].forEach((item) => {
      const candidate = String(item || "").trim();
      if (candidate && !candidates.includes(candidate)) {
        candidates.push(candidate);
      }
    });
    let rendered = false;
    let bestPersonaResult = null;
    for (let attempt = 0; attempt < candidates.length; attempt += 1) {
      const candidate = candidates[attempt];
      if (originalHasMeaningfulLabels) {
        const candidateHasLabels = hasMeaningfulMermaidNodeLabels(candidate);
        if (!candidateHasLabels || isIdOnlyMermaidStructure(candidate)) {
          continue;
        }
      }
      if (isConversationMermaid && originalHasDescriptiveLabels) {
        if (!hasDescriptiveMermaidLabels(candidate) || isIdOnlyMermaidStructure(candidate)) {
          continue;
        }
      }
      if (isConversationMermaid && (isIdOnlyMermaidStructure(candidate) || hasGenericIdNodeLabels(candidate))) {
        continue;
      }
      if (isConversationMermaid && !isWellConnectedMermaidDiagram(candidate)) {
        continue;
      }
      try {
        const id = `mermaid-${Date.now()}-${index}-${attempt}`;
        const { svg } = await mermaid.render(id, candidate);
        if (isMermaidErrorSvg(svg)) {
          throw new Error("Mermaid returned syntax-error SVG");
        }
        if (isConversationMermaid) {
          const score = getMermaidQualityScore(candidate);
          if (!bestPersonaResult || score > bestPersonaResult.score) {
            bestPersonaResult = { svg, score };
          }
        } else {
          node.innerHTML = svg;
          if (compact) {
            normalizeSvgSize(node.querySelector("svg"));
          }
          node.setAttribute("data-rendered", "1");
          rendered = true;
          removeMermaidErrorOverlays(root);
          break;
        }
      } catch (error) {
        // Try normalized candidate before falling back to raw source text.
        removeMermaidErrorOverlays(root);
      }
    }
    if (!rendered && isConversationMermaid && bestPersonaResult && bestPersonaResult.svg) {
      node.innerHTML = bestPersonaResult.svg;
      if (compact) {
        normalizeSvgSize(node.querySelector("svg"));
      }
      node.setAttribute("data-rendered", "1");
      rendered = true;
      removeMermaidErrorOverlays(root);
    }
    if (!rendered) {
      const figureNode = node.closest(".mermaid-figure");
      if (figureNode && figureNode.parentNode) {
        figureNode.parentNode.removeChild(figureNode);
      } else {
        node.innerHTML = "";
        node.style.display = "none";
        node.setAttribute("data-rendered", "error");
      }
    }
  }
  removeMermaidErrorOverlays(root);
};

const ensureHtml2PdfLoaded = async () => {
  if (typeof window === "undefined") {
    return null;
  }
  if (window.html2pdf) {
    return window.html2pdf;
  }
  if (!window.__stormHtml2PdfLoaderPromise) {
    window.__stormHtml2PdfLoaderPromise = new Promise((resolve, reject) => {
      const existingScript = document.querySelector("script[data-storm-html2pdf='1']");
      if (existingScript) {
        existingScript.addEventListener("load", () => resolve(window.html2pdf));
        existingScript.addEventListener("error", reject);
        return;
      }
      const script = document.createElement("script");
      script.src = "https://cdnjs.cloudflare.com/ajax/libs/html2pdf.js/0.10.1/html2pdf.bundle.min.js";
      script.async = true;
      script.dataset.stormHtml2pdf = "1";
      script.onload = () => resolve(window.html2pdf);
      script.onerror = reject;
      document.body.appendChild(script);
    });
  }
  return window.__stormHtml2PdfLoaderPromise;
};

const convertExportMermaidSvgsToImages = async (rootNode, options = {}) => {
  if (typeof document === "undefined") {
    return;
  }
  const scale = Number.isFinite(options.scale) ? Math.max(0.25, Math.min(1, options.scale)) : 1;
  const scaledWidthPct = Math.round(scale * 100);
  const fixedWidthPx = Number.isFinite(options.fixedWidthPx)
    ? Math.max(120, Math.round(options.fixedWidthPx))
    : null;
  const fixedHeightPx = Number.isFinite(options.fixedHeightPx)
    ? Math.max(80, Math.round(options.fixedHeightPx))
    : null;
  const root = rootNode || document;
  const svgNodes = Array.from(root.querySelectorAll(".mermaid-placeholder svg"));
  if (!svgNodes.length) {
    return;
  }
  for (const svgNode of svgNodes) {
    const placeholderNode = svgNode.closest(".mermaid-placeholder");
    const sourceText = (placeholderNode?.dataset?.diagramSource || "").trim();
    const serializer = new XMLSerializer();
    let svgMarkup = serializer.serializeToString(svgNode);
    if (!svgMarkup) {
      continue;
    }
    if (!svgMarkup.includes('xmlns="http://www.w3.org/2000/svg"')) {
      svgMarkup = svgMarkup.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"');
    }
    if (!svgMarkup.includes("xmlns:xlink")) {
      svgMarkup = svgMarkup.replace(
        "<svg",
        '<svg xmlns:xlink="http://www.w3.org/1999/xlink"'
      );
    }

    const rect = svgNode.getBoundingClientRect();
    const viewBox = (svgNode.getAttribute("viewBox") || "").split(/\s+/).map(Number);
    const viewWidth = Number.isFinite(viewBox[2]) && viewBox[2] > 0 ? viewBox[2] : 0;
    const viewHeight = Number.isFinite(viewBox[3]) && viewBox[3] > 0 ? viewBox[3] : 0;
    const width = Math.max(1, Math.round(rect.width || viewWidth || 640));
    const height = Math.max(1, Math.round(rect.height || viewHeight || (width * 0.6)));

    const blob = new Blob([svgMarkup], { type: "image/svg+xml;charset=utf-8" });
    const blobUrl = URL.createObjectURL(blob);
    try {
      const loadedImg = await new Promise((resolve, reject) => {
        const img = new Image();
        img.decoding = "async";
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("svg-image-load-failed"));
        img.src = blobUrl;
      });
      let outputSrc = "";
      try {
        const canvas = document.createElement("canvas");
        const ratio = 2;
        canvas.width = Math.max(2, Math.round(width * ratio));
        canvas.height = Math.max(2, Math.round(height * ratio));
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          throw new Error("canvas-context-missing");
        }
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);
        outputSrc = canvas.toDataURL("image/png");
      } catch (canvasError) {
        outputSrc = blobUrl;
      }
      const imgNode = document.createElement("img");
      imgNode.src = outputSrc;
      imgNode.alt = "Flowchart";
      if (fixedWidthPx) {
        imgNode.style.width = `${fixedWidthPx}px`;
        imgNode.style.maxWidth = `${fixedWidthPx}px`;
      } else {
        imgNode.style.width = `${scaledWidthPct}%`;
        imgNode.style.maxWidth = `${scaledWidthPct}%`;
      }
      imgNode.style.height = fixedHeightPx ? `${fixedHeightPx}px` : "auto";
      imgNode.style.display = "block";
      imgNode.style.margin = svgNode.style.margin || "0 auto";
      imgNode.style.objectFit = "contain";
      if (placeholderNode) {
        if (fixedWidthPx) {
          placeholderNode.style.width = `${fixedWidthPx}px`;
          placeholderNode.style.maxWidth = `${fixedWidthPx}px`;
        }
        if (fixedHeightPx) {
          placeholderNode.style.height = `${fixedHeightPx}px`;
          placeholderNode.style.minHeight = `${fixedHeightPx}px`;
          placeholderNode.style.alignItems = "center";
          placeholderNode.style.justifyContent = "center";
        }
      }
      svgNode.replaceWith(imgNode);
    } catch (loadError) {
      if (placeholderNode) {
        if (sourceText) {
          placeholderNode.innerHTML = `<pre>${escapeHtml(sourceText)}</pre>`;
        } else {
          placeholderNode.innerHTML = "<pre>Flowchart preview unavailable in PDF export.</pre>";
        }
      }
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
  }
};

// Localized "References" headings used by the backend report builder. The
// References section lists source titles verbatim, and some publisher titles
// contain bracketed year tokens (e.g. "...成长报告[2032]"). Those must NOT be
// parsed as citation indices, so we strip everything from the References
// heading onward before extracting [n] markers from the body.
const REFERENCES_HEADINGS = [
  "References",
  "参考文献",
  "참고문헌",
  "Список литературы",
  "Referencias",
  "Références",
  "Literatur",
  "المراجع",
  "เอกสารอ้างอิง",
  "Referências",
  "Riferimenti",
  "संदर्भ",
];

// Return the report body with the trailing References/参考文献 section removed.
// Matches a Markdown heading line (#, ##, ...) whose text is one of the known
// localized References headings. Only the body is used for citation extraction.
const stripReferencesSection = (reportText) => {
  const text = String(reportText || "");
  if (!text) {
    return text;
  }
  const headingAlternation = REFERENCES_HEADINGS
    .map((h) => h.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  const pattern = new RegExp(
    `^[ \\t]*#{1,6}[ \\t]+(?:${headingAlternation})[ \\t]*$`,
    "im"
  );
  const match = pattern.exec(text);
  if (match && typeof match.index === "number") {
    return text.slice(0, match.index);
  }
  return text;
};

const extractCitations = (reportText) => {
  // Extract only from the report body; the References section can contain
  // bracketed numbers inside source titles that are not real citations.
  const body = stripReferencesSection(reportText);
  const matches = body.match(/\[(\d+)\]/g) || [];
  const citations = new Set();
  matches.forEach((item) => {
    const num = Number.parseInt(item.replace(/\[|\]/g, ""), 10);
    if (!Number.isNaN(num)) {
      citations.add(num);
    }
  });
  return citations;
};

const extractPatentCodeFromUrl = (url) => {
  if (!url) {
    return "";
  }
  const match = String(url).match(/\/patent\/([^/?#]+)/i);
  return match ? String(match[1] || "").trim() : "";
};

// Fix 3: neutralize bracketed numeric tokens inside reference TITLES (e.g. a
// publisher title like "...成长报告[2032]") so no downstream consumer can
// mis-parse them as citation markers. Square brackets around a number are
// converted to parentheses; the year text itself is preserved.
const neutralizeBracketedNumbersInTitle = (value) =>
  String(value || "").replace(/\[(\d+)\]/g, "($1)");

const normalizeReferenceTitle = (title, url, cite) => {
  const value = neutralizeBracketedNumbersInTitle(String(title || "").trim());
  if (value && !CJK_REF_PATTERN.test(value)) {
    return value;
  }
  const patentCode = extractPatentCodeFromUrl(url);
  if (patentCode) {
    return `Patent ${patentCode}`;
  }
  if (value) {
    return value.replace(CJK_REF_PATTERN, "").trim() || `Reference ${cite}`;
  }
  return `Reference ${cite}`;
};

const normalizeReferenceSource = (meta, url) => {
  const source = String((meta && meta.source) || "").trim().toLowerCase();
  if (source === "db" || source === "web_fallback" || source === "log") {
    return source;
  }
  const normalizedUrl = String(url || "").trim().toLowerCase();
  if (normalizedUrl.startsWith("weaviate://")) {
    return "db";
  }
  return source || "";
};

const getReferenceSourceLabel = (source) => {
  const normalized = String(source || "").trim().toLowerCase();
  if (!normalized) {
    return "";
  }
  if (normalized === "db") {
    return "DB";
  }
  if (normalized === "web_fallback") {
    return "Web fallback";
  }
  if (normalized === "log") {
    return "";
  }
  return normalized.replace(/_/g, " ");
};

const collectReferences = (instanceDump, reportText, retrieverMode = "websearch", startupLogs = []) => {
  const knowledgeBase = instanceDump?.knowledge_base || {};
  const infoDict = knowledgeBase.info_uuid_to_info_dict || {};
  const citations = extractCitations(reportText);
  const citedNumbers = Array.from(citations).sort((a, b) => a - b);
  const includeAllForPatent = String(retrieverMode || "").toLowerCase() === "patent";
  // Include EVERY source registered in the knowledge base (report + conversation
  // citations both live in info_uuid_to_info_dict), not just indices that appear
  // in the report body. This keeps the left-panel reference list complete,
  // sequential, and consistent with the report's bottom References section so
  // conversation-only citations (e.g. [3], [8]) are never dropped.
  const refsByCite = new Map();
  if (infoDict && typeof infoDict === "object") {
    Object.entries(infoDict).forEach(([key, info]) => {
      const citeValue = info.citation_uuid || key;
      const parsedCite = Number.parseInt(citeValue, 10);
      const cite = Number.isNaN(parsedCite) ? key : parsedCite;
      if (refsByCite.has(cite)) {
        return;
      }
      const url = String(info.url || "").trim();
      const title = normalizeReferenceTitle(info.title || "", url, cite);
      const source = normalizeReferenceSource(info.meta || {}, url);
      refsByCite.set(cite, {
        cite,
        title,
        url,
        source,
      });
    });
  }

  const refs = Array.from(refsByCite.values());
  const fallbackUrls = extractReferenceUrlsFromLogs(startupLogs, 160);
  const usedUrlKeys = new Set(refs.map((item) => normalizeUrlKey(item.url)).filter(Boolean));
  const fallbackCursor = { index: 0 };

  if (!includeAllForPatent && citedNumbers.length > 0) {
    citedNumbers.forEach((cite) => {
      if (refsByCite.has(cite)) {
        return;
      }
      const fallbackUrl = pickUnusedFallbackUrl(fallbackUrls, usedUrlKeys, fallbackCursor);
      const source = String(retrieverMode || "").toLowerCase() === "slr2020_2025" ? "web_fallback" : "log";
      const entry = {
        cite,
        title: normalizeReferenceTitle("", fallbackUrl, cite),
        url: fallbackUrl,
        source,
      };
      refs.push(entry);
      refsByCite.set(cite, entry);
    });
  }

  const seenCiteByUrl = {};
  refs.forEach((ref) => {
    const urlKey = normalizeUrlKey(ref.url);
    if (!urlKey) {
      return;
    }
    if (!seenCiteByUrl[urlKey]) {
      seenCiteByUrl[urlKey] = ref.cite;
      return;
    }
    const replacementUrl = pickUnusedFallbackUrl(fallbackUrls, usedUrlKeys, fallbackCursor);
    if (!replacementUrl) {
      return;
    }
    ref.url = replacementUrl;
    ref.title = normalizeReferenceTitle(ref.title || "", replacementUrl, ref.cite);
    if (!ref.source || ref.source === "db") {
      ref.source = String(retrieverMode || "").toLowerCase() === "slr2020_2025" ? "web_fallback" : "log";
    }
  });

  if (includeAllForPatent && fallbackUrls.length > 0) {
    let nextCite = Math.max(
      0,
      ...refs
        .map((item) => (typeof item.cite === "number" ? item.cite : 0))
        .filter((value) => Number.isFinite(value))
    );
    fallbackUrls.forEach((url) => {
      const normalized = normalizeUrlKey(url);
      if (!normalized || usedUrlKeys.has(normalized)) {
        return;
      }
      usedUrlKeys.add(normalized);
      nextCite += 1;
      refs.push({
        cite: nextCite,
        title: normalizeReferenceTitle("", url, nextCite),
        url,
        source: "log",
      });
    });
  }

  refs.sort((a, b) => {
    if (typeof a.cite === "number" && typeof b.cite === "number") {
      return a.cite - b.cite;
    }
    return String(a.cite).localeCompare(String(b.cite));
  });

  if (includeAllForPatent) {
    return refs.slice(0, 60);
  }
  return refs;
};
const _dedupeAndTrim = (items, maxItems = 10) => {
  const seen = new Set();
  const result = [];
  items.forEach((item) => {
    const value = (item || "").trim();
    if (!value || seen.has(value)) {
      return;
    }
    seen.add(value);
    result.push(value);
  });
  if (result.length <= maxItems) {
    return result;
  }
  return result.slice(result.length - maxItems);
};

const _normalizeWarmStartLine = (line) =>
  (line || "").replace(/^Warm start update:\s*/i, "").trim();

const _stripWarmStartStepTag = (line) =>
  (line || "").replace(/\s*\(Step\s*\d+\s*\/\s*\d+\)\s*$/i, "").trim();

const extractStartupProgressFromLogs = (
  logs,
  backendStep = 1,
  reportAvailable = false,
  mode = "Co-Storm"
) => {
  const detailsByStep = { 1: [], 2: [], 3: [], 4: [], 5: [] };
  let step = Math.max(1, Math.min(backendStep || 1, 5));
  const isStorm = normalizeModeLabel(mode) === "Storm";
  const defaults = isStorm
    ? STORM_STARTUP_PROGRESS_DEFAULT_DETAILS
    : STARTUP_PROGRESS_DEFAULT_DETAILS;

  (logs || []).forEach((raw) => {
    const full = (raw || "").trim();
    if (!full) {
      return;
    }
    const line = _normalizeWarmStartLine(full);
    if (!line) {
      return;
    }

    if (isStorm) {
      // Find the highest matching step in this line so later-stage markers
      // dominate (e.g. "Compiling the final report" beats a stray "Step 1").
      let matchedStep = 0;
      for (const rule of STORM_STEP_PHRASE_RULES) {
        if (rule.pattern.test(line) && rule.step > matchedStep) {
          matchedStep = rule.step;
        }
      }
      if (matchedStep > 0) {
        step = Math.max(step, matchedStep);
        detailsByStep[matchedStep].push(line);
      }
      return;
    }

    // Co-Storm warm-start parsing (legacy behaviour).
    if (/Step\s*1\s*\/\s*[45]/i.test(line)) {
      step = Math.max(step, 1);
      detailsByStep[1].push(line);
    }
    if (/Finish browsing\s+\S+/i.test(line)) {
      step = Math.max(step, 1);
      detailsByStep[1].push(line);
      return;
    }
    if (/Organizing collected information/i.test(line)) {
      step = Math.max(step, 2);
      detailsByStep[2].push(line);
      return;
    }
    if (/Inserting collected information into knowledge base/i.test(line)) {
      step = Math.max(step, 3);
      detailsByStep[3].push(line);
      return;
    }
    if (/Synthesizing background information discussion utterances/i.test(line)) {
      step = Math.max(step, 4);
      detailsByStep[4].push(line);
      return;
    }
    if (/Compiling the final report/i.test(line) || /Step\s*5\s*\/\s*5/i.test(line)) {
      step = Math.max(step, 5);
      detailsByStep[5].push(line);
    }
  });

  if (reportAvailable) {
    step = 5;
  }

  Object.keys(detailsByStep).forEach((key) => {
    const stepKey = Number.parseInt(key, 10);
    const sanitized = detailsByStep[stepKey]
      .map((entry) => _stripWarmStartStepTag(entry))
      .filter(Boolean);
    const trimmed = _dedupeAndTrim(sanitized, 12);
    detailsByStep[stepKey] = trimmed.length ? trimmed : [defaults[stepKey]];
  });

  return {
    currentStep: step,
    detailsByStep,
  };
};

const _normalizePersonaLogLine = (line) =>
  (line || "").replace(/^Warm start update:\s*/i, "").trim();

const extractPersonaProgressFromLogs = (role, steps, logs) => {
  const detailsByStep = {};
  steps.forEach((_, idx) => {
    detailsByStep[idx] = [];
  });
  const roleLower = (role || "").toLowerCase();
  const isModerator = roleLower.includes("moderator");
  let reached = 0;
  (logs || []).forEach((raw) => {
    const line = _normalizePersonaLogLine(raw);
    if (!line) {
      return;
    }
    if (isModerator) {
      if (/Generating a new conversation turn/i.test(line)) {
        reached = Math.max(reached, 0);
        detailsByStep[0].push("Generating a new conversation turn");
      }
      if (/Start re-organizing mind map/i.test(line)) {
        reached = Math.max(reached, 1);
        detailsByStep[1].push("Start re-organizing mind map");
      }
      if (/reorganize/i.test(line) || /Start inserting information into mind map/i.test(line)) {
        reached = Math.max(reached, 1);
        detailsByStep[1].push(line);
      }
      if (/^\*\*Moderator\*\*:/i.test(line)) {
        reached = Math.max(reached, 1);
      }
      return;
    }

    if (/Deciding utterance intent/i.test(line)) {
      reached = Math.max(reached, 0);
      detailsByStep[0].push("Deciding utterance intent");
    }
    if (/Drafting utterance/i.test(line)) {
      reached = Math.max(reached, 1);
      detailsByStep[1].push("Drafting utterance");
    }
    if (/Reviewing discourse history/i.test(line)) {
      reached = Math.max(reached, 2);
      detailsByStep[2].push("Reviewing discourse history");
      // Logs often skip explicit drafting text; keep stage continuity.
      if (detailsByStep[1].length === 0) {
        detailsByStep[1].push("Drafting utterance");
      }
    }
    if (/Finish browsing\s+\S+/i.test(line) || /Browsing the Internet/i.test(line)) {
      reached = Math.max(reached, 3);
      detailsByStep[3].push(line);
    }
    if (/Start polishing utterance/i.test(line)) {
      reached = Math.max(reached, 4);
      detailsByStep[4].push("Start polishing utterance");
    }
    if (/Start inserting information into mind map/i.test(line) || /Finish inserting information into mind map/i.test(line)) {
      reached = Math.max(reached, 5);
      detailsByStep[5].push(line);
    }
    if (/Generating a new conversational turn/i.test(line)) {
      reached = Math.max(reached, 6);
      detailsByStep[6].push("Generating a new conversational turn");
    }
    if (/^\*\*[^*]+\*\*:/.test(line)) {
      reached = Math.max(reached, 6);
    }
  });

  Object.keys(detailsByStep).forEach((key) => {
    const idx = Number.parseInt(key, 10);
    detailsByStep[idx] = _dedupeAndTrim(detailsByStep[idx], 8);
  });

  return {
    index: Math.min(reached, Math.max(0, steps.length - 1)),
    detailsByStep,
  };
};


const startsWithKeyword = (value, keywords) => {
  if (!value) {
    return false;
  }
  const normalized = value.trim().toLowerCase();
  for (const keyword of keywords) {
    if (normalized === keyword || normalized.startsWith(keyword)) {
      return true;
    }
  }
  return false;
};

const getFeedbackIntent = (value) => {
  if (!value) {
    return "feedback";
  }
  if (startsWithKeyword(value, REPORT_KEYWORDS)) {
    return "report";
  }
  if (startsWithKeyword(value, PROCEED_KEYWORDS)) {
    return "proceed";
  }
  return "feedback";
};

const isExpertRole = (role) => {
  if (!role) {
    return false;
  }
  const roleLower = role.toLowerCase();
  if (roleLower.includes("moderator")) {
    return false;
  }
  if (roleLower.includes("general knowledge")) {
    return false;
  }
  if (roleLower.includes("guest")) {
    return false;
  }
  return true;
};

const getExpectedNextRole = (lastRole, pendingPromptRaw, pendingRole) => {
  const prompt = (pendingPromptRaw || "").toLowerCase();
  if (prompt.startsWith("respond to the moderator")) {
    return "gkp";
  }
  if (prompt.startsWith("share guidance for expert")) {
    return "expert";
  }
  if (
    prompt.includes("general knowledge provider")
    || prompt.startsWith("share guidance for section")
    || prompt.startsWith("provide feedback for section")
  ) {
    return "gkp";
  }
  if (!lastRole) {
    if (!pendingRole) {
      return null;
    }
    const pendingRoleLower = pendingRole.toLowerCase();
    if (pendingRoleLower.includes("moderator")) {
      return "moderator";
    }
    if (pendingRoleLower.includes("general knowledge")) {
      return "gkp";
    }
    if (isExpertRole(pendingRole)) {
      return "expert";
    }
    return null;
  }
  const lower = lastRole.toLowerCase();
  if (lower.includes("moderator")) {
    return "gkp";
  }
  if (lower.includes("general knowledge")) {
    return "expert";
  }
  if (isExpertRole(lastRole)) {
    if (pendingRole) {
      const pendingRoleLower = pendingRole.toLowerCase();
      if (pendingRoleLower.includes("moderator")) {
        return "moderator";
      }
      if (pendingRoleLower.includes("general knowledge")) {
        return "gkp";
      }
      if (isExpertRole(pendingRole)) {
        return "expert";
      }
    }
    return "expert";
  }
  if (pendingRole) {
    const pendingRoleLower = pendingRole.toLowerCase();
    if (pendingRoleLower.includes("moderator")) {
      return "moderator";
    }
    if (pendingRoleLower.includes("general knowledge")) {
      return "gkp";
    }
    if (isExpertRole(pendingRole)) {
      return "expert";
    }
  }
  return "moderator";
};

const buildPendingTurn = (role, signature, logStartOffset = 0, previousSignature = "") => {
  if (!role) {
    return null;
  }
  const steps = role === "Moderator"
    ? MODERATOR_PROGRESS_STEPS
    : isExpertRole(role)
    ? EXPERT_PROGRESS_STEPS
    : GKP_PROGRESS_STEPS;
  return {
    id: `${Date.now()}-${role}`,
    role,
    steps,
    index: 0,
    startSignature: signature,
    previousSignature: previousSignature || "",
    pendingRole: role,
    locked: true,
    logStartOffset,
    detailsByStep: {},
  };
};

const extractExpertName = (prompt) => {
  if (!prompt) {
    return null;
  }
  const match = prompt.match(/Share guidance for expert '([^']+)'/i);
  return match ? match[1].trim() : null;
};

const getConversationSignature = (conversation) => {
  if (!conversation || conversation.length === 0) {
    return "";
  }
  const last = conversation[conversation.length - 1] || {};
  return `${last.role || ""}:${last.utterance || ""}`;
};

const buildMindMapLines = (node, headingMap, titleMap, depth = 0, lines = []) => {
  if (!node) {
    return lines;
  }
  const name = node.name || "untitled";
  let headingId = null;
  if (name.toLowerCase() !== "root") {
    headingId = headingMap[slugifyHeading(name)] || titleMap[name.toLowerCase()] || null;
  }
  lines.push({ name, depth, headingId });
  (node.children || []).forEach((child) => buildMindMapLines(child, headingMap, titleMap, depth + 1, lines));
  return lines;
};

const extractSectionNameFromModeratorUtterance = (utterance) => {
  const text = (utterance || "").trim();
  if (!text) {
    return null;
  }
  const colonMatch = text.match(/Next,\s*let's\s*focus\s*on\s*section:\s*(.+)$/i);
  if (colonMatch && colonMatch[1]) {
    return colonMatch[1].trim();
  }
  const quotedMatch = text.match(/section\s+'([^']+)'/i);
  if (quotedMatch && quotedMatch[1]) {
    return quotedMatch[1].trim();
  }
  return null;
};

const splitMarkdownParagraphs = (markdownText) => {
  if (!markdownText) {
    return [];
  }
  const lines = markdownText.split(/\r?\n/);
  const paragraphs = [];
  let buffer = [];
  let inCodeFence = false;

  const flush = () => {
    if (buffer.length === 0) {
      return;
    }
    const value = buffer.join(" ").replace(/\s+/g, " ").trim();
    buffer = [];
    if (value.length >= 50) {
      paragraphs.push(value);
    }
  };

  lines.forEach((line) => {
    const trimmed = line.trim();
    if (trimmed.startsWith("```")) {
      flush();
      inCodeFence = !inCodeFence;
      return;
    }
    if (inCodeFence) {
      return;
    }
    if (!trimmed) {
      flush();
      return;
    }
    if (/^#{1,6}\s+/.test(trimmed)) {
      flush();
      return;
    }
    if (/^\$\$/.test(trimmed) || /^\\\[/.test(trimmed) || /^\\\(/.test(trimmed)) {
      return;
    }
    if (/^\|.*\|$/.test(trimmed)) {
      return;
    }
    if (/^([-*+]\s+|\d+\.\s+)/.test(trimmed)) {
      buffer.push(trimmed.replace(/^([-*+]|\d+\.)\s+/, ""));
      return;
    }
    buffer.push(trimmed);
  });
  flush();
  return paragraphs;
};

const buildReportSectionParagraphMap = (reportValue) => {
  const map = {};
  if (!reportValue) {
    return map;
  }
  const lines = reportValue.split(/\r?\n/);
  let currentSectionKey = null;
  let sectionLines = [];

  const flush = () => {
    if (!currentSectionKey) {
      sectionLines = [];
      return;
    }
    const paragraphs = splitMarkdownParagraphs(sectionLines.join("\n"));
    if (paragraphs.length > 0 && !map[currentSectionKey]) {
      map[currentSectionKey] = paragraphs;
    }
    sectionLines = [];
  };

  lines.forEach((line) => {
    const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);
    if (headingMatch) {
      flush();
      currentSectionKey = slugifyHeading(headingMatch[2] || "");
      return;
    }
    if (currentSectionKey) {
      sectionLines.push(line);
    }
  });
  flush();
  return map;
};

const buildMindMapSectionParagraphMap = (instanceValue) => {
  const map = {};
  const root = instanceValue?.knowledge_base?.tree;
  if (!root) {
    return map;
  }
  const visit = (node) => {
    if (!node) {
      return;
    }
    const name = (node.name || "").trim();
    if (name && name.toLowerCase() !== "root") {
      const key = slugifyHeading(name);
      const synthesizeOutput = typeof node.synthesize_output === "string" ? node.synthesize_output : "";
      const paragraphs = splitMarkdownParagraphs(synthesizeOutput);
      if (paragraphs.length > 0) {
        const existing = map[key] || [];
        const existingSize = existing.join(" ").length;
        const incomingSize = paragraphs.join(" ").length;
        if (!existing.length || incomingSize > existingSize) {
          map[key] = paragraphs;
        }
      }
    }
    (node.children || []).forEach((child) => visit(child));
  };
  visit(root);
  return map;
};

const ensureTwoSectionParagraphs = (sectionName, paragraphs) => {
  const values = (paragraphs || []).map((item) => (item || "").trim()).filter(Boolean);
  if (values.length >= 2) {
    return values.slice(0, 2);
  }
  if (values.length === 1) {
    const sentences = values[0]
      .split(/(?<=[.!?])\s+/)
      .map((sentence) => sentence.trim())
      .filter(Boolean);
    if (sentences.length >= 4) {
      const splitIndex = Math.ceil(sentences.length / 2);
      return [
        sentences.slice(0, splitIndex).join(" "),
        sentences.slice(splitIndex).join(" "),
      ];
    }
    return [
      values[0],
      `This section further clarifies the key ideas, assumptions, and practical implications for ${sectionName}.`,
    ];
  }
  return [
    `${sectionName} introduces the main concepts and framing needed for this part of the discussion.`,
    `It then expands on methods, evidence, and implications so the next persona can continue with focused, section-specific depth.`,
  ];
};

const escapeRegExp = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const upsertFeedbackRefinementBlock = (
  reportValue,
  { turnKey, role, sectionName, paragraphs }
) => {
  const baseReport = reportValue || "";
  if (!baseReport.trim()) {
    return baseReport;
  }
  const markerStart = `<!-- FEEDBACK_UPDATE_START:${turnKey} -->`;
  const markerEnd = `<!-- FEEDBACK_UPDATE_END:${turnKey} -->`;
  const sectionTitle = sectionName || "Current section";
  const blockLines = [
    markerStart,
    `#### Feedback refinement from ${role}`,
    `Section focus: ${sectionTitle}`,
    "",
    ...paragraphs,
    markerEnd,
  ];
  const block = blockLines.join("\n");

  let cleanedReport = baseReport;
  const existingPattern = new RegExp(
    `${escapeRegExp(markerStart)}[\\s\\S]*?${escapeRegExp(markerEnd)}`,
    "g"
  );
  cleanedReport = cleanedReport.replace(existingPattern, "").replace(/\n{3,}/g, "\n\n").trim();

  if (sectionName) {
    const sectionSlug = slugifyHeading(sectionName);
    const lines = cleanedReport.split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const match = lines[i].match(/^(#{1,6})\s+(.+)$/);
      if (!match) {
        continue;
      }
      if (slugifyHeading(match[2] || "") !== sectionSlug) {
        continue;
      }
      const insertion = ["", block, ""];
      lines.splice(i + 1, 0, ...insertion);
      return lines.join("\n").replace(/\n{3,}/g, "\n\n").trim();
    }
  }

  return `${cleanedReport}\n\n${block}\n`.replace(/\n{3,}/g, "\n\n").trim();
};

const buildThumbsUpEnhancement = ({
  selectedReasonIds,
  otherText,
  sectionName,
  role,
}) => {
  const sectionLabel = sectionName || "relevant sections";
  const notes = [];
  const paragraphs = [];
  const selected = new Set(selectedReasonIds || []);

  if (selected.has("accurate")) {
    notes.push(
      `Updated: clarified the ${sectionLabel} and added supporting detail for accuracy.`
    );
    paragraphs.push(
      `Key takeaway: this section now keeps the original conclusion and tightens wording for precision. Ambiguous phrasing is reduced so claims are easier to verify and trace to supporting evidence.`
    );
  }
  if (selected.has("helpful")) {
    notes.push("Updated: added practical next steps to make the response more useful.");
    paragraphs.push(
      `Practical next steps are added so readers can act immediately: identify required inputs, run the method in a small pilot, validate outcomes against a baseline, and iterate with clear success criteria.`
    );
  }
  if (selected.has("clear_explanation")) {
    notes.push("Updated: reorganized the explanation into simpler step-by-step parts.");
    paragraphs.push(
      `The explanation is rewritten into step-by-step flow: define core terms first, then show the procedure in smaller stages, and finally summarize the result before technical detail.`
    );
  }
  if (selected.has("well_formatted")) {
    notes.push("Updated: improved structure and formatting for easier reading.");
    paragraphs.push(
      `Formatting is improved using structured bullets, concise sub-points, and separated examples versus explanation so the section can be scanned quickly without losing detail.`
    );
  }
  if (selected.has("good_examples")) {
    notes.push("Updated: added more examples to build on what you found useful.");
    paragraphs.push(
      `Additional examples are included: a beginner-friendly worked example, a more advanced variant, and where relevant, explicit input/output style demonstrations to reinforce application.`
    );
  }
  if (selected.has("easy_to_understand")) {
    notes.push("Updated: simplified wording and added a plain-language version.");
    paragraphs.push(
      `A plain-language pass is applied by replacing dense technical wording with simpler terms and adding short analogies where they improve intuition without changing the technical meaning.`
    );
  }
  if (selected.has("relevant")) {
    notes.push("Updated: made the response more focused on your exact question.");
    paragraphs.push(
      `The section is re-anchored to the original user intent by removing tangential content and emphasizing only details that directly answer the question with deeper specificity.`
    );
  }
  if (selected.has("good_code_solution")) {
    notes.push(
      "Updated: enhanced the code with comments, usage examples, and clearer explanation."
    );
    paragraphs.push(
      `Code-related content is strengthened with clearer inline comments, edge-case notes, example usage, expected outputs, and brief complexity/testing guidance for reliability.`
    );
  }
  if (selected.has("insightful")) {
    notes.push("Updated: added deeper context and extra insight connected to your question.");
    paragraphs.push(
      `Added deeper context on why the method matters, including alternative approaches, trade-offs, and decision criteria so readers can choose the right approach for their scenario.`
    );
  }
  if (otherText && otherText.trim()) {
    const trimmed = otherText.trim();
    notes.push(`Updated based on your note: ${trimmed}.`);
    paragraphs.push(
      `Custom refinement applied from user note: ${trimmed}.`
    );
  }

  if (paragraphs.length === 0) {
    paragraphs.push(
      `Positive feedback was recorded for ${role}. The report keeps the core answer and adds targeted refinements for clarity and usefulness.`
    );
  }

  return { notes, paragraphs };
};

const buildThumbsDownEnhancement = ({
  selectedReasonIds,
  otherText,
  sectionName,
  role,
}) => {
  const sectionLabel = sectionName || "relevant sections";
  const notes = [];
  const paragraphs = [];
  const selected = new Set(selectedReasonIds || []);

  if (selected.has("incorrect_answer")) {
    notes.push(
      "Updated based on your feedback: corrected the answer and clarified the main point."
    );
    paragraphs.push(
      `Corrections were applied in ${sectionLabel}: inaccurate claims are fixed, misleading wording is removed, and the central answer is rewritten with explicit supporting justification where available.`
    );
  }
  if (selected.has("missing_details")) {
    notes.push(
      "Updated based on your feedback: added missing details, examples, and important steps."
    );
    paragraphs.push(
      `The section now includes skipped assumptions, edge-case handling, implementation notes, and additional worked examples so readers can reproduce the approach without missing critical steps.`
    );
  }
  if (selected.has("irrelevant")) {
    notes.push(
      "Updated based on your feedback: removed unrelated content and focused the response on your question."
    );
    paragraphs.push(
      `Off-topic material is removed and the writing is re-anchored to the user intent so each paragraph directly answers the requested scope for ${sectionLabel}.`
    );
  }
  if (selected.has("confusing_explanation")) {
    notes.push(
      "Updated based on your feedback: simplified the explanation and made it easier to follow."
    );
    paragraphs.push(
      `The explanation is simplified with defined terms, shorter steps, and a plain-English framing layer before technical depth so progression is clearer.`
    );
  }
  if (selected.has("code_error")) {
    notes.push(
      "Updated based on your feedback: fixed the code issue and added a working example."
    );
    paragraphs.push(
      `Code-related content is repaired by fixing syntax and logic issues, restoring required imports and variable consistency, and adding a runnable example with expected behavior.`
    );
  }
  if (selected.has("too_verbose")) {
    notes.push(
      "Updated based on your feedback: shortened the response and made the key answer easier to find."
    );
    paragraphs.push(
      `Verbose phrasing is compressed: repetition is removed, background is trimmed, and key conclusions are moved to the front with concise supporting detail.`
    );
  }
  if (selected.has("flowchart_simple_linear")) {
    notes.push(
      "Updated based on your feedback: expanded the flowchart with branching, decision points, and a more realistic workflow structure."
    );
    paragraphs.push(
      `Flowchart content is upgraded from linear chains to richer workflows by adding decision nodes, conditional branches, retry/fallback loops, parallel lanes, grouped modules, and subflows where relevant.`
    );
  }
  if (otherText && otherText.trim()) {
    const trimmed = otherText.trim();
    notes.push(`Updated based on your feedback: ${trimmed}.`);
    paragraphs.push(
      `Custom revision requested by the user is applied: ${trimmed}.`
    );
  }

  if (paragraphs.length === 0) {
    paragraphs.push(
      `Corrective feedback was recorded for ${role}. The report is revised for precision, relevance, and implementation quality in ${sectionLabel}.`
    );
  }

  return { notes, paragraphs };
};

export default function Home() {
  const [topicInput, setTopicInput] = useState("");
  const [topics, setTopics] = useState([]);
  const [showPurpose, setShowPurpose] = useState(false);
  const [writingPurpose, setWritingPurpose] = useState("");
  const [toasts, setToasts] = useState([]);
  const [inputsLocked, setInputsLocked] = useState(false);
  const [retriever, setRetriever] = useState("Auto");
  const [mode, setMode] = useState("Storm");
  const [outputDir, setOutputDir] = useState("../Data");
  const [runId, setRunId] = useState(null);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const [showLibrary, setShowLibrary] = useState(false);
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [libraryItems, setLibraryItems] = useState([]);
  const [librarySelected, setLibrarySelected] = useState(null);
  const [renameTarget, setRenameTarget] = useState(null);
  const [renameValue, setRenameValue] = useState("");
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [showReport, setShowReport] = useState(false);
  const [reportText, setReportText] = useState("");
  const [instanceDump, setInstanceDump] = useState(null);
  const [feedbackInput, setFeedbackInput] = useState("");
  const [feedbackChoice, setFeedbackChoice] = useState(null);
  const [queuedFeedback, setQueuedFeedback] = useState([]);
  const [userTurns, setUserTurns] = useState([]);
  const [startupLogTail, setStartupLogTail] = useState([]);
  const [startupActivityExpanded, setStartupActivityExpanded] = useState(true);
  const [pendingReportOpen, setPendingReportOpen] = useState(false);
  const [, setPendingReportRequestedAt] = useState(null);
  const [, setPendingReportSnapshot] = useState("");
  const [debugEnabled, setDebugEnabled] = useState(false);
  const [pendingSystemTurn, setPendingSystemTurn] = useState(null);
  const [awaitingPersona, setAwaitingPersona] = useState(false);
  const [awaitingStartSignature, setAwaitingStartSignature] = useState("");
  const [awaitingExpectedRole, setAwaitingExpectedRole] = useState(null);
  const [continueLoading, setContinueLoading] = useState(false);
  const [continueStartSignature, setContinueStartSignature] = useState("");
  const [continueStartTurnCount, setContinueStartTurnCount] = useState(null);
  const [postTurnUpdating, setPostTurnUpdating] = useState(false);
  const [postTurnSyncPending, setPostTurnSyncPending] = useState(false);
  const [postTurnSyncTick, setPostTurnSyncTick] = useState(0);
  const [postTurnReportMtimeBaseline, setPostTurnReportMtimeBaseline] = useState(0);
  const [postTurnDumpMtimeBaseline, setPostTurnDumpMtimeBaseline] = useState(0);
  const [feedbackReportUpdating, setFeedbackReportUpdating] = useState(false);
  const [retrieverSwitching, setRetrieverSwitching] = useState(false);
  const [retrieverDropdownOpen, setRetrieverDropdownOpen] = useState(false);
  const retrieverDropdownRef = useRef(null);
  const [decisionRetrieverDropdownOpen, setDecisionRetrieverDropdownOpen] = useState(false);
  const [pinnedRetrieverDropdownOpen, setPinnedRetrieverDropdownOpen] = useState(false);
  // Prompt-style selector. Loaded from `GET /styles`. Persists `style_id` in
  // each `POST /run` body and is rendered as a "Style" pill under "Source".
  const [styleId, setStyleId] = useState("wikipedia");
  const [styleOptions, setStyleOptions] = useState([
    { id: "wikipedia", display_name: "Wiki", outline_style: "freeform" },
    { id: "JTBDbyConsumer", display_name: "JTBD", outline_style: "fixed_scaffold" },
    { id: "Free", display_name: "Free", outline_style: "freeform" },
  ]);
  const [styleDropdownOpen, setStyleDropdownOpen] = useState(false);
  const [turnTransitionMode, setTurnTransitionMode] = useState(null);
  const [activeSection, setActiveSection] = useState(null);
  const [activityExpandedByTurn, setActivityExpandedByTurn] = useState({});
  const [personaActions, setPersonaActions] = useState({});
  const [pdfExportingItemId, setPdfExportingItemId] = useState(null);
  const [showBackgroundDiscussion, setShowBackgroundDiscussion] = useState(false);
  const [stormHistoryOpen, setStormHistoryOpen] = useState(false);
  const [stormHistoryItems, setStormHistoryItems] = useState([]);
  const [stormHistoryActiveExpert, setStormHistoryActiveExpert] = useState("");
  const [stormHistoryLoading, setStormHistoryLoading] = useState(false);
  const [stormHistoryError, setStormHistoryError] = useState(null);
  const [confirmDialog, setConfirmDialog] = useState({
    open: false,
    actionType: null,
    payload: null,
  });
  const [confirmActionLoading, setConfirmActionLoading] = useState(false);
  const lastPersonaNoticeSignatureRef = useRef("");
  const personaColorByRoleRef = useRef({});
  const continueLoadingStartedAtRef = useRef(0);
  const postTurnUpdatingStartedAtRef = useRef(0);
  const postTurnSyncInFlightRef = useRef(false);
  const postTurnSyncStartedAtRef = useRef(0);
  const updatingPhaseStartedAtRef = useRef(0);
  const postTurnReportBaselineRef = useRef("");
  const postTurnDumpBaselineRef = useRef("");
  const startupLogNextRef = useRef(0);
  const pushToast = useCallback((text, tone = "info", duration = 2800) => {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts((prev) => [...prev, { id, text, tone }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((toast) => toast.id !== id));
    }, duration);
  }, []);
  const getPersonaTitleColor = useCallback((role) => {
    if (!role) {
      return null;
    }
    const lower = role.toLowerCase();
    const isModerator = lower.includes("moderator");
    if (!isModerator && !lower.includes("general knowledge") && !isExpertRole(role)) {
      return null;
    }
    if (isModerator) {
      personaColorByRoleRef.current[role] = MODERATOR_TITLE_COLOR;
      return MODERATOR_TITLE_COLOR;
    }
    if (!personaColorByRoleRef.current[role]) {
      const usedColors = new Set(
        Object.values(personaColorByRoleRef.current).filter(Boolean)
      );
      usedColors.add(MODERATOR_TITLE_COLOR);
      const availableColors = PERSONA_NAME_COLORS.filter((color) => !usedColors.has(color));
      if (availableColors.length > 0) {
        const randomIndex = Math.floor(Math.random() * availableColors.length);
        personaColorByRoleRef.current[role] = availableColors[randomIndex];
      } else {
        // Keep assigning distinct readable colors even after the preset palette is exhausted.
        let generated = "";
        let attempts = 0;
        while (!generated || usedColors.has(generated)) {
          const hue = Math.floor(Math.random() * 360);
          generated = `hsl(${hue} 70% 40%)`;
          attempts += 1;
          if (attempts > 50) {
            break;
          }
        }
        personaColorByRoleRef.current[role] = generated || "#1d4ed8";
      }
    }
    return personaColorByRoleRef.current[role];
  }, []);

  const latestTopic = topics.length ? topics[topics.length - 1] : "";
  const selectedLibraryItem = useMemo(
    () => libraryItems.find((item) => item.id === librarySelected) || null,
    [libraryItems, librarySelected]
  );
  const activeArticleMode = normalizeModeLabel(
    librarySelected ? selectedLibraryItem?.mode : status?.mode || mode
  );
  const showStormHistoryBanner = Boolean(
    showReport && reportText && activeArticleMode === "Storm" && (librarySelected || runId)
  );
  const stormHistoryByExpert = useMemo(() => {
    const grouped = new Map();
    (stormHistoryItems || []).forEach((item) => {
      const parsed = parseStormExpertRole(item?.role);
      const key = parsed.expertName || "Expert";
      const existing = grouped.get(key) || {
        expertName: key,
        expertDescription: parsed.expertDescription || "",
        entries: [],
      };
      if (!existing.expertDescription && parsed.expertDescription) {
        existing.expertDescription = parsed.expertDescription;
      }
      existing.entries.push(item);
      grouped.set(key, existing);
    });
    return Array.from(grouped.values());
  }, [stormHistoryItems]);
  const activeStormHistoryExpert = useMemo(() => {
    if (!stormHistoryByExpert.length) {
      return null;
    }
    return (
      stormHistoryByExpert.find((group) => group.expertName === stormHistoryActiveExpert)
      || stormHistoryByExpert[0]
    );
  }, [stormHistoryByExpert, stormHistoryActiveExpert]);
  const normalizedRunStatus = String(status?.status || "").toLowerCase();
  const isRunning = normalizedRunStatus === "running";
  const hasActiveLiveRun =
    Boolean(runId) && (normalizedRunStatus === "running" || normalizedRunStatus === "queued");
  const progressStep = status?.progress_step || 1;
  const waitingForUser = status?.waiting_for_input && status?.pending_kind !== "topic";
  const hasConversation = (status?.conversation || []).length > 0;
  const hasModeratorPrompt = Boolean(status?.moderator_prompt);
  const showInteraction = (hasConversation || hasModeratorPrompt) && progressStep >= 4;
  const startupProgress = useMemo(
    () => extractStartupProgressFromLogs(
      startupLogTail,
      progressStep,
      status?.report_available,
      activeArticleMode
    ),
    [startupLogTail, progressStep, status?.report_available, activeArticleMode]
  );
  const startupCurrentStep = startupProgress.currentStep;
  const startupStepLabels =
    activeArticleMode === "Storm" ? STORM_STARTUP_PROGRESS_STEPS : STARTUP_PROGRESS_STEPS;
  const startupCurrentSummary =
    startupStepLabels[startupCurrentStep - 1] || startupStepLabels[0];
  const startupCurrentDetails = startupProgress.detailsByStep?.[startupCurrentStep] || [];
  const moderatorPrompt = status?.moderator_prompt || "";
  const showMindMap = !showLibrary && (showInteraction || showReport || Boolean(moderatorPrompt));
  const showSidebarContext =
    !showLibrary
    && (showMindMap || (status?.conversation || []).length > 0 || Boolean(moderatorPrompt) || Boolean(reportText));
  const showRunStatus = ["failed", "finished", "stopped"].includes(status?.status);
  const showPinnedInput =
    !showLibrary && Boolean(runId) && (showInteraction || Boolean(moderatorPrompt)) && !showReport;
  const showSegmentedControl = showInteraction || Boolean(moderatorPrompt);

  const lastConversationRole = status?.conversation?.length
    ? status.conversation[status.conversation.length - 1].role || ""
    : "";
  const hasNonModeratorTurn = (status?.conversation || []).some((turn) => {
    const role = String(turn?.role || "").toLowerCase();
    return role && !role.includes("moderator");
  });
  const isInitialModeratorTurn =
    waitingForUser && Boolean(moderatorPrompt) && !hasNonModeratorTurn;
  const lastConversationIsGkp = lastConversationRole.toLowerCase().includes("general knowledge");
  const lastConversationIsModerator = lastConversationRole.toLowerCase().includes("moderator");
  const conversationSignature = useMemo(() => getConversationSignature(status?.conversation), [status?.conversation]);
  const shouldAskDecision = waitingForUser;
  const isUpdatingPhase =
    postTurnUpdating || postTurnSyncPending || feedbackReportUpdating || retrieverSwitching;
  const shouldShowDecisionCard =
    showInteraction
    && (
      shouldAskDecision
      || pendingReportOpen
      || continueLoading
      || isUpdatingPhase
      || turnTransitionMode
    );
  const backgroundDiscussionTurns = useMemo(() => {
    const history = instanceDump?.conversation_history || [];
    if (!Array.isArray(history) || history.length === 0) {
      return [];
    }
    const bgTurns = [];
    for (const turn of history) {
      if (!turn || typeof turn !== "object") continue;
      const role = String(turn.role || "").trim();
      const utterance = String(turn.utterance || turn.raw_utterance || "").trim();
      if (!role || !utterance) continue;
      const roleLower = role.toLowerCase();
      if (roleLower.includes("background discussion")) {
        bgTurns.push({ role, utterance });
      }
    }
    return bgTurns;
  }, [instanceDump]);

  const baseTurns = useMemo(() => {
    const turns = status?.conversation || [];
    if (turns.length > 0) {
      return turns;
    }
    if (moderatorPrompt) {
      return [{ role: "Moderator", utterance: moderatorPrompt, __virtual: true }];
    }
    return [];
  }, [status?.conversation, moderatorPrompt]);
  const conversationItems = useMemo(() => {
    // Backend echoes accepted human input back into status.conversation as
    // role "You" (see POST /input/{run_id} in run_costorm_api.py). During a
    // live session this collides with the optimistic local userTurns entry
    // we add for instant feedback in handleSendFeedback, producing two
    // identical green "Human feedback" cards. Drop the local entry once the
    // backend echo has arrived so only the canonical card is rendered.
    const backendHumanUtterances = new Set();
    baseTurns.forEach((turn) => {
      const role = String(turn?.role || "").toLowerCase();
      if (role === "you" || role === "user" || role.startsWith("human")) {
        const utterance = String(turn?.utterance || "").trim();
        if (utterance) {
          backendHumanUtterances.add(utterance);
        }
      }
    });
    const buckets = new Map();
    userTurns.forEach((turn) => {
      const text = String(turn?.text || "").trim();
      if (text && backendHumanUtterances.has(text)) {
        return;
      }
      const index = Math.min(turn.afterIndex || 0, baseTurns.length);
      const existing = buckets.get(index) || [];
      existing.push(turn);
      buckets.set(index, existing);
    });
    const items = [];
    const prepend = buckets.get(0) || [];
    prepend.forEach((turn) => items.push({ type: "user", turn }));
    baseTurns.forEach((turn, index) => {
      items.push({ type: "system", turn, turnIndex: index });
      const bucket = buckets.get(index + 1) || [];
      bucket.forEach((userTurn) => items.push({ type: "user", turn: userTurn }));
    });
    if (pendingSystemTurn) {
      items.push({ type: "pending", turn: pendingSystemTurn });
    }
    return items;
  }, [baseTurns, userTurns, pendingSystemTurn]);
  const latestPersonaTurnIndex = baseTurns.length - 1;
  const sectionByTurnIndex = useMemo(() => {
    const mapping = {};
    let currentSection = null;
    baseTurns.forEach((turn, index) => {
      const roleLower = (turn?.role || "").toLowerCase();
      if (roleLower.includes("moderator")) {
        const sectionName = extractSectionNameFromModeratorUtterance(turn?.utterance || "");
        if (sectionName) {
          currentSection = sectionName;
        }
      }
      mapping[index] = currentSection;
    });
    return mapping;
  }, [baseTurns]);
  const updatePersonaAction = useCallback((turnKey, updater) => {
    setPersonaActions((prev) => {
      const current = prev[turnKey] || createPersonaActionState();
      const nextValue = typeof updater === "function" ? updater(current) : { ...current, ...updater };
      return { ...prev, [turnKey]: nextValue };
    });
  }, []);
  const handlePersonaVote = useCallback((turnKey, vote) => {
    updatePersonaAction(turnKey, (current) => ({
      ...current,
      vote,
      feedbackPanelVisible:
        current.vote === vote
          ? !Boolean(current.feedbackPanelVisible)
          : true,
    }));
  }, [updatePersonaAction]);
  const handlePersonaLikeReasonToggle = useCallback((turnKey, reasonId) => {
    updatePersonaAction(turnKey, (current) => {
      const likedReasons = { ...(current.likedReasons || {}) };
      likedReasons[reasonId] = !likedReasons[reasonId];
      return {
        ...current,
        vote: "up",
        feedbackPanelVisible: true,
        likedReasons,
      };
    });
  }, [updatePersonaAction]);
  const handlePersonaLikeOtherChange = useCallback((turnKey, value) => {
    updatePersonaAction(turnKey, (current) => ({
      ...current,
      vote: "up",
      feedbackPanelVisible: true,
      likedOther: value,
    }));
  }, [updatePersonaAction]);
  const handlePersonaLikeSubmit = useCallback(
    async ({ turnKey, role, sectionName }) => {
      const actionState = personaActions[turnKey] || createPersonaActionState();
      const selectedReasonIds = THUMBS_UP_REASON_OPTIONS.map((option) => option.id).filter(
        (reasonId) => Boolean(actionState.likedReasons?.[reasonId])
      );
      const otherText = (actionState.likedOther || "").trim();
      if (selectedReasonIds.length === 0 && !otherText) {
        pushToast("Select at least one option or enter Other before submitting.", "info", 2400);
        return;
      }
      postTurnUpdatingStartedAtRef.current = Date.now();
      setPostTurnSyncPending(false);
      setPostTurnUpdating(true);
      setFeedbackReportUpdating(true);
      updatePersonaAction(turnKey, { feedbackPanelVisible: false });

      const { notes, paragraphs } = buildThumbsUpEnhancement({
        selectedReasonIds,
        otherText,
        sectionName,
        role,
      });

      let latestReport = reportText || "";
      try {
        if (!latestReport.trim() && runId) {
          const reportResp = await axios.get(`${API_BASE}/report/${runId}`);
          latestReport = reportResp?.data?.report || "";
        }
        if (!latestReport.trim()) {
          setFeedbackReportUpdating(false);
          setPostTurnUpdating(false);
          pushToast("Report is not available yet to update.", "info", 2600);
          return;
        }

        const updatedReport = upsertFeedbackRefinementBlock(latestReport, {
          turnKey,
          role,
          sectionName,
          paragraphs,
        });
        if (runId) {
          await axios.post(`${API_BASE}/report/${runId}/override`, { report: updatedReport });
          const [reportResp, instanceResp] = await Promise.all([
            axios.get(`${API_BASE}/report/${runId}`),
            axios.get(`${API_BASE}/instance_dump/${runId}`),
          ]);
          setReportText(reportResp?.data?.report || updatedReport);
          setInstanceDump(instanceResp?.data || null);
        } else {
          setReportText(updatedReport);
        }
        updatePersonaAction(turnKey, (current) => ({
          ...current,
          feedbackPanelVisible: false,
          likeSubmitted: true,
          lastLikeNotes: notes,
        }));
        if (notes.length > 0) {
          notes.forEach((note, index) => {
            pushToast(note, "success", 3200 + index * 450);
          });
        } else {
          pushToast("Updated report from your positive feedback.", "success", 3000);
        }
      } catch (err) {
        setError(err?.response?.data || err.message || String(err));
      } finally {
        setFeedbackReportUpdating(false);
      }
    },
    [personaActions, reportText, runId, updatePersonaAction, pushToast]
  );
  const handlePersonaDislikeReasonToggle = useCallback((turnKey, reasonId) => {
    updatePersonaAction(turnKey, (current) => {
      const dislikedReasons = { ...(current.dislikedReasons || {}) };
      dislikedReasons[reasonId] = !dislikedReasons[reasonId];
      return {
        ...current,
        vote: "down",
        feedbackPanelVisible: true,
        dislikedReasons,
      };
    });
  }, [updatePersonaAction]);
  const handlePersonaDislikeOtherChange = useCallback((turnKey, value) => {
    updatePersonaAction(turnKey, (current) => ({
      ...current,
      vote: "down",
      feedbackPanelVisible: true,
      dislikedOther: value,
    }));
  }, [updatePersonaAction]);
  const handlePersonaDislikeSubmit = useCallback(
    async ({ turnKey, role, sectionName }) => {
      const actionState = personaActions[turnKey] || createPersonaActionState();
      const selectedReasonIds = THUMBS_DOWN_REASON_OPTIONS.map((option) => option.id).filter(
        (reasonId) => Boolean(actionState.dislikedReasons?.[reasonId])
      );
      const otherText = (actionState.dislikedOther || "").trim();
      if (selectedReasonIds.length === 0 && !otherText) {
        pushToast("Select at least one option or enter Other before submitting.", "info", 2400);
        return;
      }
      postTurnUpdatingStartedAtRef.current = Date.now();
      setPostTurnSyncPending(false);
      setPostTurnUpdating(true);
      setFeedbackReportUpdating(true);
      updatePersonaAction(turnKey, { feedbackPanelVisible: false });

      const { notes, paragraphs } = buildThumbsDownEnhancement({
        selectedReasonIds,
        otherText,
        sectionName,
        role,
      });

      let latestReport = reportText || "";
      try {
        if (!latestReport.trim() && runId) {
          const reportResp = await axios.get(`${API_BASE}/report/${runId}`);
          latestReport = reportResp?.data?.report || "";
        }
        if (!latestReport.trim()) {
          setFeedbackReportUpdating(false);
          setPostTurnUpdating(false);
          pushToast("Report is not available yet to update.", "info", 2600);
          return;
        }

        const updatedReport = upsertFeedbackRefinementBlock(latestReport, {
          turnKey,
          role,
          sectionName,
          paragraphs,
        });
        if (runId) {
          await axios.post(`${API_BASE}/report/${runId}/override`, { report: updatedReport });
          const [reportResp, instanceResp] = await Promise.all([
            axios.get(`${API_BASE}/report/${runId}`),
            axios.get(`${API_BASE}/instance_dump/${runId}`),
          ]);
          setReportText(reportResp?.data?.report || updatedReport);
          setInstanceDump(instanceResp?.data || null);
        } else {
          setReportText(updatedReport);
        }
        updatePersonaAction(turnKey, (current) => ({
          ...current,
          feedbackPanelVisible: false,
          dislikeSubmitted: true,
          lastDislikeNotes: notes,
        }));
        if (notes.length > 0) {
          notes.forEach((note, index) => {
            pushToast(note, "success", 3200 + index * 450);
          });
        } else {
          pushToast("Updated report from your feedback.", "success", 3000);
        }
      } catch (err) {
        setError(err?.response?.data || err.message || String(err));
      } finally {
        setFeedbackReportUpdating(false);
      }
    },
    [personaActions, reportText, runId, updatePersonaAction, pushToast]
  );
  const handlePersonaCommentToggle = useCallback((turnKey) => {
    updatePersonaAction(turnKey, (current) => {
      const opening = !current.editing;
      return {
        ...current,
        editing: opening,
        draft: opening ? (current.draft || current.comment || "") : current.draft,
        commentTouched: opening ? false : current.commentTouched,
      };
    });
  }, [updatePersonaAction]);
  const handlePersonaCommentChange = useCallback((turnKey, draft) => {
    updatePersonaAction(turnKey, { draft, commentTouched: true });
  }, [updatePersonaAction]);
  const handlePersonaCommentSubmit = useCallback((turnKey) => {
    updatePersonaAction(turnKey, (current) => ({
      ...current,
      comment: (current.draft || "").trim(),
      draft: (current.draft || "").trim(),
      commentTouched: false,
      editing: false,
    }));
    pushToast("Comment saved", "success", 1800);
  }, [updatePersonaAction, pushToast]);

  const debugInfo = useMemo(
    () => ({
      pendingReportOpen,
      feedbackChoice,
      waitingForUser,
      shouldAskDecision,
      shouldShowDecisionCard,
      status,
    }),
    [
      pendingReportOpen,
      feedbackChoice,
      waitingForUser,
      shouldAskDecision,
      shouldShowDecisionCard,
      status,
    ]
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const resp = await axios.get(`${API_BASE}/styles`);
        const list = Array.isArray(resp?.data?.styles) ? resp.data.styles : [];
        if (!cancelled && list.length > 0) {
          setStyleOptions(list);
          // Keep current selection if still present; otherwise default to first.
          if (!list.some((opt) => opt.id === styleId)) {
            setStyleId(list[0].id);
          }
        }
      } catch {
        // Silent fallback to the default Wiki entry already in styleOptions.
      }
    })();
    return () => { cancelled = true; };
    // Run once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!runId) {
      return undefined;
    }
    let cancelled = false;
    const poll = async () => {
      try {
        const resp = await axios.get(`${API_BASE}/status/${runId}`);
        if (!cancelled) {
          setStatus(resp.data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    poll();
    const id = setInterval(poll, 2000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [runId]);

  useEffect(() => {
    if (!runId) {
      startupLogNextRef.current = 0;
      setStartupLogTail([]);
      return undefined;
    }
    let cancelled = false;
    const pollLogs = async () => {
      try {
        const resp = await axios.get(`${API_BASE}/logs/${runId}`, {
          params: { since: startupLogNextRef.current },
        });
        if (!cancelled) {
          const newLogs = resp?.data?.logs || [];
          const nextIndex = Number.parseInt(resp?.data?.next_index, 10);
          if (!Number.isNaN(nextIndex)) {
            startupLogNextRef.current = nextIndex;
          } else {
            startupLogNextRef.current += newLogs.length;
          }
          if (newLogs.length > 0) {
            setStartupLogTail((prev) => {
              const merged = [...prev, ...newLogs];
              if (merged.length > 20000) {
                return merged.slice(merged.length - 20000);
              }
              return merged;
            });
          }
        }
      } catch (err) {
        if (!cancelled && status?.status !== "running") {
          startupLogNextRef.current = 0;
          setStartupLogTail([]);
        }
      }
    };
    pollLogs();
    const id = setInterval(pollLogs, 2000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [runId, status?.status]);

  useEffect(() => {
    if (!debugEnabled || !status) {
      return;
    }
    console.info("[storm] status", status);
  }, [debugEnabled, status]);

  useEffect(() => {
    const effective = String(status?.effective_retriever || "").trim();
    if (!effective || retrieverSwitching) {
      return;
    }
    if (effective !== retriever) {
      setRetriever(effective);
    }
  }, [status?.effective_retriever, retriever, retrieverSwitching]);

  useEffect(() => {
    if (!status?.mode) {
      return;
    }
    const nextMode = normalizeModeLabel(status.mode);
    if (nextMode !== mode) {
      setMode(nextMode);
    }
  }, [status?.mode, mode]);

  useEffect(() => {
    if (!showLibrary) {
      return undefined;
    }
    let cancelled = false;
    const load = async () => {
      try {
        const resp = await axios.get(`${API_BASE}/library`, {
          params: { output_dir: outputDir },
        });
        if (!cancelled) {
          setLibraryItems(resp.data.items || []);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [showLibrary, outputDir]);

  useEffect(() => {
    if (!showReport) {
      return undefined;
    }
    let cancelled = false;
    const loadReport = async () => {
      try {
        if (librarySelected) {
          const [reportResp, instanceResp] = await Promise.all([
            axios.get(`${API_BASE}/library/${librarySelected}/report`, {
              params: { output_dir: outputDir },
            }),
            axios.get(`${API_BASE}/library/${librarySelected}/instance_dump`, {
              params: { output_dir: outputDir },
            }),
          ]);
          if (!cancelled) {
            setReportText(reportResp.data.report || "");
            setInstanceDump(instanceResp.data || null);
          }
        } else if (runId) {
          // Opening the Report tab triggers an on-demand refresh so the report
          // reflects the latest conversation (the backend regenerates sections
          // whose knowledge-base nodes changed). Falls back gracefully to a
          // plain read if the refresh endpoint is unavailable or the run is not
          // active.
          let reportData = null;
          try {
            const refreshResp = await axios.post(
              `${API_BASE}/report/${runId}/refresh`
            );
            reportData = refreshResp?.data || null;
          } catch (refreshErr) {
            reportData = null;
          }
          const instanceResp = await axios.get(
            `${API_BASE}/instance_dump/${runId}`
          );
          if (!reportData) {
            const reportResp = await axios.get(`${API_BASE}/report/${runId}`);
            reportData = reportResp?.data || null;
          }
          if (!cancelled) {
            setReportText((reportData && reportData.report) || "");
            setInstanceDump(instanceResp.data || null);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    loadReport();
    return () => {
      cancelled = true;
    };
  }, [showReport, librarySelected, runId, outputDir]);

  useEffect(() => {
    if (!status?.report_available || !runId || librarySelected) {
      return undefined;
    }
    let cancelled = false;
    const loadReport = async () => {
      try {
        const [reportResp, instanceResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        if (!cancelled) {
          setReportText(reportResp.data.report || "");
          setInstanceDump(instanceResp.data || null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    loadReport();
    return () => {
      cancelled = true;
    };
  }, [status?.report_available, runId, librarySelected, status?.report_mtime]);

  useEffect(() => {
    if (showLibrary || librarySelected || !runId || !status?.report_available) {
      return;
    }
    if (normalizeModeLabel(status?.mode || mode) !== "Storm") {
      return;
    }
    if (showReport) {
      return;
    }
    setShowReport(true);
  }, [showLibrary, librarySelected, runId, status?.report_available, status?.mode, mode, showReport]);

  useEffect(() => {
    if (!stormHistoryOpen) {
      return;
    }
    if (stormHistoryByExpert.length === 0) {
      if (stormHistoryActiveExpert) {
        setStormHistoryActiveExpert("");
      }
      return;
    }
    const expertExists = stormHistoryByExpert.some(
      (group) => group.expertName === stormHistoryActiveExpert
    );
    if (!expertExists) {
      setStormHistoryActiveExpert(stormHistoryByExpert[0].expertName);
    }
  }, [stormHistoryOpen, stormHistoryByExpert, stormHistoryActiveExpert]);

  useEffect(() => {
    if (!runId || librarySelected || showLibrary) {
      return undefined;
    }
    const hasConversation = (status?.conversation || []).length > 0;
    const hasModerator = Boolean(status?.moderator_prompt);
    if (!hasConversation && !hasModerator) {
      return undefined;
    }
    let cancelled = false;
    const loadSidebarContext = async () => {
      try {
        const [reportResp, instanceResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        if (cancelled) {
          return;
        }
        const reportValue = reportResp?.data?.report || "";
        if (reportValue) {
          setReportText(reportValue);
        }
        const instanceValue = instanceResp?.data || null;
        if (instanceValue && Object.keys(instanceValue).length > 0) {
          setInstanceDump(instanceValue);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    loadSidebarContext();
    return () => {
      cancelled = true;
    };
  }, [
    runId,
    librarySelected,
    showLibrary,
    status?.conversation?.length,
    status?.moderator_prompt,
    status?.report_mtime,
  ]);

  useEffect(() => {
    if (!runId || librarySelected || showLibrary) {
      return undefined;
    }
    const hasConversation = (status?.conversation || []).length > 0;
    const waitingForUser = status?.waiting_for_input && status?.pending_kind !== "topic";
    const hasModerator = Boolean(status?.moderator_prompt);
    if (!waitingForUser && !hasConversation && !hasModerator) {
      return undefined;
    }
    let cancelled = false;
    const loadDump = async () => {
      try {
        const resp = await axios.get(`${API_BASE}/instance_dump/${runId}`);
        if (!cancelled) {
          setInstanceDump(resp.data || null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    loadDump();
    return () => {
      cancelled = true;
    };
  }, [
    runId,
    librarySelected,
    showLibrary,
    status?.waiting_for_input,
    status?.pending_kind,
    status?.conversation?.length,
    status?.moderator_prompt,
  ]);


  useEffect(() => {
    if (shouldAskDecision && !pendingReportOpen) {
      setFeedbackChoice(null);
    }
  }, [shouldAskDecision, status?.conversation?.length, pendingReportOpen]);

  useEffect(() => {
    if (!waitingForUser) {
      if (!pendingReportOpen) {
        setFeedbackChoice(null);
      }
    }
  }, [waitingForUser, pendingReportOpen]);

  useEffect(() => {
    if (!continueLoading) {
      continueLoadingStartedAtRef.current = 0;
      return;
    }
    const transitionToPostTurnUpdate = () => {
      setContinueLoading(false);
      setContinueStartSignature("");
      setContinueStartTurnCount(null);
      continueLoadingStartedAtRef.current = 0;
      postTurnUpdatingStartedAtRef.current = Date.now();
      postTurnSyncStartedAtRef.current = Date.now();
      setPostTurnSyncPending(true);
      setPostTurnUpdating(true);
    };
    if (isTerminalRunStatus(status?.status)) {
      setContinueLoading(false);
      setContinueStartSignature("");
      setContinueStartTurnCount(null);
      continueLoadingStartedAtRef.current = 0;
      postTurnSyncStartedAtRef.current = 0;
      setPostTurnSyncPending(false);
      setPostTurnUpdating(false);
      return;
    }
    const currentTurnCount = (status?.conversation || []).length;
    const advancedByTurnCount =
      Number.isInteger(continueStartTurnCount)
      && currentTurnCount > continueStartTurnCount;
    const advancedBySignature =
      Boolean(continueStartSignature)
      && Boolean(conversationSignature)
      && conversationSignature !== continueStartSignature;
    if (advancedByTurnCount || advancedBySignature) {
      transitionToPostTurnUpdate();
      return;
    }
  }, [
    continueLoading,
    continueStartSignature,
    continueStartTurnCount,
    conversationSignature,
    waitingForUser,
    status?.conversation?.length,
    status?.status,
  ]);

  useEffect(() => {
    if (!postTurnUpdating) {
      postTurnUpdatingStartedAtRef.current = 0;
      return;
    }
    if (feedbackReportUpdating) {
      return;
    }
    if (isTerminalRunStatus(status?.status)) {
      setPostTurnUpdating(false);
      return;
    }
    const startedAt = postTurnUpdatingStartedAtRef.current || Date.now();
    const elapsedMs = Date.now() - startedAt;
    if (postTurnSyncPending) {
      return;
    }
    if (elapsedMs >= POST_TURN_UPDATING_MIN_MS) {
      setPostTurnUpdating(false);
      return;
    }
    const remainingMs = POST_TURN_UPDATING_MIN_MS - elapsedMs;
    const timer = setTimeout(() => {
      setPostTurnUpdating(false);
    }, remainingMs);
    return () => clearTimeout(timer);
  }, [postTurnUpdating, waitingForUser, status?.status, feedbackReportUpdating, postTurnSyncPending]);

  useEffect(() => {
    if (!turnTransitionMode) {
      return;
    }
    if (continueLoading || postTurnUpdating || postTurnSyncPending || feedbackReportUpdating) {
      return;
    }
    setTurnTransitionMode(null);
  }, [turnTransitionMode, continueLoading, postTurnUpdating, postTurnSyncPending, feedbackReportUpdating]);

  useEffect(() => {
    if (!postTurnSyncPending) {
      postTurnSyncInFlightRef.current = false;
      postTurnSyncStartedAtRef.current = 0;
      return;
    }
    if (!runId || librarySelected || showLibrary) {
      return;
    }
    if (isTerminalRunStatus(status?.status)) {
      setPostTurnSyncPending(false);
      setPostTurnUpdating(false);
      postTurnSyncStartedAtRef.current = 0;
      return;
    }
    if (!postTurnSyncStartedAtRef.current) {
      postTurnSyncStartedAtRef.current = Date.now();
    }
    const syncElapsedMs = Date.now() - postTurnSyncStartedAtRef.current;
    const currentReportMtime = Number(status?.report_mtime || 0);
    const currentDumpMtime = Number(status?.instance_dump_mtime || 0);
    const reportMtimeAdvanced =
      Number.isFinite(currentReportMtime) && currentReportMtime > postTurnReportMtimeBaseline;
    const dumpMtimeAdvanced =
      Number.isFinite(currentDumpMtime) && currentDumpMtime > postTurnDumpMtimeBaseline;
    const shouldAttemptSync =
      (reportMtimeAdvanced || dumpMtimeAdvanced)
      || syncElapsedMs >= POST_TURN_SYNC_MAX_WAIT_MS;
    if (postTurnSyncInFlightRef.current) {
      return;
    }
    if (!shouldAttemptSync) {
      const pollTimer = setTimeout(() => {
        setPostTurnSyncTick((prev) => prev + 1);
      }, 500);
      return () => clearTimeout(pollTimer);
    }
    let cancelled = false;
    let synced = false;
    postTurnSyncInFlightRef.current = true;
    const syncArtifacts = async () => {
      try {
        const [reportResp, instanceResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        if (cancelled) {
          return;
        }
        const nextReport = reportResp?.data?.report || "";
        const nextDump = instanceResp?.data || null;
        const nextReportSignature = buildArtifactSignature(nextReport);
        const nextDumpSignature = buildArtifactSignature(nextDump);
        const reportChanged = nextReportSignature !== postTurnReportBaselineRef.current;
        const dumpChanged = nextDumpSignature !== postTurnDumpBaselineRef.current;
        const changedAny = reportChanged || dumpChanged;
        const elapsedMs = Date.now() - (postTurnSyncStartedAtRef.current || Date.now());
        const waitStateReady = waitingForUser || status?.status !== "running";
        const forceComplete = waitStateReady && elapsedMs >= POST_TURN_SYNC_FORCE_COMPLETE_MS;
        const absoluteForceComplete = elapsedMs >= POST_TURN_SYNC_ABSOLUTE_MAX_MS;

        if (reportChanged) {
          setReportText(nextReport);
        }
        if (dumpChanged) {
          setInstanceDump(nextDump);
        }
        if (changedAny || forceComplete || absoluteForceComplete) {
          if (!reportChanged) {
            setReportText(nextReport);
          }
          if (!dumpChanged) {
            setInstanceDump(nextDump);
          }
          postTurnReportBaselineRef.current = nextReportSignature;
          postTurnDumpBaselineRef.current = nextDumpSignature;
          synced = true;
        } else {
          setTimeout(() => {
            setPostTurnSyncTick((prev) => prev + 1);
          }, 700);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err?.response?.data || err.message || String(err));
          const elapsedMs = Date.now() - (postTurnSyncStartedAtRef.current || Date.now());
          const waitStateReady = waitingForUser || status?.status !== "running";
          const absoluteForceComplete = elapsedMs >= POST_TURN_SYNC_ABSOLUTE_MAX_MS;
          if ((waitStateReady && elapsedMs >= POST_TURN_SYNC_FORCE_COMPLETE_MS) || absoluteForceComplete) {
            synced = true;
          } else {
            setTimeout(() => {
              setPostTurnSyncTick((prev) => prev + 1);
            }, 1000);
          }
        }
      } finally {
        postTurnSyncInFlightRef.current = false;
        if (!cancelled && synced) {
          setPostTurnSyncPending(false);
          postTurnSyncStartedAtRef.current = 0;
        }
      }
    };
    syncArtifacts();
    return () => {
      cancelled = true;
    };
  }, [
    postTurnSyncPending,
    runId,
    librarySelected,
    showLibrary,
    waitingForUser,
    status?.status,
    status?.report_mtime,
    status?.instance_dump_mtime,
    postTurnReportMtimeBaseline,
    postTurnDumpMtimeBaseline,
    postTurnSyncTick,
  ]);

  // Safety watchdog: force-clear all updating flags if isUpdatingPhase stays true for 60s+
  useEffect(() => {
    const active = postTurnUpdating || postTurnSyncPending || feedbackReportUpdating || retrieverSwitching;
    if (!active) {
      updatingPhaseStartedAtRef.current = 0;
      return;
    }
    if (!updatingPhaseStartedAtRef.current) {
      updatingPhaseStartedAtRef.current = Date.now();
    }
    const elapsed = Date.now() - updatingPhaseStartedAtRef.current;
    if (elapsed >= POST_TURN_SYNC_ABSOLUTE_MAX_MS) {
      setPostTurnUpdating(false);
      setPostTurnSyncPending(false);
      setFeedbackReportUpdating(false);
      setRetrieverSwitching(false);
      postTurnSyncStartedAtRef.current = 0;
      postTurnSyncInFlightRef.current = false;
      updatingPhaseStartedAtRef.current = 0;
      return;
    }
    const remaining = POST_TURN_SYNC_ABSOLUTE_MAX_MS - elapsed;
    const timer = setTimeout(() => {
      setPostTurnUpdating(false);
      setPostTurnSyncPending(false);
      setFeedbackReportUpdating(false);
      setRetrieverSwitching(false);
      postTurnSyncStartedAtRef.current = 0;
      postTurnSyncInFlightRef.current = false;
      updatingPhaseStartedAtRef.current = 0;
    }, remaining);
    return () => clearTimeout(timer);
  }, [postTurnUpdating, postTurnSyncPending, feedbackReportUpdating, retrieverSwitching]);

  useEffect(() => {
    if (!pendingSystemTurn || !status?.pending_role) {
      return;
    }
    setPendingSystemTurn((prev) => {
      if (!prev) {
        return prev;
      }
      if (prev.locked) {
        return prev;
      }
      if (lastConversationRole && status.pending_role.toLowerCase() === lastConversationRole.toLowerCase()) {
        return prev;
      }
      if (prev.pendingRole && status.pending_role !== prev.pendingRole) {
        return prev;
      }
      if (prev.role === status.pending_role) {
        return prev;
      }
      const steps = isExpertRole(status.pending_role)
        ? EXPERT_PROGRESS_STEPS
        : status.pending_role.toLowerCase().includes("moderator")
        ? MODERATOR_PROGRESS_STEPS
        : GKP_PROGRESS_STEPS;
      return { ...prev, role: status.pending_role, steps, index: 0 };
    });
  }, [status?.pending_role, pendingSystemTurn]);

  useEffect(() => {
    if (!awaitingPersona || pendingSystemTurn || status?.waiting_for_input) {
      return;
    }
    if (
      awaitingStartSignature
      && conversationSignature
      && conversationSignature !== awaitingStartSignature
    ) {
      return;
    }
    const pendingPromptRaw = status?.pending_prompt || "";
    const pendingRole = status?.pending_role || null;
    const expectedNext =
      awaitingExpectedRole || getExpectedNextRole(lastConversationRole, pendingPromptRaw, pendingRole);
    let role = null;
    if (expectedNext === "expert") {
      if (
        pendingRole
        && isExpertRole(pendingRole)
        && (!lastConversationRole || pendingRole.toLowerCase() !== lastConversationRole.toLowerCase())
      ) {
        role = pendingRole;
      } else {
        return;
      }
    } else if (pendingRole && isExpertRole(pendingRole)) {
      role = pendingRole;
    } else if (pendingPromptRaw.toLowerCase().startsWith("share guidance for expert")) {
      role = extractExpertName(pendingPromptRaw);
    } else if (
      !role
      && pendingPromptRaw.toLowerCase().startsWith("respond to the moderator")
      && expectedNext !== "expert"
    ) {
      role = "General Knowledge Provider";
    } else if (!role && (
      pendingPromptRaw.toLowerCase().includes("general knowledge provider")
      || pendingPromptRaw.toLowerCase().startsWith("share guidance for section")
      || pendingPromptRaw.toLowerCase().startsWith("provide feedback for section")
    )) {
      role = "General Knowledge Provider";
    }

    if (!role) {
      return;
    }
    if (role.toLowerCase() === "domain expert") {
      return;
    }
    if (expectedNext === "gkp" && role !== "General Knowledge Provider") {
      return;
    }
    if (expectedNext === "moderator" && role !== "Moderator") {
      return;
    }
    if (expectedNext === "expert" && !isExpertRole(role)) {
      return;
    }
    const pendingTurn = buildPendingTurn(role, conversationSignature, startupLogTail.length);
    if (!pendingTurn) {
      return;
    }
    setPendingSystemTurn(pendingTurn);
    setAwaitingPersona(false);
    setAwaitingStartSignature("");
    setAwaitingExpectedRole(null);
  }, [
    awaitingPersona,
    pendingSystemTurn,
    status?.waiting_for_input,
    status?.pending_role,
    status?.pending_prompt,
    lastConversationRole,
    conversationSignature,
    startupLogTail.length,
    awaitingStartSignature,
    awaitingExpectedRole,
  ]);

  useEffect(() => {
    if (!awaitingPersona || !awaitingStartSignature) {
      return;
    }
    if (conversationSignature && conversationSignature !== awaitingStartSignature) {
      setAwaitingPersona(false);
      setAwaitingStartSignature("");
      setAwaitingExpectedRole(null);
    }
  }, [awaitingPersona, awaitingStartSignature, conversationSignature]);

  useEffect(() => {
    if (!status?.active_section) {
      setActiveSection(null);
      return;
    }
    setActiveSection(status.active_section);
  }, [status?.active_section]);


  useEffect(() => {
    if (!pendingSystemTurn) {
      return;
    }
    const relevantLogs = startupLogTail.slice(pendingSystemTurn.logStartOffset || 0);
    const parsed = extractPersonaProgressFromLogs(
      pendingSystemTurn.role,
      pendingSystemTurn.steps || [],
      relevantLogs
    );
    setPendingSystemTurn((prev) => {
      if (!prev || prev.id !== pendingSystemTurn.id) {
        return prev;
      }
      const nextIndex = Math.max(prev.index || 0, parsed.index || 0);
      const nextDetails = parsed.detailsByStep || {};
      const prevSerialized = JSON.stringify(prev.detailsByStep || {});
      const nextSerialized = JSON.stringify(nextDetails);
      if (nextIndex === prev.index && prevSerialized === nextSerialized) {
        return prev;
      }
      return { ...prev, index: nextIndex, detailsByStep: nextDetails };
    });
  }, [pendingSystemTurn?.id, pendingSystemTurn?.role, startupLogTail]);

  useEffect(() => {
    if (!pendingSystemTurn) {
      return;
    }
    if (isTerminalRunStatus(status?.status)) {
      setPendingSystemTurn(null);
      return;
    }
    if (!conversationSignature) {
      return;
    }
    // Exact match with the anticipated/echoed signature: keep the placeholder.
    if (conversationSignature === pendingSystemTurn.startSignature) {
      return;
    }
    const startSig = pendingSystemTurn.startSignature || "";
    const placeholderRole = (pendingSystemTurn.role || "").toLowerCase();
    // Pre-echo window: we created the placeholder anticipating a "You:<text>"
    // signature, but the backend hasn't echoed the user turn yet, so the
    // current conversationSignature is still the previous persona's. Hold the
    // placeholder until either (a) the echo lands, (b) a real next persona
    // turn appears, or (c) a different "You:" turn appears.
    if (startSig.startsWith("You:") && !conversationSignature.startsWith("You:")) {
      // The next *real* persona turn has arrived if convSig differs from the
      // signature captured at click time (previousSignature). This works
      // regardless of whether the placeholder role is a real expert name or
      // the "Domain Expert" fallback, because role-name matching is unreliable
      // when the next expert's name is not yet known to the frontend.
      const previousSig = pendingSystemTurn.previousSignature || "";
      if (conversationSignature !== previousSig) {
        setPendingSystemTurn(null);
      }
      return;
    }
    // A different "You:" turn arrived (user sent something else): stale.
    if (
      conversationSignature.startsWith("You:") &&
      conversationSignature !== startSig
    ) {
      setPendingSystemTurn(null);
      return;
    }
    // The real next persona turn matching the placeholder has arrived.
    if (
      placeholderRole &&
      conversationSignature.toLowerCase().startsWith(placeholderRole + ":")
    ) {
      setPendingSystemTurn(null);
      return;
    }
    // Any other persona turn that isn't the echo and isn't our placeholder
    // role — treat as advancement and clear.
    if (!conversationSignature.startsWith("You:")) {
      setPendingSystemTurn(null);
    }
  }, [conversationSignature, status?.status, pendingSystemTurn]);

  const headings = useMemo(() => buildHeadingMap(reportText || ""), [reportText]);
  const headingMap = useMemo(() => {
    const map = {};
    headings.forEach((heading) => {
      if (!map[heading.id]) {
        map[heading.id] = heading.id;
      }
    });
    return map;
  }, [headings]);
  const titleMap = useMemo(() => {
    const map = {};
    headings.forEach((heading) => {
      const key = heading.title.toLowerCase();
      if (!map[key]) {
        map[key] = heading.id;
      }
    });
    return map;
  }, [headings]);
  const activeSectionId = useMemo(() => {
    if (!activeSection) {
      return null;
    }
    const slug = slugifyHeading(activeSection);
    return headingMap[slug] || titleMap[activeSection.toLowerCase()] || null;
  }, [activeSection, headingMap, titleMap]);
  const mindMapLines = useMemo(() => {
    const knowledgeBase = instanceDump?.knowledge_base || {};
    if (knowledgeBase.tree) {
      return buildMindMapLines(knowledgeBase.tree, headingMap, titleMap);
    }
    if (!headings.length) {
      return [];
    }
    return headings.map((heading) => ({
      name: heading.title,
      depth: Math.max(0, Number(heading.level || 1) - 1),
      headingId: heading.id,
    }));
  }, [instanceDump, headingMap, titleMap, headings]);
  const hasMindMapRootNode = useMemo(
    () => mindMapLines.some((item) => String(item?.name || "").toLowerCase() === "root"),
    [mindMapLines]
  );
  const reportSectionParagraphMap = useMemo(
    () => buildReportSectionParagraphMap(reportText || ""),
    [reportText]
  );
  const mindMapSectionParagraphMap = useMemo(
    () => buildMindMapSectionParagraphMap(instanceDump),
    [instanceDump]
  );

  useEffect(() => {
    if (status?.active_section) {
      return;
    }
    if (!moderatorPrompt || mindMapLines.length === 0) {
      return;
    }
    setActiveSection(mindMapLines[0].name);
  }, [status?.active_section, moderatorPrompt, mindMapLines]);
  const activeMindMapIndices = useMemo(() => {
    if (!activeSection) {
      return new Set();
    }
    const indices = new Set();
    const target = activeSection.toLowerCase();
    const matches = [];
    mindMapLines.forEach((item, index) => {
      if (item.name.toLowerCase() === target) {
        matches.push(index);
      }
      if (activeSectionId && item.headingId === activeSectionId) {
        matches.push(index);
      }
    });
    matches.forEach((startIndex) => {
      const startDepth = mindMapLines[startIndex]?.depth ?? 0;
      indices.add(startIndex);
      for (let i = startIndex + 1; i < mindMapLines.length; i += 1) {
        if (mindMapLines[i].depth <= startDepth) {
          break;
        }
        indices.add(i);
      }
    });
    return indices;
  }, [activeSection, activeSectionId, mindMapLines]);
  const citationMap = useMemo(
    () => buildCitationMap(instanceDump, reportText || "", retriever, startupLogTail),
    [instanceDump, reportText, retriever, startupLogTail]
  );
  const references = useMemo(
    () => collectReferences(instanceDump, reportText || "", retriever, startupLogTail),
    [instanceDump, reportText, retriever, startupLogTail]
  );
  const hasBootstrapReport = Boolean((reportText || "").trim());
  const isInitialContextReady =
    mindMapLines.length > 0 && (references.length > 0 || hasBootstrapReport);
  const waitingForInitialContext = isInitialModeratorTurn && !isInitialContextReady;

  useEffect(() => {
    if (!runId || !waitingForInitialContext || librarySelected || showLibrary) {
      return undefined;
    }
    let cancelled = false;
    const refreshContext = async () => {
      try {
        const [reportResp, instanceResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        if (cancelled) {
          return;
        }
        const reportValue = reportResp?.data?.report || "";
        if (reportValue) {
          setReportText(reportValue);
        }
        setInstanceDump(instanceResp?.data || null);
      } catch (err) {
        if (!cancelled && status?.status !== "running") {
          setError(err?.response?.data || err.message || String(err));
        }
      }
    };
    refreshContext();
    const id = setInterval(refreshContext, 1200);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [runId, waitingForInitialContext, librarySelected, showLibrary, status?.status]);





  const reportHtml = useMemo(
    () => renderReportHtml(reportText || "", headings, citationMap),
    [reportText, headings, citationMap]
  );

  const handleProceed = () => {
    const topic = topicInput.trim();
    if (!topic && topics.length === 0) {
      setError("Please enter a topic before proceeding.");
      return;
    }
    if (topic) {
      setTopics((prev) => [...prev, topic]);
    }
    setTopicInput("");
    setShowPurpose(true);
    setError(null);
    setUserTurns([]);
  };

  const handleStart = async () => {
    setError(null);
    // Writing purpose is optional and language-agnostic. We do not apply a
    // word-count gate (which incorrectly penalizes languages without spaces,
    // e.g. Chinese/Japanese/Korean). Any non-empty purpose is accepted here;
    // the backend performs a language-agnostic safety/sanity screen at run-start.
    const purposeText = writingPurpose.trim();
    const topic = topicInput.trim() || latestTopic;
    if (!topic) {
      setError("Please enter a topic before starting.");
      return;
    }
    const nextTopics = topicInput.trim() ? [...topics, topicInput.trim()] : topics;
    if (nextTopics.length !== topics.length) {
      setTopics(nextTopics);
    }
    personaColorByRoleRef.current = {};
    setPersonaActions({});
    startupLogNextRef.current = 0;
    setStartupLogTail([]);
    setStartupActivityExpanded(true);
    setShowPurpose(false);
    setInputsLocked(true);
    setShowReport(false);
    setReportText("");
    setInstanceDump(null);
    setUserTurns([]);
    setQueuedFeedback([]);
    setPendingReportOpen(false);
    setPendingReportRequestedAt(null);
    setPendingReportSnapshot("");
    setAwaitingPersona(false);
    setAwaitingStartSignature("");
    setAwaitingExpectedRole(null);
    setContinueLoading(false);
    setContinueStartSignature("");
    setContinueStartTurnCount(null);
    setPostTurnReportMtimeBaseline(0);
    setPostTurnDumpMtimeBaseline(0);
    setPostTurnSyncPending(false);
    setPostTurnUpdating(false);
    setFeedbackReportUpdating(false);
    setRetrieverSwitching(false);
    setTurnTransitionMode(null);
    postTurnReportBaselineRef.current = "";
    postTurnDumpBaselineRef.current = "";
    setActivityExpandedByTurn({});
    try {
      const resp = await axios.post(`${API_BASE}/run`, {
        topic,
        retriever,
        output_dir: outputDir,
        mode,
        style_id: styleId,
        writing_purpose: purposeText,
      });
      setRunId(resp.data.run_id);
      setStatus(null);
      setLibrarySelected(null);
      pushToast("Writing purpose submitted", "success");
      lastPersonaNoticeSignatureRef.current = "";
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
      setInputsLocked(false);
    }
  };

  const beginPendingSystemTurn = (inputText) => {
    const intent = getFeedbackIntent(inputText);
    const pendingPromptRaw = status?.pending_prompt || "";
    const pendingPrompt = pendingPromptRaw.toLowerCase();
    let roleHint = null;
    const pendingRole = status?.pending_role || null;
    const pendingRoleIsExpert = pendingRole
      && isExpertRole(pendingRole)
      && (!lastConversationRole || pendingRole.toLowerCase() !== lastConversationRole.toLowerCase());
    if (pendingRoleIsExpert) {
      roleHint = pendingRole;
    }
    if (pendingPromptRaw) {
      if (pendingPrompt.startsWith("share guidance for expert")) {
        roleHint = extractExpertName(pendingPromptRaw);
      } else if (
        pendingPrompt.includes("general knowledge provider")
        || pendingPrompt.startsWith("share guidance for section")
        || pendingPrompt.startsWith("provide feedback for section")
      ) {
        roleHint = "General Knowledge Provider";
      } else if (pendingPrompt.startsWith("respond to the moderator")) {
        roleHint = "General Knowledge Provider";
      }
    }
    if (!roleHint) {
      roleHint = pendingRole;
    }
    if (roleHint && lastConversationRole && roleHint.toLowerCase() === lastConversationRole.toLowerCase()) {
      roleHint = null;
    }
    if (roleHint && roleHint.toLowerCase() === "domain expert") {
      roleHint = null;
    }
    const expectedRole = roleHint || (lastConversationIsModerator
      ? "General Knowledge Provider"
      : intent !== "feedback"
      ? "General Knowledge Provider"
      : "General Knowledge Provider");
    const pendingTurn = buildPendingTurn(expectedRole, conversationSignature, startupLogTail.length);
    if (pendingTurn) {
      setPendingSystemTurn(pendingTurn);
    }
  };

  const handleSendFeedback = async (event) => {
    event.preventDefault();
    const feedbackText = feedbackInput.trim();
    if (!feedbackText || !runId || !waitingForUser || !status?.waiting_for_input) {
      return;
    }
    if (waitingForInitialContext) {
      pushToast("Please wait while Mind map sections and references finish loading.", "info", 2200);
      return;
    }

    const baseCount =
      (status?.conversation || []).length > 0
        ? status.conversation.length
        : moderatorPrompt
        ? 1
        : 0;
    setError(null);

    // Show user feedback card immediately
    setUserTurns((prev) => [
      ...prev,
      {
        id: `${Date.now()}-${prev.length}`,
        text: feedbackText,
        afterIndex: baseCount,
      },
    ]);
    setFeedbackInput("");

    // Combine any previously queued feedback with the current message
    const allFeedback = [...queuedFeedback, feedbackText].join("\n").trim();
    const textToSend = allFeedback || feedbackText;

    // Snapshot baselines for post-turn sync
    let baselineReport = reportText || "";
    let baselineDump = instanceDump;
    if ((!baselineReport.trim() || !baselineDump) && runId) {
      try {
        const [baselineReportResp, baselineDumpResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        baselineReport = baselineReportResp?.data?.report || baselineReport;
        baselineDump = baselineDumpResp?.data || baselineDump;
        if (!reportText && baselineReport) {
          setReportText(baselineReport);
        }
        if (!instanceDump && baselineDump) {
          setInstanceDump(baselineDump);
        }
      } catch {
        // Continue with local snapshots if baseline refresh fails.
      }
    }

    // Set up loading/transition state (same as handleContinueConversation)
    setFeedbackChoice("continue");
    setTurnTransitionMode("continue");
    setPostTurnReportMtimeBaseline(Number(status?.report_mtime || 0));
    setPostTurnDumpMtimeBaseline(Number(status?.instance_dump_mtime || 0));
    setPostTurnSyncPending(false);
    setPostTurnUpdating(false);
    setFeedbackReportUpdating(false);
    setContinueStartSignature(conversationSignature);
    setContinueStartTurnCount((status?.conversation || []).length);
    setContinueLoading(true);
    continueLoadingStartedAtRef.current = Date.now();
    postTurnReportBaselineRef.current = buildArtifactSignature(baselineReport);
    postTurnDumpBaselineRef.current = buildArtifactSignature(baselineDump);

    // Determine and set pending system turn
    setPendingSystemTurn(null);
    const startSignature = conversationSignature;
    // The backend will echo the user's input as a "You": <text> turn into
    // status.conversation within ~1s of POST /input. That changes
    // conversationSignature, which would normally trigger the clearing
    // effect (~line 4500) and wipe a placeholder created with the pre-echo
    // signature. Anticipate the post-echo signature so the placeholder is
    // not dropped on the echo.
    const anticipatedSignature = `You:${textToSend}`;
    const previousSignatureAtSend = conversationSignature;
    let expectedNext = getExpectedNextRole(
      lastConversationRole,
      status?.pending_prompt || "",
      status?.pending_role || null
    );
    if (lastConversationIsModerator) {
      expectedNext = "gkp";
    } else if (lastConversationIsGkp) {
      expectedNext = "expert";
    }
    let nextRole = null;
    if (expectedNext === "moderator") {
      nextRole = "Moderator";
    } else if (expectedNext === "gkp") {
      nextRole = "General Knowledge Provider";
    } else if (expectedNext === "expert") {
      const pendingRole = status?.pending_role || null;
      const pendingPromptRaw = status?.pending_prompt || "";
      if (
        pendingRole
        && isExpertRole(pendingRole)
        && (!lastConversationRole || pendingRole.toLowerCase() !== lastConversationRole.toLowerCase())
      ) {
        nextRole = pendingRole;
      } else {
        const expertFromPrompt = extractExpertName(pendingPromptRaw);
        if (
          expertFromPrompt
          && (!lastConversationRole || expertFromPrompt.toLowerCase() !== lastConversationRole.toLowerCase())
        ) {
          nextRole = expertFromPrompt;
        }
      }
      // When the next expert name is not yet known (pendingRole still equals
      // the expert that just received feedback), build a generic expert
      // placeholder so the progress card renders immediately. The role-swap
      // effect (~line 4349) will replace "Domain Expert" with the real next
      // expert as soon as the backend emits the next PENDING_ROLE: <name>.
      if (!nextRole) {
        nextRole = "Domain Expert";
      }
    }
    const pendingTurn = buildPendingTurn(
      nextRole,
      anticipatedSignature,
      startupLogTail.length,
      previousSignatureAtSend
    );
    if (pendingTurn) {
      setPendingSystemTurn(pendingTurn);
    }
    // Always seed the awaiting-persona watcher with the anticipated signature
    // so that, even if the placeholder is cleared by an unexpected signature
    // change, the watcher (~line 4406) rebuilds it from the next backend
    // pending_role.
    setAwaitingStartSignature(anticipatedSignature);
    setAwaitingExpectedRole(expectedNext);
    setAwaitingPersona(true);

    // Send feedback to backend
    try {
      await axios.post(`${API_BASE}/input/${runId}`, { text: textToSend });
      setQueuedFeedback([]);
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
      setPendingSystemTurn(null);
      setAwaitingPersona(false);
      setAwaitingStartSignature("");
      setAwaitingExpectedRole(null);
      setContinueLoading(false);
      setContinueStartSignature("");
      setContinueStartTurnCount(null);
      continueLoadingStartedAtRef.current = 0;
      setPostTurnReportMtimeBaseline(0);
      setPostTurnDumpMtimeBaseline(0);
      setPostTurnSyncPending(false);
      setPostTurnUpdating(false);
      setFeedbackReportUpdating(false);
      setRetrieverSwitching(false);
      setTurnTransitionMode(null);
      postTurnReportBaselineRef.current = "";
      postTurnDumpBaselineRef.current = "";
    }
  };

  const handleContinueFeedback = () => {
    setPendingReportOpen(false);
    setFeedbackChoice("feedback");
  };

  const handleContinueConversation = async () => {
    if (!runId || !status?.waiting_for_input) {
      return;
    }
    if (waitingForInitialContext) {
      pushToast("Please wait while Mind map sections and references finish loading.", "info", 2200);
      return;
    }
    let baselineReport = reportText || "";
    let baselineDump = instanceDump;
    if ((!baselineReport.trim() || !baselineDump) && runId) {
      try {
        const [baselineReportResp, baselineDumpResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        baselineReport = baselineReportResp?.data?.report || baselineReport;
        baselineDump = baselineDumpResp?.data || baselineDump;
        if (!reportText && baselineReport) {
          setReportText(baselineReport);
        }
        if (!instanceDump && baselineDump) {
          setInstanceDump(baselineDump);
        }
      } catch {
        // Continue with local snapshots if baseline refresh fails.
      }
    }
    setError(null);
    setFeedbackChoice("continue");
    setTurnTransitionMode("continue");
    setPostTurnReportMtimeBaseline(Number(status?.report_mtime || 0));
    setPostTurnDumpMtimeBaseline(Number(status?.instance_dump_mtime || 0));
    setPostTurnSyncPending(false);
    setPostTurnUpdating(false);
    setFeedbackReportUpdating(false);
    setContinueStartSignature(conversationSignature);
    setContinueStartTurnCount((status?.conversation || []).length);
    setContinueLoading(true);
    continueLoadingStartedAtRef.current = Date.now();
    postTurnReportBaselineRef.current = buildArtifactSignature(baselineReport);
    postTurnDumpBaselineRef.current = buildArtifactSignature(baselineDump);
    // Explicit control: when the user clicks Continue with no queued feedback,
    // send an explicit { action: "continue" } instead of a magic word. This
    // keeps control out of the conversation content channel so it can never be
    // mistaken for a research question (fully language-agnostic). Queued
    // free-text feedback is still sent as real feedback.
    const combinedFeedback = queuedFeedback.join("\n").trim();
    const continuePayload = combinedFeedback
      ? { text: combinedFeedback }
      : { action: "continue" };
    setPendingSystemTurn(null);
    const startSignature = conversationSignature;
    let expectedNext = getExpectedNextRole(
      lastConversationRole,
      status?.pending_prompt || "",
      status?.pending_role || null
    );
    if (lastConversationIsModerator) {
      expectedNext = "gkp";
    } else if (lastConversationIsGkp) {
      expectedNext = "expert";
    }
    let nextRole = null;
    if (expectedNext === "moderator") {
      nextRole = "Moderator";
    } else if (expectedNext === "gkp") {
      nextRole = "General Knowledge Provider";
    } else if (expectedNext === "expert") {
      const pendingRole = status?.pending_role || null;
      const pendingPromptRaw = status?.pending_prompt || "";
      if (
        pendingRole
        && isExpertRole(pendingRole)
        && (!lastConversationRole || pendingRole.toLowerCase() !== lastConversationRole.toLowerCase())
      ) {
        nextRole = pendingRole;
      } else {
        const expertFromPrompt = extractExpertName(pendingPromptRaw);
        if (
          expertFromPrompt
          && (!lastConversationRole || expertFromPrompt.toLowerCase() !== lastConversationRole.toLowerCase())
        ) {
          nextRole = expertFromPrompt;
        }
      }
    }
    const pendingTurn = buildPendingTurn(
      nextRole,
      conversationSignature,
      startupLogTail.length,
      conversationSignature
    );
    if (pendingTurn) {
      setPendingSystemTurn(pendingTurn);
      setAwaitingPersona(false);
      setAwaitingStartSignature("");
      setAwaitingExpectedRole(null);
    } else {
      setAwaitingStartSignature(startSignature);
      setAwaitingExpectedRole(expectedNext);
      setAwaitingPersona(true);
    }
    try {
      await axios.post(`${API_BASE}/input/${runId}`, continuePayload);
      setQueuedFeedback([]);
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
      setPendingSystemTurn(null);
      setAwaitingPersona(false);
      setAwaitingStartSignature("");
      setAwaitingExpectedRole(null);
      setContinueLoading(false);
      setContinueStartSignature("");
      setContinueStartTurnCount(null);
      continueLoadingStartedAtRef.current = 0;
      setPostTurnReportMtimeBaseline(0);
      setPostTurnDumpMtimeBaseline(0);
      setPostTurnSyncPending(false);
      setPostTurnUpdating(false);
      setFeedbackReportUpdating(false);
      setRetrieverSwitching(false);
      setTurnTransitionMode(null);
      postTurnReportBaselineRef.current = "";
      postTurnDumpBaselineRef.current = "";
    }
  };

  const handleRetrieverChange = useCallback(
    async (nextRetriever) => {
      const nextValue = String(nextRetriever || "").trim();
      if (!nextValue || nextValue === retriever) {
        return;
      }

      const hasActiveRun =
        Boolean(runId)
        && !showLibrary
        && !librarySelected
        && status
        && !isTerminalRunStatus(status?.status);

      if (!hasActiveRun) {
        setRetriever(nextValue);
        return;
      }

      if (retrieverSwitching) {
        return;
      }

      if (
        !status?.waiting_for_input
        || status?.pending_kind === "topic"
        || continueLoading
        || postTurnUpdating
        || postTurnSyncPending
        || feedbackReportUpdating
      ) {
        pushToast(
          "You can switch retriever only when the system is paused and waiting for your next input.",
          "info",
          2600
        );
        return;
      }

      try {
        setRetrieverSwitching(true);
        setError(null);
        await axios.post(`${API_BASE}/retriever/${runId}/switch`, { retriever: nextValue });
        setRetriever(nextValue);
        setPendingSystemTurn(null);
        setAwaitingPersona(false);
        setAwaitingStartSignature("");
        setAwaitingExpectedRole(null);
        setContinueLoading(false);
        setContinueStartSignature("");
        setContinueStartTurnCount(null);
        continueLoadingStartedAtRef.current = 0;
        setPostTurnSyncPending(false);
        setPostTurnUpdating(false);
        setFeedbackReportUpdating(false);
        setTurnTransitionMode(null);
        postTurnSyncStartedAtRef.current = 0;
        postTurnReportBaselineRef.current = "";
        postTurnDumpBaselineRef.current = "";
        const retrieverLabel = RETRIEVER_OPTIONS.find((option) => option.value === nextValue)?.label || nextValue;
        pushToast(`Retriever switched to ${retrieverLabel}.`, "success", 2300);
      } catch (err) {
        setError(err?.response?.data || err.message || String(err));
      } finally {
        setRetrieverSwitching(false);
      }
    },
    [
      retriever,
      runId,
      showLibrary,
      librarySelected,
      status,
      retrieverSwitching,
      continueLoading,
      postTurnUpdating,
      postTurnSyncPending,
      feedbackReportUpdating,
      pushToast,
    ]
  );

  const handleProceedWithoutFeedback = async () => {
    if (!runId || !status?.waiting_for_input) {
      return;
    }
    setError(null);
    setFeedbackChoice("proceed");
    setPendingReportOpen(true);
    setPendingReportSnapshot(reportText || "");
    setReportText("");
    setInstanceDump(null);
    try {
      setPendingReportRequestedAt(Number(status?.report_mtime || 0));
      // Explicit control action (not a magic word) so report generation is
      // triggered without ever placing "report" into the conversation content
      // channel. Language-agnostic.
      const resp = await axios.post(`${API_BASE}/input/${runId}`, { action: "report" });
      setQueuedFeedback([]);
      if (resp?.data?.inactive) {
        const [reportResp, instanceResp] = await Promise.all([
          axios.get(`${API_BASE}/report/${runId}`),
          axios.get(`${API_BASE}/instance_dump/${runId}`),
        ]);
        setReportText(reportResp?.data?.report || "");
        setInstanceDump(instanceResp?.data || null);
        setPendingReportOpen(false);
        setPendingReportRequestedAt(null);
        setPendingReportSnapshot("");
      }
    } catch (err) {
      const detail = err?.response?.data?.detail;
      if (typeof detail === "string" && detail.toLowerCase().includes("run is not active")) {
        try {
          const [reportResp, instanceResp] = await Promise.all([
            axios.get(`${API_BASE}/report/${runId}`),
            axios.get(`${API_BASE}/instance_dump/${runId}`),
          ]);
          setReportText(reportResp?.data?.report || "");
          setInstanceDump(instanceResp?.data || null);
          setPendingReportOpen(false);
          setPendingReportRequestedAt(null);
          setPendingReportSnapshot("");
          return;
        } catch (loadErr) {
          setError(loadErr?.response?.data || loadErr.message || String(loadErr));
          return;
        }
      }
      setError(err?.response?.data || err.message || String(err));
      setPendingReportOpen(false);
      setPendingReportRequestedAt(null);
      setPendingReportSnapshot("");
    }
  };

  const handleShowConversation = () => {
    setShowReport(false);
    setPendingReportOpen(false);
    setPendingReportRequestedAt(null);
    setPendingReportSnapshot("");
    setFeedbackChoice(null);
  };

  const handleShowReport = async () => {
    setShowReport(true);
    setPendingReportOpen(false);
    setPendingReportRequestedAt(null);
    setPendingReportSnapshot("");
    if (librarySelected || !runId) {
      return;
    }
    try {
      const [reportResp, instanceResp] = await Promise.all([
        axios.get(`${API_BASE}/report/${runId}`),
        axios.get(`${API_BASE}/instance_dump/${runId}`),
      ]);
      setReportText(reportResp?.data?.report || "");
      setInstanceDump(instanceResp?.data || null);
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
    }
  };

  const executeNewSession = async () => {
    setError(null);
    try {
      if (runId) {
        if (status?.status === "running") {
          await axios.post(`${API_BASE}/stop/${runId}`);
        }
        // Save conversation and finalize meta.json in the per-run library folder.
        try {
          await axios.post(`${API_BASE}/archive`, {
            output_dir: outputDir,
            run_id: runId,
          });
        } catch {
          // Non-critical: files are already in the library folder from the run.
        }
      }
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
    }
    setRunId(null);
    setStatus(null);
    setTopics([]);
    setTopicInput("");
    setShowPurpose(false);
    setWritingPurpose("");
    setInputsLocked(false);
    setShowLibrary(false);
    setShowReport(false);
    setReportText("");
    setInstanceDump(null);
    setLibrarySelected(null);
    setRenameTarget(null);
    setDeleteTarget(null);
    setFeedbackInput("");
    setFeedbackChoice(null);
    setPendingReportOpen(false);
    setPendingReportRequestedAt(null);
    setPendingReportSnapshot("");
    setUserTurns([]);
    setQueuedFeedback([]);
    startupLogNextRef.current = 0;
    setStartupLogTail([]);
    setStartupActivityExpanded(true);
    setPendingSystemTurn(null);
    setAwaitingPersona(false);
    setAwaitingStartSignature("");
    setAwaitingExpectedRole(null);
    setContinueLoading(false);
    setContinueStartSignature("");
    setContinueStartTurnCount(null);
    setPostTurnReportMtimeBaseline(0);
    setPostTurnDumpMtimeBaseline(0);
    setPostTurnSyncPending(false);
    setPostTurnUpdating(false);
    setFeedbackReportUpdating(false);
    setRetrieverSwitching(false);
    setTurnTransitionMode(null);
    setActivityExpandedByTurn({});
    setToasts([]);
    lastPersonaNoticeSignatureRef.current = "";
    personaColorByRoleRef.current = {};
    setPersonaActions({});
    setPdfExportingItemId(null);
    setMode("Storm");
    setStormHistoryOpen(false);
    setStormHistoryItems([]);
    setStormHistoryActiveExpert("");
    setStormHistoryLoading(false);
    setStormHistoryError(null);
  };

  const requestNewSession = async () => {
    if (hasActiveLiveRun) {
      setConfirmDialog({
        open: true,
        actionType: "new_session",
        payload: null,
      });
      return;
    }
    await executeNewSession();
  };

  const handleConfirmDialogCancel = () => {
    if (confirmActionLoading) {
      return;
    }
    setConfirmDialog({
      open: false,
      actionType: null,
      payload: null,
    });
  };

  const handleConfirmDialogConfirm = async () => {
    if (!confirmDialog?.actionType) {
      return;
    }
    setConfirmActionLoading(true);
    try {
      const { actionType, payload } = confirmDialog;
      setConfirmDialog({
        open: false,
        actionType: null,
        payload: null,
      });
      if (actionType === "new_session") {
        await executeNewSession();
        return;
      }
      if (actionType === "open_library" && payload) {
        await executeLibraryOpen(payload);
      }
    } finally {
      setConfirmActionLoading(false);
    }
  };

  const executeLibraryOpen = async (item) => {
    if (!item?.id) {
      return;
    }
    const itemMode = normalizeModeLabel(item.mode);
    setError(null);
    setStormHistoryOpen(false);
    setStormHistoryItems([]);
    setStormHistoryLoading(false);
    setStormHistoryError(null);
    try {
      if (runId && status?.status === "running") {
        await axios.post(`${API_BASE}/stop/${runId}`);
      }

      if (itemMode === "Storm") {
        const [reportResp, instanceResp] = await Promise.all([
          axios.get(`${API_BASE}/library/${item.id}/report`, {
            params: { output_dir: outputDir },
          }),
          axios.get(`${API_BASE}/library/${item.id}/instance_dump`, {
            params: { output_dir: outputDir },
          }),
        ]);
        setRunId(null);
        setStatus(null);
        setMode("Storm");
        setShowLibrary(false);
        setLibrarySelected(item.id);
        setInputsLocked(true);
        setShowPurpose(false);
        setTopics([item.topic || ""]);
        setTopicInput("");
        setShowReport(true);
        setReportText(reportResp?.data?.report || "");
        setInstanceDump(instanceResp?.data || null);
        setUserTurns([]);
        setQueuedFeedback([]);
        setFeedbackInput("");
        setFeedbackChoice(null);
        setPendingReportOpen(false);
        setPendingReportRequestedAt(null);
        setPendingReportSnapshot("");
        startupLogNextRef.current = 0;
        setStartupLogTail([]);
        setStartupActivityExpanded(true);
        setPendingSystemTurn(null);
        setAwaitingPersona(false);
        setAwaitingStartSignature("");
        setAwaitingExpectedRole(null);
        setContinueLoading(false);
        setContinueStartSignature("");
        setContinueStartTurnCount(null);
        setPostTurnReportMtimeBaseline(0);
        setPostTurnDumpMtimeBaseline(0);
        setPostTurnSyncPending(false);
        setPostTurnUpdating(false);
        setFeedbackReportUpdating(false);
        setRetrieverSwitching(false);
        setTurnTransitionMode(null);
        postTurnReportBaselineRef.current = "";
        postTurnDumpBaselineRef.current = "";
        setActivityExpandedByTurn({});
        personaColorByRoleRef.current = {};
        setPersonaActions({});
        pushToast("Storm article opened", "success", 2200);
        return;
      }

      const resp = await axios.post(
        `${API_BASE}/library/${item.id}/open_session`,
        null,
        {
          params: {
            output_dir: outputDir,
            retriever,
          },
        }
      );
      const resumedRunId = resp?.data?.run_id;
      if (!resumedRunId) {
        throw new Error("Unable to resume this saved session.");
      }
      const [statusResp, dumpResp] = await Promise.all([
        axios.get(`${API_BASE}/status/${resumedRunId}`),
        axios.get(`${API_BASE}/instance_dump/${resumedRunId}`),
      ]);
      const resumedSignature = getConversationSignature(statusResp?.data?.conversation || []);
      // Opening an existing library session should not trigger a "new persona" toast.
      lastPersonaNoticeSignatureRef.current = resumedSignature;
      setRunId(resumedRunId);
      setStatus(statusResp?.data || null);
      setMode(normalizeModeLabel(statusResp?.data?.mode || itemMode));
      if (statusResp?.data?.effective_retriever) {
        setRetriever(statusResp.data.effective_retriever);
      }
      setShowLibrary(false);
      setLibrarySelected(null);
      setInputsLocked(true);
      setShowPurpose(false);
      if (resp?.data?.topic) {
        setTopics([resp.data.topic]);
        setTopicInput("");
      }
      setShowReport(false);
      setReportText("");
      setInstanceDump(dumpResp?.data || null);
      setUserTurns([]);
      setQueuedFeedback([]);
      setFeedbackInput("");
      setFeedbackChoice(null);
      setPendingReportOpen(false);
      setPendingReportRequestedAt(null);
      setPendingReportSnapshot("");
      startupLogNextRef.current = 0;
      setStartupLogTail([]);
      setStartupActivityExpanded(true);
      setPendingSystemTurn(null);
      setAwaitingPersona(false);
      setAwaitingStartSignature("");
      setAwaitingExpectedRole(null);
      setContinueLoading(false);
      setContinueStartSignature("");
      setContinueStartTurnCount(null);
      setPostTurnReportMtimeBaseline(0);
      setPostTurnDumpMtimeBaseline(0);
      setPostTurnSyncPending(false);
      setPostTurnUpdating(false);
      setFeedbackReportUpdating(false);
      setRetrieverSwitching(false);
      setTurnTransitionMode(null);
      postTurnReportBaselineRef.current = "";
      postTurnDumpBaselineRef.current = "";
      setActivityExpandedByTurn({});
      personaColorByRoleRef.current = {};
      setPersonaActions({});
      pushToast("Saved session reopened", "success", 2200);
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
    }
  };

  const handleLibraryOpen = async (item) => {
    if (!item?.id) {
      return;
    }
    if (hasActiveLiveRun) {
      setConfirmDialog({
        open: true,
        actionType: "open_library",
        payload: item,
      });
      return;
    }
    await executeLibraryOpen(item);
  };

  const handleOpenStormHistory = useCallback(async () => {
    if (activeArticleMode !== "Storm") {
      return;
    }
    if (!librarySelected && !runId) {
      return;
    }
    setStormHistoryLoading(true);
    setStormHistoryError(null);
    setStormHistoryActiveExpert("");
    try {
      const resp = librarySelected
        ? await axios.get(`${API_BASE}/library/${librarySelected}/storm_history`, {
            params: { output_dir: outputDir },
          })
        : await axios.get(`${API_BASE}/storm_history/${runId}`);
      setStormHistoryItems(Array.isArray(resp?.data?.items) ? resp.data.items : []);
      setStormHistoryOpen(true);
    } catch (err) {
      setStormHistoryError(err?.response?.data || err.message || String(err));
      setStormHistoryItems([]);
      setStormHistoryOpen(true);
    } finally {
      setStormHistoryLoading(false);
    }
  }, [activeArticleMode, librarySelected, outputDir, runId]);

  const handleLibraryPdfDownload = useCallback(async (item) => {
    if (!item?.id || pdfExportingItemId) {
      return;
    }
    setPdfExportingItemId(item.id);
    let exportNode = null;
    try {
      const [reportResp, instanceResp] = await Promise.all([
        axios.get(`${API_BASE}/library/${item.id}/report`, {
          params: { output_dir: outputDir },
        }),
        axios.get(`${API_BASE}/library/${item.id}/instance_dump`, {
          params: { output_dir: outputDir },
        }),
      ]);
      const reportValue = reportResp?.data?.report || "";
      if (!reportValue.trim()) {
        pushToast("No report content found for PDF export.", "error", 2500);
        return;
      }
      const headingsForPdf = buildHeadingMap(reportValue);
      const citationMapForPdf = buildCitationMap(instanceResp?.data || null);
      const renderedHtml = renderReportHtml(reportValue, headingsForPdf, citationMapForPdf);

      exportNode = document.createElement("div");
      exportNode.className = "pdf-export-root";
      exportNode.style.position = "fixed";
      exportNode.style.left = "0";
      exportNode.style.top = "0";
      exportNode.style.width = "8.5in";
      exportNode.style.height = "auto";
      exportNode.style.background = "transparent";
      exportNode.style.pointerEvents = "none";
      exportNode.style.opacity = "0.01";
      exportNode.style.zIndex = "2147483646";
      exportNode.innerHTML = `<div class="pdf-export-shell" style="width: 100%; margin: 0; background: #ffffff; padding: 0.2in 0.4in;"><h1 class="pdf-export-title">${escapeHtml(
        item.topic || "Report"
      )}</h1><div class="report">${renderedHtml}</div></div>`;
      document.body.appendChild(exportNode);
      const exportContent = exportNode.querySelector(".pdf-export-shell");
      if (!exportContent) {
        throw new Error("Export content could not be prepared.");
      }

      const exportMermaidScale = 0.38;
      const exportMermaidWidthPx = 320;
      const exportMermaidHeightPx = 210;
      await renderMermaidPlaceholders(exportNode, {
        compact: true,
        scale: exportMermaidScale,
        preserveTextSize: true,
        htmlLabels: false,
        fixedWidthPx: exportMermaidWidthPx,
      });
      await convertExportMermaidSvgsToImages(exportNode, {
        scale: exportMermaidScale,
        fixedWidthPx: exportMermaidWidthPx,
        fixedHeightPx: exportMermaidHeightPx,
      });
      await new Promise((resolve) => setTimeout(resolve, 400));

      const html2pdf = await ensureHtml2PdfLoaded();
      if (!html2pdf) {
        throw new Error("PDF generator is unavailable in this browser.");
      }
      const pdfBlob = await html2pdf()
        .set({
          margin: [0.35, 0.4, 0.35, 0.4],
          filename: `${item.id}.pdf`,
          image: { type: "jpeg", quality: 0.98 },
          html2canvas: {
            scale: 2,
            useCORS: true,
            backgroundColor: "#ffffff",
            scrollX: 0,
            scrollY: 0,
          },
          jsPDF: { unit: "in", format: "letter", orientation: "portrait" },
          pagebreak: { mode: ["css", "legacy"] },
        })
        .from(exportContent)
        .toPdf()
        .outputPdf("blob");
      if (!pdfBlob || (typeof pdfBlob.size === "number" && pdfBlob.size < 4096)) {
        throw new Error("Generated PDF is empty.");
      }
      const pdfUrl = URL.createObjectURL(pdfBlob);
      const downloadLink = document.createElement("a");
      downloadLink.href = pdfUrl;
      downloadLink.download = `${item.id}.pdf`;
      document.body.appendChild(downloadLink);
      downloadLink.click();
      document.body.removeChild(downloadLink);
      URL.revokeObjectURL(pdfUrl);
      pushToast("PDF downloaded", "success", 1800);
    } catch (err) {
      const fallbackUrl = `${API_BASE}/library/${item.id}/pdf?output_dir=${encodeURIComponent(outputDir)}`;
      const link = document.createElement("a");
      link.href = fallbackUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      pushToast("Using fallback PDF export format.", "info", 2600);
    } finally {
      if (exportNode && exportNode.parentNode) {
        exportNode.parentNode.removeChild(exportNode);
      }
      setPdfExportingItemId(null);
    }
  }, [outputDir, pdfExportingItemId, pushToast]);

  const handleRenameSave = async () => {
    if (!renameTarget || !renameValue.trim()) {
      return;
    }
    try {
      const resp = await axios.post(
        `${API_BASE}/library/${renameTarget}/rename`,
        { topic: renameValue.trim() },
        { params: { output_dir: outputDir } }
      );
      const newId = resp.data.id || renameTarget;
      setRenameTarget(null);
      setRenameValue("");
      setLibrarySelected((prev) => (prev === renameTarget ? newId : prev));
      const listResp = await axios.get(`${API_BASE}/library`, { params: { output_dir: outputDir } });
      setLibraryItems(listResp.data.items || []);
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
    }
  };

  const handleDeleteConfirm = async () => {
    if (!deleteTarget) {
      return;
    }
    try {
      await axios.delete(`${API_BASE}/library/${deleteTarget}`, {
        params: { output_dir: outputDir },
      });
      setDeleteTarget(null);
      const listResp = await axios.get(`${API_BASE}/library`, { params: { output_dir: outputDir } });
      setLibraryItems(listResp.data.items || []);
      setLibrarySelected((prev) => (prev === deleteTarget ? null : prev));
    } catch (err) {
      setError(err?.response?.data || err.message || String(err));
    }
  };

  useEffect(() => {
    if (!runId || showLibrary || librarySelected) {
      return;
    }
    const signature = conversationSignature;
    if (!signature || lastPersonaNoticeSignatureRef.current === signature) {
      return;
    }
    lastPersonaNoticeSignatureRef.current = signature;
    const latestTurn = status?.conversation?.length
      ? status.conversation[status.conversation.length - 1]
      : null;
    const roleLower = (latestTurn?.role || "").toLowerCase();
    if (!roleLower || roleLower.includes("guest")) {
      return;
    }
    pushToast("New persona fetched", "success", 2200);
  }, [runId, showLibrary, librarySelected, conversationSignature, status?.conversation, pushToast]);

  useEffect(() => {
    const onCodeCopyClick = (event) => {
      const target = event.target;
      if (!(target instanceof Element)) {
        return;
      }
      const button = target.closest(".code-copy-button");
      if (!button) {
        return;
      }
      const container = button.closest(".code-block");
      const codeNode = container?.querySelector(".code-block-content");
      const codeText = (codeNode?.textContent || "").trim();
      if (!codeText) {
        pushToast("No code content found to copy.", "error", 2000);
        return;
      }
      copyTextToClipboard(codeText)
        .then(() => {
          pushToast("Code copied", "success", 1800);
        })
        .catch(() => {
          pushToast("Unable to copy code.", "error", 2200);
        });
    };
    document.addEventListener("click", onCodeCopyClick);
    return () => {
      document.removeEventListener("click", onCodeCopyClick);
    };
  }, [pushToast]);

  useEffect(() => {
    let cancelled = false;
    const renderMermaidDiagrams = async () => {
      try {
        await renderMermaidPlaceholders(document);
        if (cancelled) {
          return;
        }
      } catch (error) {
        // swallow mermaid loading errors and leave source text as fallback
      }
    };
    renderMermaidDiagrams();
    return () => {
      cancelled = true;
    };
  }, [reportHtml, conversationSignature, pendingSystemTurn?.id, showReport, showInteraction]);

  return (
    <div className="app-shell">
      <Head>
        <title>ScienceSage</title>
        <meta name="viewport" content="width=device-width, initial-scale=1" />
      </Head>
      <style jsx global>{`
        :root {
          color-scheme: light;
          --bg: #f7f4ef;
          --panel: #ffffff;
          --ink: #2a2a2a;
          --muted: #6f6a65;
          --accent: #0f766e;
          --accent-soft: #d1fae5;
          --border: #e5e1db;
          --shadow: 0 20px 50px rgba(26, 26, 26, 0.08);
        }
        * { box-sizing: border-box; }
        body, html, #__next { height: 100%; margin: 0; padding: 0; }
        .app-shell {
          min-height: 100vh;
          background: radial-gradient(circle at top left, #fbeee0, transparent 55%),
                      radial-gradient(circle at bottom right, #e9f4ef, transparent 55%),
                      var(--bg);
          color: var(--ink);
          font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif;
        }
        .app {
          display: flex;
          gap: 0;
          padding: 0;
          align-items: stretch;
        }
        .segmented-control-wrapper {
          display: flex;
          justify-content: center;
          margin: 12px 0 16px;
        }
        .segmented-control {
          display: inline-flex;
          gap: 6px;
          padding: 6px;
          background: rgba(255, 255, 255, 0.92);
          border: 1px solid var(--border);
          border-radius: 999px;
          box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        }
        .segmented-control button {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 8px 14px;
          border-radius: 999px;
          border: none;
          background: transparent;
          color: var(--muted);
          font-weight: 600;
          cursor: pointer;
        }
        .segmented-control button.active {
          background: var(--accent);
          color: #fff;
          box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.2);
        }
        .segmented-icon {
          width: 16px;
          height: 16px;
          display: inline-flex;
        }
        .sidebar {
          width: 320px;
          background: var(--panel);
          border: 1px solid var(--border);
          border-right: 1px solid var(--border);
          border-radius: 0;
          padding: 14px 14px 20px;
          box-shadow: none;
          display: flex;
          flex-direction: column;
          gap: 16px;
          height: 100vh;
          position: sticky;
          top: 0;
          overflow: auto;
          transition: width 0.22s ease, padding 0.22s ease;
        }
        .sidebar.collapsed {
          width: 72px;
          padding: 14px 10px;
          overflow: hidden;
        }
        .sidebar-topbar {
          display: flex;
          align-items: center;
          justify-content: flex-start;
        }
        .sidebar-toggle {
          width: 36px;
          height: 36px;
          border-radius: 10px;
          border: 1px solid var(--border);
          background: #fff;
          color: var(--ink);
          font-size: 18px;
          line-height: 1;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          padding: 0;
        }
        .sidebar-brand {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 8px;
          margin-bottom: 2px;
        }
        .sidebar-brand-logo {
          width: 96px;
          height: auto;
          display: block;
        }
        .sidebar-brand-title {
          margin: 0;
          font-size: 18px;
          letter-spacing: 0.2px;
          white-space: nowrap;
          line-height: 1.2;
        }
        .sidebar button {
          border: 1px solid var(--border);
          background: var(--panel);
          padding: 10px 12px;
          border-radius: 12px;
          cursor: pointer;
          font-weight: 600;
          color: var(--ink);
        }
        .sidebar button.primary {
          background: var(--accent);
          color: white;
          border-color: var(--accent);
        }
        .sidebar .field label {
          display: block;
          font-weight: 600;
          margin-bottom: 6px;
        }
        .sidebar .field input,
        .sidebar .field select {
          width: 100%;
          padding: 8px 10px;
          border-radius: 10px;
          border: 1px solid var(--border);
          font-family: inherit;
        }
        .sidebar-section {
          border-top: 1px solid var(--border);
          padding-top: 14px;
        }
        .sidebar-section h4 {
          margin: 0 0 8px 0;
          font-size: 15px;
          color: var(--muted);
          text-transform: uppercase;
          letter-spacing: 1px;
        }
        .sidebar .mindmap-item {
          font-size: 13px;
          margin: 4px 0;
          padding: 2px 4px;
          border-radius: 6px;
          transition: background 0.15s ease, color 0.15s ease;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
        }
        .mindmap-label {
          flex: 1;
        }
        .mindmap-bullet {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: #93c5fd;
          box-shadow: 0 0 0 2px rgba(147, 197, 253, 0.3);
          flex-shrink: 0;
        }
        .sidebar .mindmap-item:hover {
          background: rgba(15, 118, 110, 0.12);
          color: var(--accent);
        }
        .sidebar .mindmap-item.active {
          background: rgba(15, 118, 110, 0.2);
          color: var(--accent);
          font-weight: 600;
        }
        .sidebar .mindmap-item a {
          color: var(--accent);
          text-decoration: none;
        }
        .ref-source-badge {
          flex-shrink: 0;
          font-size: 10px;
          font-weight: 700;
          letter-spacing: 0.3px;
          text-transform: uppercase;
          color: #1e3a8a;
          background: #dbeafe;
          border: 1px solid #bfdbfe;
          border-radius: 999px;
          padding: 1px 6px;
          line-height: 1.4;
        }
        .debug-pre {
          white-space: pre-wrap;
          word-break: break-word;
          background: #f6f4f0;
          border: 1px dashed var(--border);
          border-radius: 10px;
          padding: 8px;
          font-size: 12px;
          margin-top: 10px;
        }
        .main {
          position: relative;
          flex: 1;
          background: var(--panel);
          border: 1px solid var(--border);
          border-left: none;
          border-radius: 0;
          padding: 72px 28px 120px;
          box-shadow: none;
          height: 100vh;
          overflow: auto;
        }
        .main-mode-field {
          position: absolute;
          top: 14px;
          left: 28px;
          z-index: 6;
          display: flex;
          align-items: center;
          gap: 14px;
          margin: 0;
        }
        .main-mode-field label {
          margin: 0;
          font-weight: 800;
          font-size: 15px;
          line-height: 1;
        }
        .main-mode-field select {
          width: auto;
          padding: 8px 12px;
          border-radius: 10px;
          border: 1px solid var(--border);
          background: #fff;
          font-family: inherit;
        }
        .main-mode-field select:disabled {
          opacity: 0.7;
          cursor: not-allowed;
        }
        .pinned-input {
          position: fixed;
          left: calc(320px + (100vw - 320px) / 2);
          bottom: 18px;
          transform: translateX(-50%);
          width: min(640px, calc(100vw - 320px - 24px));
          display: flex;
          gap: 10px;
          padding: 12px 16px;
          background: #fff;
          border: 1px solid var(--border);
          border-radius: 14px;
          box-shadow: 0 12px 30px rgba(15, 23, 42, 0.15);
          z-index: 30;
        }
        .pinned-input input {
          flex: 1;
          border-radius: 10px;
          border: 1px solid var(--border);
          padding: 10px 12px;
          font-family: inherit;
        }
        .pinned-input-field {
          position: relative;
          flex: 1;
          min-width: 0;
          display: flex;
          align-items: center;
          gap: 4px;
          background: #fff;
          border: 1px solid var(--border);
          border-radius: 10px;
          padding: 0 8px 0 0;
        }
        .pinned-input-field input {
          flex: 1 1 auto;
          min-width: 0;
          border: none;
          background: transparent;
          padding: 10px 8px 10px 12px;
          outline: none;
          font-family: inherit;
        }
        .pinned-input-field input:focus {
          outline: none;
        }
        .pinned-input-source {
          position: relative;
          flex: 0 0 auto;
          display: flex;
          align-items: center;
          z-index: 2;
        }
        .pinned-input-source .query-select-button {
          background: transparent !important;
          color: #000000 !important;
          border: 1px solid transparent !important;
          box-shadow: none !important;
          padding: 6px 12px;
          font-weight: 500;
        }
        .pinned-input-source .query-select-button:hover:not(:disabled) {
          background: transparent !important;
          border-color: transparent !important;
        }
        .pinned-input-source .query-select-button svg {
          color: #000000;
          stroke: #000000;
        }
        .pinned-input-source .query-select-button .chevron {
          color: #000000;
        }
        .pinned-input button {
          border-radius: 10px;
          border: none;
          background: var(--accent);
          color: white;
          padding: 10px 16px;
          font-weight: 600;
          cursor: pointer;
        }
        .pinned-input input:disabled,
        .pinned-input button:disabled {
          opacity: 0.5;
          cursor: not-allowed;
        }
        .pinned-input button:disabled {
          background: #94a3b8;
        }
        .main h2 {
          text-align: center;
          margin: 8px 0 0;
        }
        .topic-title {
          text-align: center;
          margin: 10px 0 30px;
          font-size: 28px;
        }
        .toast-stack {
          position: fixed;
          top: 12px;
          left: 50%;
          transform: translateX(-50%);
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 8px;
          z-index: 80;
          width: auto;
          max-width: calc(100vw - 28px);
          pointer-events: none;
        }
        .toast {
          display: inline-block;
          width: fit-content;
          max-width: min(760px, calc(100vw - 28px));
          border-radius: 12px;
          border: 1px solid var(--border);
          background: #ffffff;
          box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
          padding: 10px 14px;
          text-align: center;
          font-weight: 700;
          font-size: 0.97rem;
          line-height: 1.35;
          white-space: normal;
          word-break: break-word;
          animation: toastEnter 180ms ease-out;
        }
        .toast.success {
          color: #15803d;
          border-color: #86efac;
          background: #f0fdf4;
        }
        .toast.error {
          color: #b91c1c;
          border-color: #fca5a5;
          background: #fef2f2;
        }
        .toast.info {
          color: #1f2f46;
          border-color: #bfdbfe;
          background: #eff6ff;
        }
        @keyframes toastEnter {
          from { opacity: 0; transform: translateY(-6px); }
          to { opacity: 1; transform: translateY(0); }
        }
        .section-card {
          border: 1px solid var(--border);
          border-radius: 18px;
          padding: 20px;
          margin-bottom: 18px;
          background: #fff;
        }
        .section-card h3 {
          margin-top: 0;
        }
        .topic-start-stage {
          width: 100%;
          min-height: calc(100vh - 240px);
          display: flex;
          align-items: center;
          justify-content: center;
        }
        .topic-start-card {
          width: min(820px, 100%);
          border: none;
          border-radius: 0;
          padding: 0;
          margin: 0 auto 18px;
          background: transparent;
        }
        .topic-start-title {
          text-align: center;
        }
        .input-row {
          display: flex;
          flex-direction: column;
          gap: 12px;
        }
        .input-row-main {
          display: flex;
          gap: 12px;
          align-items: stretch;
        }
        .query-input-shell {
          position: relative;
          flex: 1.25 1 auto;
          min-width: 0;
        }
        .input-row-main textarea {
          width: 100%;
          padding: 12px 12px 58px;
          border-radius: 10px;
          border: 1px solid var(--border);
          font-family: inherit;
          font-size: 17px;
          line-height: 1.3;
          resize: none;
          overflow-y: hidden;
          min-height: 88px;
          max-height: 280px;
          display: block;
          box-sizing: border-box;
        }
        .input-row-main textarea::placeholder {
          font-size: 17px;
        }
        .input-row-main textarea:focus {
          outline: none;
          border-color: var(--accent);
        }
        .input-row-main button {
          flex: 0 0 auto;
          padding: 10px 16px;
          border-radius: 10px;
          border: none;
          background: var(--accent);
          color: white;
          font-weight: 600;
          cursor: pointer;
        }
        .input-row-main .query-submit-arrow {
          position: absolute;
          right: 10px;
          bottom: 14px;
          width: 36px;
          height: 36px;
          border-radius: 50%;
          background: transparent;
          color: #000;
          border: none;
          box-shadow: none;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          padding: 0;
          z-index: 3;
          transition: background 0.15s ease, opacity 0.15s ease;
        }
        .input-row-main .query-submit-arrow:hover:not(:disabled) {
          background: rgba(0, 0, 0, 0.06);
        }
        .input-row-main .query-submit-arrow:disabled {
          background: transparent;
          opacity: 0.35;
          cursor: not-allowed;
        }
        .input-row-main .query-submit-arrow svg {
          color: #000;
          stroke: #000;
        }
        .input-row-controls {
          position: absolute;
          left: 10px;
          right: 56px;
          bottom: 14px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          pointer-events: none;
        }
        .input-row-controls .query-select {
          pointer-events: auto;
        }
        .input-row-controls .query-select:last-child {
          margin-left: auto;
          display: flex;
          justify-content: flex-end;
        }
        .query-select {
          position: relative;
          min-width: 0;
        }
        .input-row-main button.query-select-button,
        .query-select-button {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          min-width: auto;
          padding: 6px 12px;
          border: 1px solid transparent;
          border-radius: 999px;
          background: transparent;
          box-shadow: none;
          font-size: 13px;
          font-weight: 500;
          color: #000000;
          cursor: pointer;
          line-height: 1;
          transition: background 0.15s ease, border-color 0.15s ease;
        }
        .input-row-main button.query-select-button:hover:not(:disabled),
        .query-select-button:hover:not(:disabled) {
          background: transparent;
          border-color: transparent;
        }
        .query-select-button:disabled {
          opacity: 0.65;
          cursor: not-allowed;
        }
        .query-select-button .chevron {
          font-size: 10px;
          color: #000000;
        }
        .query-select-button svg {
          color: #000000;
          stroke: #000000;
        }
        .query-select-dropdown {
          position: absolute;
          top: calc(100% + 6px);
          min-width: 220px;
          background: #fff;
          border: 1px solid #d1d5db;
          border-radius: 10px;
          box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
          z-index: 55;
          overflow: hidden;
        }
        .query-select-dropdown.left {
          left: 0;
        }
        .query-select-dropdown.right {
          right: 0;
        }
        .query-select-title {
          padding: 8px 12px;
          font-size: 12px;
          font-weight: 700;
          color: #64748b;
          border-bottom: 1px solid #e5e7eb;
          background: #f8fafc;
        }
        .query-select-option {
          display: flex;
          align-items: center;
          gap: 7px;
          padding: 8px 12px;
          font-size: 13px;
          cursor: pointer;
          background: #fff;
          color: #0f172a;
        }
        .query-select-option.active {
          background: #f3f4f6;
          font-weight: 700;
        }
        .query-select-option:hover {
          background: #f3f4f6;
        }
        .progress {
          margin-top: 16px;
          background: #f4f2ee;
          border-radius: 12px;
          padding: 12px 16px;
          font-weight: 600;
          color: var(--muted);
          text-align: center;
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 6px;
        }
        .thinking {
          margin-top: 4px;
          color: var(--accent);
          font-weight: 600;
        }
        .startup-subtitle {
          color: #334155;
          font-size: 13px;
          font-weight: 700;
        }
        .startup-activity-log {
          width: min(920px, 100%);
          margin-top: 4px;
          text-align: left;
        }
        .startup-activity-toggle {
          color: #1e293b;
        }
        .startup-current-summary {
          flex: 1;
          min-width: 0;
          line-height: 1.35;
          color: #0f172a;
          font-size: 13px;
          font-weight: 700;
        }
        .startup-current-running {
          animation: startupPulse 1.1s ease-in-out infinite;
        }
        .startup-step-list {
          margin: 0;
          padding: 8px 10px;
          list-style: none;
          display: flex;
          flex-direction: column;
          gap: 8px;
        }
        .startup-step-item {
          border-left: 2px solid #cbd5e1;
          padding-left: 10px;
          color: #64748b;
          font-size: 13px;
          font-weight: 600;
        }
        .startup-step-item.active {
          border-left-color: #2563eb;
          color: #0f172a;
        }
        .startup-step-item.done {
          border-left-color: #16a34a;
          color: #334155;
        }
        .startup-step-title {
          line-height: 1.35;
        }
        .startup-detail-list {
          margin: 6px 0 0;
          padding-left: 18px;
          list-style: disc;
          color: #0f172a;
          font-size: 12px;
          font-weight: 500;
        }
        .startup-detail-list li {
          margin: 4px 0;
          word-break: break-word;
        }
        .startup-detail-log {
          margin: 0;
          border-top: 1px solid #dbeafe;
          padding: 8px 14px 10px 30px;
        }
        .dots span {
          display: inline-block;
          animation: blink 1s infinite;
        }
        .dots span:nth-child(2) { animation-delay: 0.2s; }
        .dots span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes startupPulse {
          0% { opacity: 0.45; }
          50% { opacity: 1; }
          100% { opacity: 0.45; }
        }
        @keyframes blink {
          0% { opacity: 0.2; }
          20% { opacity: 1; }
          100% { opacity: 0.2; }
        }
        .past-topic {
          background: #f3f2ef;
          padding: 8px 12px;
          margin: 6px 0;
          border-radius: 10px;
          color: #555;
          filter: blur(3px);
        }
        .conversation-card {
          border: 1px solid #e0e0e0;
          border-radius: 14px;
          padding: 14px 16px;
          margin-bottom: 14px;
        }
        .conversation-card.moderator {
          border-color: #93c5fd;
        }
        .conversation-card.gkp {
          border-color: #86efac;
        }
        .conversation-card.user {
          margin-left: auto;
          width: fit-content;
          max-width: 78%;
          border-color: var(--accent);
          background: #ecfdf5;
          box-shadow: 0 8px 20px rgba(15, 118, 110, 0.12);
        }
        .conversation-title {
          font-weight: 700;
          margin-bottom: 6px;
        }
        .moderator-section-brief {
          margin-top: 10px;
          border-left: 3px solid #93c5fd;
          background: #f8fbff;
          padding: 10px 12px;
          border-radius: 10px;
        }
        .moderator-section-brief p {
          margin: 0 0 10px 0;
          line-height: 1.55;
        }
        .moderator-section-brief p:last-child {
          margin-bottom: 0;
        }
        .persona-action-area {
          position: relative;
          margin-top: 10px;
          display: inline-block;
          max-width: 100%;
        }
        .thumbup-feedback-panel {
          margin-top: 10px;
          border: 1px solid #dbeafe;
          border-radius: 10px;
          background: #f8fbff;
          padding: 10px;
          min-width: min(560px, 100%);
        }
        .thumbup-feedback-title {
          font-weight: 700;
          margin-bottom: 8px;
          color: #1f2937;
        }
        .thumbup-feedback-options {
          display: grid;
          gap: 6px;
        }
        .thumbup-feedback-option {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 13px;
          color: #334155;
        }
        .thumbup-feedback-option input[type="checkbox"] {
          width: 14px;
          height: 14px;
        }
        .thumbup-feedback-other {
          display: grid;
          grid-template-columns: auto 1fr;
          align-items: center;
          gap: 8px;
          margin-top: 4px;
        }
        .thumbup-feedback-other input[type="text"] {
          width: 100%;
          min-width: 0;
          border: 1px solid #cbd5e1;
          border-radius: 8px;
          padding: 6px 8px;
          font-size: 13px;
        }
        .thumbup-feedback-actions {
          margin-top: 10px;
        }
        .thumbup-feedback-actions button {
          padding: 6px 12px;
          border-radius: 8px;
        }
        .thumbdown-feedback-panel {
          margin-top: 10px;
          border: 1px solid #fecdd3;
          border-radius: 10px;
          background: #fff7f7;
          padding: 10px;
          min-width: min(560px, 100%);
        }
        .thumbdown-feedback-title {
          font-weight: 700;
          margin-bottom: 8px;
          color: #1f2937;
        }
        .thumbdown-feedback-options {
          display: grid;
          gap: 6px;
        }
        .thumbdown-feedback-option {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 13px;
          color: #334155;
        }
        .thumbdown-feedback-option input[type="checkbox"] {
          width: 14px;
          height: 14px;
        }
        .thumbdown-feedback-other {
          display: grid;
          grid-template-columns: auto 1fr;
          align-items: center;
          gap: 8px;
          margin-top: 4px;
        }
        .thumbdown-feedback-other input[type="text"] {
          width: 100%;
          min-width: 0;
          border: 1px solid #cbd5e1;
          border-radius: 8px;
          padding: 6px 8px;
          font-size: 13px;
        }
        .thumbdown-feedback-actions {
          margin-top: 10px;
        }
        .thumbdown-feedback-actions button {
          padding: 6px 12px;
          border-radius: 8px;
        }
        .persona-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          align-items: center;
        }
        .persona-action {
          border-radius: 999px;
          border: 1px solid var(--border);
          background: #fff;
          color: var(--ink);
          min-width: 34px;
          height: 34px;
          padding: 0 10px;
          font-size: 16px;
          line-height: 1;
          cursor: pointer;
        }
        .persona-action.active-up {
          color: #15803d;
          border-color: #86efac;
          background: #f0fdf4;
        }
        .persona-action.active-down {
          color: #b91c1c;
          border-color: #fca5a5;
          background: #fef2f2;
        }
        .persona-action:disabled {
          opacity: 0.65;
          cursor: not-allowed;
        }
        .persona-comment {
          position: static;
          width: 100%;
          box-sizing: border-box;
          margin-top: 8px;
          z-index: 12;
          display: flex;
          gap: 8px;
          align-items: center;
          min-width: 0;
          max-width: 100%;
          padding: 10px;
          border-radius: 12px;
          border: 1px solid var(--border);
          background: #fff;
          box-shadow: 0 14px 30px rgba(15, 23, 42, 0.14);
        }
        .persona-comment input {
          flex: 1;
          border-radius: 10px;
          border: 1px solid var(--border);
          padding: 8px 10px;
          font-family: inherit;
          min-width: 0;
        }
        .persona-comment button {
          border-radius: 10px;
          border: 1px solid var(--accent);
          background: #fff;
          color: var(--accent);
          padding: 7px 12px;
          font-weight: 700;
          cursor: pointer;
        }
        .persona-comment button:disabled {
          opacity: 0.5;
          cursor: not-allowed;
        }
        
        .pending-list {
          margin: 8px 0 0;
          padding-left: 18px;
          color: var(--muted);
        }
        .pending-list li {
          margin: 4px 0;
        }
        .pending-list li.active {
          color: var(--accent);
          font-weight: 600;
        }
        .pending-step-details {
          margin: 6px 0 0;
          padding-left: 16px;
          list-style: disc;
          color: #334155;
          font-size: 12px;
          font-weight: 500;
        }
        .pending-step-details li {
          margin: 3px 0;
          word-break: break-word;
        }
        .pending-step-log {
          margin: 0;
          border-top: 1px solid #dbeafe;
          padding: 8px 14px 10px 30px;
        }
        .pending-subtitle {
          margin-top: 4px;
          color: var(--muted);
          font-size: 12px;
          font-weight: 600;
        }
        .activity-log {
          margin-top: 8px;
          border: 1px solid #d7e5ff;
          border-radius: 12px;
          background: #f8fbff;
        }
        .activity-toggle {
          width: 100%;
          border: none;
          border-radius: 12px;
          background: transparent;
          display: flex;
          align-items: center;
          gap: 10px;
          justify-content: space-between;
          padding: 9px 10px;
          cursor: pointer;
          font: inherit;
          color: #1e3a8a;
          font-weight: 700;
          text-align: left;
        }
        .activity-label {
          white-space: nowrap;
        }
        .activity-current {
          flex: 1;
          color: #0f172a;
          font-size: 12px;
          font-weight: 600;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }
        .activity-current-running {
          animation: startupPulse 1.1s ease-in-out infinite;
        }
        .activity-caret {
          font-size: 14px;
          transition: transform 0.16s ease;
        }
        .activity-caret.open {
          transform: rotate(180deg);
        }
        .activity-stream {
          margin: 0;
          border-top: 1px solid #dbeafe;
          padding: 8px 14px 10px 30px;
        }
        .conversation-card.user .conversation-title {
          text-align: right;
          color: var(--accent);
        }
        .feedback-form {
          display: flex;
          gap: 10px;
          margin-top: 14px;
        }
        .feedback-form input {
          flex: 1;
          border-radius: 10px;
          border: 1px solid var(--border);
          padding: 10px 12px;
        }
        .feedback-form button {
          border-radius: 10px;
          border: none;
          background: var(--accent);
          color: white;
          padding: 10px 16px;
          font-weight: 600;
          cursor: pointer;
        }


        .decision-card {
          border: 1px solid var(--border);
          border-radius: 14px;
          padding: 14px 16px;
          margin-top: 12px;
          background: #fdfbf7;
        }
        .decision-title {
          font-weight: 700;
          margin-bottom: 8px;
        }
        .decision-actions {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
          width: 100%;
          align-items: center;
        }
        .decision-source-select {
          margin-left: auto;
        }
        .decision-actions button {
          border-radius: 10px;
          border: 1px solid var(--border);
          background: #fff;
          padding: 8px 12px;
          font-weight: 600;
          cursor: pointer;
        }
        .decision-actions button:disabled:not(.loading) {
          cursor: not-allowed;
          opacity: 0.75;
        }
        .decision-actions button.loading {
          background: transparent;
          border-color: transparent;
          color: var(--ink);
          opacity: 1;
          cursor: wait;
          padding-left: 0;
          padding-right: 0;
        }
        .loading-copy {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          font-weight: 800;
          font-size: 1.03em;
          animation: loadingPulse 1.2s ease-in-out infinite;
        }
        .decision-actions button.loading .running-copy {
          color: #1f2f46;
        }
        .decision-updating .updating-copy {
          color: var(--accent);
        }
        .decision-actions button.loading .dots {
          color: var(--accent);
          font-weight: 800;
          font-size: 1.2em;
          line-height: 1;
        }
        .decision-updating {
          padding: 8px 0;
        }
        @keyframes loadingPulse {
          0% { opacity: 0.55; }
          50% { opacity: 1; }
          100% { opacity: 0.55; }
        }
        .decision-actions button.primary {
          background: var(--accent);
          border-color: var(--accent);
          color: white;
        }
        .decision-status {
          margin-top: 8px;
          color: var(--muted);
          font-weight: 600;
        }
        .equation {
          display: grid;
          grid-template-columns: 1fr auto 1fr;
          align-items: center;
          margin: 16px 0;
        }
        .equation .katex-display {
          grid-column: 2;
          justify-self: center;
          margin: 0;
        }
        .equation-number {
          grid-column: 3;
          justify-self: end;
          color: var(--muted);
          font-weight: 600;
        }
        .algorithm-block {
          border: 1px solid var(--border);
          border-radius: 16px;
          margin: 18px 0;
          overflow: hidden;
          background: #fffdf8;
          box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08);
        }
        .algorithm-title {
          background: linear-gradient(90deg, rgba(15, 118, 110, 0.12), rgba(15, 118, 110, 0.02));
          border-bottom: 1px solid var(--border);
          color: var(--ink);
          font-size: 0.75rem;
          font-weight: 700;
          letter-spacing: 0.08em;
          padding: 10px 14px;
          text-transform: uppercase;
        }
        .algorithm-body {
          padding: 12px 14px;
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New",
            monospace;
          line-height: 1.6;
        }
        .algorithm-line {
          display: flex;
          gap: 10px;
          align-items: baseline;
          padding: 2px 0;
        }
        .algorithm-line.spacer {
          min-height: 10px;
        }
        .algorithm-label {
          min-width: 80px;
          color: var(--accent);
          font-weight: 700;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          font-size: 0.75rem;
        }
        .algorithm-step {
          min-width: 26px;
          text-align: right;
          color: var(--accent);
          font-weight: 700;
        }
        .algorithm-text {
          flex: 1;
        }
        .code-block {
          border: 1px solid #dbe3ef;
          border-radius: 14px;
          margin: 16px 0;
          overflow: hidden;
          background: #0f172a;
          color: #e2e8f0;
          box-shadow: 0 10px 22px rgba(15, 23, 42, 0.15);
        }
        .code-block-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 10px;
          padding: 8px 12px;
          border-bottom: 1px solid rgba(148, 163, 184, 0.35);
          background: #111c32;
        }
        .code-block-language {
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New",
            monospace;
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          color: #cbd5e1;
        }
        .code-copy-button {
          border-radius: 8px;
          border: 1px solid #4f6b95;
          background: #1e293b;
          color: #dbeafe;
          padding: 5px 10px;
          font-size: 12px;
          font-weight: 700;
          cursor: pointer;
        }
        .code-copy-button:hover {
          background: #243449;
        }
        .code-copy-button:active {
          transform: translateY(1px);
        }
        .code-block pre {
          margin: 0;
          padding: 12px 14px;
          overflow-x: auto;
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New",
            monospace;
          font-size: 13px;
          line-height: 1.55;
        }
        .code-block-content {
          display: block;
          white-space: pre;
        }
        .report {
          margin-top: 18px;
          background: #faf8f6;
          border-radius: 16px;
          padding: 20px;
          line-height: 1.6;
        }
        .pdf-export-shell .report {
          margin-top: 0;
          background: #ffffff;
          border-radius: 0;
          padding: 0;
          line-height: 1.4;
          font-size: 14px;
          max-width: 100%;
        }
        .pdf-export-shell * {
          max-width: 100%;
          box-sizing: border-box;
        }
        .pdf-export-title {
          margin: 0 0 14px;
          font-size: 30px;
          line-height: 1.2;
          color: #0f172a;
        }
        .pdf-export-shell .report h1,
        .pdf-export-shell .report h2,
        .pdf-export-shell .report h3,
        .pdf-export-shell .report h4,
        .pdf-export-shell .report h5,
        .pdf-export-shell .report h6 {
          margin: 12px 0 8px;
          line-height: 1.28;
        }
        .pdf-export-shell .report p,
        .pdf-export-shell .report li,
        .pdf-export-shell .report td,
        .pdf-export-shell .report th,
        .pdf-export-shell .report a {
          overflow-wrap: anywhere;
          word-break: break-word;
          white-space: normal;
        }
        .pdf-export-shell .report p {
          margin: 0 0 8px;
        }
        .pdf-export-shell .report a {
          display: inline;
        }
        .pdf-export-shell .report ul,
        .pdf-export-shell .report ol {
          margin: 0 0 8px;
          padding-left: 20px;
        }
        .pdf-export-shell .report-spacer {
          height: 4px;
        }
        .pdf-export-shell .equation {
          display: flex;
          align-items: flex-start;
          gap: 10px;
          margin: 12px 0;
        }
        .pdf-export-shell .equation .katex-display {
          flex: 1;
          margin: 0;
          overflow-x: auto;
          overflow-y: hidden;
        }
        .pdf-export-shell .equation .katex-display > .katex {
          max-width: 100%;
        }
        .pdf-export-shell .equation-number {
          min-width: 44px;
          text-align: right;
          color: #475569;
          font-weight: 700;
          flex-shrink: 0;
        }
        .pdf-export-shell .rich-table-wrap {
          margin: 12px 0;
          overflow: hidden;
        }
        .pdf-export-shell .rich-table {
          width: 100%;
          table-layout: fixed;
        }
        .pdf-export-shell .code-block pre {
          white-space: pre-wrap;
          word-break: break-word;
        }
        .pdf-export-shell .mermaid-figure {
          margin: 12px 0;
          padding: 10px;
          overflow: hidden;
          max-width: 4.8in;
          margin-left: auto;
          margin-right: auto;
        }
        .pdf-export-shell .mermaid-placeholder {
          width: 100%;
          min-height: 60px;
          overflow: hidden;
          display: flex;
          justify-content: center;
        }
        .pdf-export-shell .mermaid-placeholder svg {
          width: 100%;
          max-width: 100%;
          height: auto !important;
          display: block;
        }
        .pdf-export-shell .mermaid-placeholder svg * {
          max-width: none;
        }
        .pdf-export-shell .mermaid-caption {
          overflow-wrap: anywhere;
          word-break: break-word;
          white-space: normal;
        }
        .report h1, .report h2, .report h3, .report h4, .report h5, .report h6 {
          margin-top: 18px;
          text-align: left;
        }
        .rich-table-wrap {
          margin: 18px 0;
          overflow-x: auto;
        }
        .rich-table {
          width: 100%;
          border-collapse: collapse;
          background: #fff;
          border-radius: 10px;
          overflow: hidden;
          border: 1px solid var(--border);
        }
        .rich-table th,
        .rich-table td {
          border: 1px solid var(--border);
          padding: 10px 12px;
          text-align: left;
          vertical-align: top;
        }
        .rich-table th {
          background: #f5f8fb;
          font-weight: 700;
        }
        .mermaid-figure {
          margin: 18px 0;
          border: 1px solid var(--border);
          border-radius: 14px;
          background: #fff;
          padding: 12px;
        }
        .mermaid-placeholder {
          display: flex;
          justify-content: center;
          align-items: center;
          min-height: 220px;
          overflow-x: auto;
        }
        .mermaid-placeholder svg {
          max-width: 100%;
          height: auto;
        }
        .mermaid-caption {
          margin-top: 8px;
          color: var(--muted);
          font-style: italic;
          text-align: center;
          font-size: 0.92rem;
        }
        .mermaid-error,
        [class*="mermaid-error"],
        [id*="mermaid-error"],
        .mermaid .error-icon,
        .mermaid .error-text,
        .mermaid .messageText,
        .pdf-export-shell .mermaid .error-icon,
        .pdf-export-shell .mermaid .error-text,
        .pdf-export-shell .mermaid .messageText {
          display: none !important;
          visibility: hidden !important;
          opacity: 0 !important;
        }
        .report-spacer {
          height: 12px;
        }
        .report h1,
        .report h2,
        .report h3,
        .report h4,
        .report h5,
        .report h6,
        .equation,
        .algorithm-block,
        .rich-table-wrap,
        .mermaid-figure,
        .code-block {
          break-inside: avoid;
          page-break-inside: avoid;
        }
        .library-item {
          border: 1px solid var(--border);
          border-radius: 14px;
          padding: 14px 16px;
          margin-bottom: 12px;
          background: #fff;
        }
        .library-item-header {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 6px;
        }
        .library-item h4 {
          margin: 0;
          flex: 1;
        }
        .mode-badge {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          padding: 3px 10px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 700;
          border: 1px solid #cbd5e1;
          color: #1e293b;
          background: #f8fafc;
          white-space: nowrap;
        }
        .mode-badge.storm {
          border-color: #bfdbfe;
          color: #1d4ed8;
          background: #eff6ff;
        }
        .mode-badge.costorm {
          border-color: #bbf7d0;
          color: #166534;
          background: #f0fdf4;
        }
        .storm-history-banner {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          margin: 6px 0 14px;
          padding: 10px 14px;
          border-radius: 12px;
          border: 1px solid #bfdbfe;
          background: #eff6ff;
          color: #1d4ed8;
          font-weight: 700;
          cursor: pointer;
        }
        .confirm-modal-backdrop {
          position: fixed;
          inset: 0;
          background: rgba(15, 23, 42, 0.45);
          z-index: 120;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 20px;
        }
        .confirm-modal {
          width: min(520px, 92vw);
          background: #fff;
          border-radius: 16px;
          border: 1px solid var(--border);
          box-shadow: 0 20px 45px rgba(15, 23, 42, 0.25);
          padding: 18px;
        }
        .confirm-modal h4 {
          margin: 0 0 8px 0;
        }
        .confirm-modal p {
          margin: 0;
          color: #334155;
        }
        .confirm-modal-actions {
          margin-top: 14px;
          display: flex;
          justify-content: flex-end;
          gap: 10px;
        }
        .confirm-modal-actions .danger {
          background: #dc2626;
          border-color: #dc2626;
          color: #ffffff;
        }
        .storm-history-modal-backdrop {
          position: fixed;
          inset: 0;
          background: rgba(15, 23, 42, 0.45);
          z-index: 120;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 20px;
        }
        .storm-history-modal {
          width: min(920px, 96vw);
          max-height: 86vh;
          overflow: auto;
          background: #fff;
          border-radius: 16px;
          border: 1px solid var(--border);
          box-shadow: 0 20px 45px rgba(15, 23, 42, 0.25);
          padding: 18px;
        }
        .storm-history-modal-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 10px;
          margin-bottom: 12px;
        }
        .storm-history-modal-header h3 {
          margin: 0;
        }
        .storm-history-tabs {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
          border-bottom: 1px solid #dbeafe;
          padding-bottom: 10px;
          margin-bottom: 12px;
        }
        .storm-history-tab {
          border: 1px solid #bfdbfe;
          background: #eff6ff;
          color: #1d4ed8;
          border-radius: 999px;
          padding: 6px 12px;
          font-weight: 700;
          cursor: pointer;
        }
        .storm-history-tab.active {
          background: #1d4ed8;
          color: #ffffff;
          border-color: #1d4ed8;
        }
        .storm-history-role-description {
          margin-bottom: 12px;
          padding: 10px 12px;
          border: 1px solid #dbeafe;
          border-radius: 10px;
          background: #f8fbff;
          color: #1e293b;
          font-size: 13px;
        }
        .storm-history-item {
          border: 1px solid #dbeafe;
          border-radius: 12px;
          padding: 12px;
          margin-bottom: 10px;
          background: #f8fbff;
        }
        .storm-history-role {
          font-weight: 700;
          color: #1d4ed8;
          margin-bottom: 6px;
        }
        .storm-history-label {
          font-weight: 700;
          color: #0f172a;
        }
        .library-saved-at {
          font-size: 12px;
          color: var(--muted);
          margin: 0 0 10px 0;
        }
        .library-actions {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
        }
        .library-actions button,
        .library-actions a {
          padding: 6px 10px;
          border-radius: 8px;
          border: 1px solid var(--border);
          background: #fff;
          text-decoration: none;
          color: var(--ink);
          font-size: 13px;
          cursor: pointer;
        }
        .library-actions button.danger {
          border-color: #dc2626;
          color: #dc2626;
        }
        .error-box {
          background: #fde8e8;
          border: 1px solid #fca5a5;
          color: #991b1b;
          padding: 12px;
          border-radius: 12px;
          margin-bottom: 16px;
        }
        @media (max-width: 960px) {
          .app { flex-direction: column; }
          .sidebar,
          .sidebar.collapsed {
            width: 100%;
            position: static;
            height: auto;
            border-radius: 0;
            padding: 14px 14px 20px;
            overflow: auto;
          }
          .main {
            border-radius: 24px;
            border: 1px solid var(--border);
            height: auto;
          }
          .main-mode-field {
            top: 12px;
            left: 20px;
          }
          .topic-start-stage {
            min-height: auto;
            display: block;
          }
          .topic-start-card {
            width: 100%;
            margin: 0 0 18px;
          }
          .pinned-input {
            left: 50%;
            transform: translateX(-50%);
            width: min(680px, 92vw);
          }
        }
      `}</style>
      <div className="app">
        {toasts.length > 0 && (
          <div className="toast-stack" role="status" aria-live="polite">
            {toasts.map((toast) => (
              <div key={toast.id} className={`toast ${toast.tone || "info"}`}>
                {toast.text}
              </div>
            ))}
          </div>
        )}
        <aside className={`sidebar${isSidebarCollapsed ? " collapsed" : ""}`}>
          <div className="sidebar-topbar">
            <button
              type="button"
              className="sidebar-toggle"
              aria-label={isSidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              onClick={() => setIsSidebarCollapsed((prev) => !prev)}
            >
              ☰
            </button>
          </div>
          {!isSidebarCollapsed && (
            <>
          <div className="sidebar-brand">
            <img className="sidebar-brand-logo" src="/assets/deepResearchLogo.png" alt="ScienceSage Deep Research Logo" />
            <h3 className="sidebar-brand-title">ScienceSage - Deep Research</h3>
          </div>
          <button onClick={() => setShowLibrary((prev) => !prev)}>
            {showLibrary ? "Back to Session" : "My Library"}
          </button>
          <button className="primary" onClick={requestNewSession}>
            New Session
          </button>
          {!showLibrary && (
            <>
              <div className="sidebar-section">
                <h4>Mind Map</h4>
                {!showMindMap && (
                  <div className="mindmap-item">Mind map not available yet.</div>
                )}
                {showMindMap && mindMapLines.length === 0 && (
                  <div className="mindmap-item">Mind map is empty.</div>
                )}
                {showMindMap && mindMapLines.filter((item) => item.name.toLowerCase() !== "root").map((item, index) => {
                  const adjustedDepth = Math.max(0, item.depth - (hasMindMapRootNode ? 1 : 0));
                  const isActive = activeMindMapIndices.has(mindMapLines.indexOf(item));
                  return (
                    <div
                      key={`${item.name}-${index}`}
                      className={"mindmap-item" + (isActive ? " active" : "")}
                      style={{ marginLeft: adjustedDepth * 14 }}
                    >
                      <span className="mindmap-label">
                        {item.headingId ? (
                          <a href={`#${item.headingId}`}>- {item.name}</a>
                        ) : (
                          <span>- {item.name}</span>
                        )}
                      </span>
                      {isActive && <span className="mindmap-bullet" aria-hidden="true" />}
                    </div>
                  );
                })}
              </div>
              <div className="sidebar-section">
                <h4>References</h4>
                {!showSidebarContext && <div className="mindmap-item">References not available yet.</div>}
                {showSidebarContext && references.length === 0 && (
                  <div className="mindmap-item">References not available yet.</div>
                )}
                {showSidebarContext && references.map((ref) => {
                  const refUrl = getCitationUrl(ref, ref.cite);
                  const sourceLabel = getReferenceSourceLabel(ref.source);
                  return (
                    <div key={`ref-${ref.cite}`} className="mindmap-item reference-item">
                      <span className="mindmap-label">
                        {refUrl ? (
                          <a href={refUrl} target="_blank" rel="noreferrer">
                            [{ref.cite}] {ref.title}
                          </a>
                        ) : (
                          <span>
                            [{ref.cite}] {ref.title}
                          </span>
                        )}
                      </span>
                      {sourceLabel && <span className="ref-source-badge">{sourceLabel}</span>}
                    </div>
                  );
                })}
              </div>
            </>
          )}
          {!showLibrary && (
            <div className="sidebar-section">
              <button type="button" onClick={() => setDebugEnabled((prev) => !prev)}>
                {debugEnabled ? "Hide Logs" : "Show Logs"}
              </button>
              {debugEnabled && (
                <pre className="debug-pre">{JSON.stringify(debugInfo, null, 2)}</pre>
              )}
            </div>
          )}
            </>
          )}
        </aside>

        <main className="main">
          {error && (
            <div className="error-box">
              <strong>Error:</strong> {typeof error === "string" ? error : JSON.stringify(error)}
            </div>
          )}

          {!showLibrary && (
            <div className="main-mode-field">
              <label>Mode</label>
              <select
                value={mode}
                onChange={(e) => setMode(normalizeModeLabel(e.target.value))}
                disabled={inputsLocked || isRunning}
              >
                {MODE_OPTIONS.map((option) => (
                  <option key={option} value={option}>{toModeDisplayLabel(option)}</option>
                ))}
              </select>
            </div>
          )}

          {showLibrary ? (
            <div>
              <div className="section-card">
                <h3>My Library</h3>
                {libraryItems.length === 0 && <p>No saved reports yet.</p>}
                {libraryItems.map((item) => (
                    <div key={item.id} className="library-item">
                      <div className="library-item-header">
                        <h4>{item.topic}</h4>
                        <span className={`mode-badge ${normalizeModeLabel(item.mode) === "Storm" ? "storm" : "costorm"}`}>
                          {toModeDisplayLabel(item.mode)}
                        </span>
                      </div>
                    <div className="library-saved-at">
                      Last saved: {item.last_saved_at || item.archived_at || "N/A"}
                    </div>
                    <div className="library-actions">
                      <button onClick={() => handleLibraryOpen(item)}>Open</button>
                      <button onClick={() => { setRenameTarget(item.id); setRenameValue(item.topic); }}>Rename</button>
                      <button className="danger" onClick={() => setDeleteTarget(item.id)}>Delete</button>
                      <button
                        type="button"
                        onClick={() => handleLibraryPdfDownload(item)}
                        disabled={pdfExportingItemId === item.id}
                      >
                        {pdfExportingItemId === item.id ? "Preparing PDF..." : "PDF"}
                      </button>
                    </div>
                    {renameTarget === item.id && (
                      <div className="feedback-form" style={{ marginTop: 10 }}>
                        <input
                          value={renameValue}
                          onChange={(e) => setRenameValue(e.target.value)}
                          placeholder="New name"
                        />
                        <button type="button" onClick={handleRenameSave}>
                          Save
                        </button>
                        <button type="button" onClick={() => { setRenameTarget(null); setRenameValue(""); }}>
                          Cancel
                        </button>
                      </div>
                    )}
                    {deleteTarget === item.id && (
                      <div className="feedback-form" style={{ marginTop: 10 }}>
                        <span style={{ alignSelf: "center" }}>Delete this report?</span>
                        <button type="button" className="danger" onClick={handleDeleteConfirm}>
                          Yes
                        </button>
                        <button type="button" onClick={() => setDeleteTarget(null)}>
                          No
                        </button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div>
              {!inputsLocked && !showPurpose && (
                <div className="topic-start-stage">
                  <div className="topic-start-card">
                    <h3 className="topic-start-title">
                      {mode === "Storm"
                        ? "Let's deep research a topic automatically"
                        : "Let's deep research a topic interactively"}
                    </h3>
                    <div className="input-row">
                      <div className="input-row-main">
                        <div className="query-input-shell">
                          <textarea
                            value={topicInput}
                            onChange={(e) => setTopicInput(e.target.value)}
                            placeholder="Enter a research topic"
                            rows={1}
                            onInput={(e) => {
                              const target = e.target;
                              const maxHeight = 280;
                              target.style.height = "auto";
                              const nextHeight = Math.min(target.scrollHeight, maxHeight);
                              target.style.height = `${nextHeight}px`;
                              target.style.overflowY = target.scrollHeight > maxHeight ? "auto" : "hidden";
                            }}
                            onKeyDown={(e) => {
                              if (
                                e.key === "Enter"
                                && !e.shiftKey
                                && !e.nativeEvent.isComposing
                              ) {
                                e.preventDefault();
                                handleProceed();
                              }
                            }}
                          />
                          <button
                            type="button"
                            className="query-submit-arrow"
                            onClick={handleProceed}
                            disabled={!topicInput.trim() && topics.length === 0}
                            aria-label="Submit research topic"
                          >
                            <SendHorizontal size={18} strokeWidth={2} />
                          </button>
                          <div className="input-row-controls">
                            <div className="query-select">
                              {(() => {
                                const selected = RETRIEVER_OPTIONS.find((o) => o.value === retriever) || RETRIEVER_OPTIONS[0];
                                const SelIcon = selected.Icon;
                                return (
                                  <button
                                    type="button"
                                    className="query-select-button"
                                    disabled={retrieverSwitching}
                                    onClick={() => setRetrieverDropdownOpen((prev) => !prev)}
                                  >
                                    <SelIcon size={14} />
                                    <span>{selected.label}</span>
                                    <span className="chevron">▼</span>
                                  </button>
                                );
                              })()}
                              {retrieverDropdownOpen && (
                                <div className="query-select-dropdown left">
                                  <div className="query-select-title">Source</div>
                                  {RETRIEVER_OPTIONS.map((option) => {
                                    const OptIcon = option.Icon;
                                    return (
                                      <div
                                        key={option.value}
                                        className={`query-select-option${option.value === retriever ? " active" : ""}`}
                                        onMouseDown={(e) => {
                                          e.preventDefault();
                                          handleRetrieverChange(option.value);
                                          setRetrieverDropdownOpen(false);
                                        }}
                                      >
                                        <OptIcon size={15} />
                                        <span>{option.label}</span>
                                      </div>
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                            <div className="query-select">
                              {(() => {
                                const selected =
                                  styleOptions.find((o) => o.id === styleId)
                                  || styleOptions[0]
                                  || { id: "wikipedia", display_name: "Wiki" };
                                return (
                                  <button
                                    type="button"
                                    className="query-select-button"
                                    disabled={inputsLocked || isRunning}
                                    onClick={() => setStyleDropdownOpen((prev) => !prev)}
                                  >
                                    <span>{selected.display_name || selected.id}</span>
                                    <span className="chevron">▼</span>
                                  </button>
                                );
                              })()}
                              {styleDropdownOpen && (
                                <div className="query-select-dropdown right">
                                  <div className="query-select-title">Style</div>
                                  {styleOptions.map((option) => (
                                    <div
                                      key={option.id}
                                      className={`query-select-option${option.id === styleId ? " active" : ""}`}
                                      onMouseDown={(e) => {
                                        e.preventDefault();
                                        setStyleId(option.id);
                                        setStyleDropdownOpen(false);
                                      }}
                                      title={
                                        option.outline_style === "fixed_scaffold"
                                          ? "Fixed scaffold: outline sections are predefined."
                                          : "Freeform: outline is generated dynamically from the conversation."
                                      }
                                    >
                                      <span>{option.display_name || option.id}</span>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {latestTopic && (
                <div className="topic-title">{latestTopic}</div>
              )}
              {showStormHistoryBanner && (
                <div style={{ textAlign: "center" }}>
                  <button type="button" className="storm-history-banner" onClick={handleOpenStormHistory}>
                    <span>🧠</span>
                    <span>See BrainSTORMing Process</span>
                  </button>
                </div>
              )}

              {!inputsLocked && showPurpose && (
                <div className="section-card">
                  <h3>What is the purpose? (optional)</h3>
                  <p>Optionally share the motivation and what you hope to achieve with your topic. You can write in any language; leave this blank to skip.</p>
                  <textarea
                    value={writingPurpose}
                    onChange={(e) => setWritingPurpose(e.target.value)}
                    rows={4}
                    style={{
                      width: "100%",
                      borderRadius: 12,
                      border: "1px solid var(--border)",
                      padding: "10px 12px",
                      fontFamily: "inherit",
                    }}
                  />
                  <div style={{ marginTop: 12 }}>
                    <button type="button" onClick={handleStart}>
                      {mode === "Storm" ? "Start AutoPilot" : "Start CoPilot"}
                    </button>
                  </div>
                </div>
              )}

              {isRunning && !showInteraction && (
                <div className="progress">
                  <div className="thinking">
                    Thinking{" "}
                    <span className="dots">
                      <span>.</span>
                      <span>.</span>
                      <span>.</span>
                    </span>
                  </div>
                  <div className="startup-subtitle">
                    {activeArticleMode === "Storm"
                      ? "Start researching the topic by chatting with mutiple LLM experts (may take about 5 minutes or longer)."
                      : "Start researching the topic by chatting with mutiple LLM experts (may take about 5 minutes or longer)."}
                  </div>
                  <div className="activity-log startup-activity-log">
                    <button
                      type="button"
                      className="activity-toggle startup-activity-toggle"
                      aria-expanded={startupActivityExpanded}
                      onClick={() => setStartupActivityExpanded((prev) => !prev)}
                    >
                      <span className="startup-current-summary startup-current-running">
                        {startupCurrentSummary}
                      </span>
                      <span className={`activity-caret${startupActivityExpanded ? " open" : ""}`}>
                        v
                      </span>
                    </button>
                    {startupActivityExpanded && (
                      <ul className="startup-detail-list startup-detail-log">
                        {startupCurrentDetails.map((detail, detailIndex) => (
                          <li key={`startup-detail-${startupCurrentStep}-${detailIndex}`}>
                            {detail}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              )}

              {topics.length > 1 && (
                <div>
                  {topics.slice(0, -1).map((topic, index) => (
                    <div key={`${topic}-${index}`} className="past-topic">
                      {topic}
                    </div>
                  ))}
                </div>
              )}

              {(showInteraction || (showReport && reportText)) && (
                <div className="section-card">
                  {showSegmentedControl && (
                    <div className="segmented-control-wrapper">
                      <div className="segmented-control">
                        <button
                          type="button"
                          className={!showReport ? "active" : ""}
                          onClick={handleShowConversation}
                        >
                          <svg className="segmented-icon" viewBox="0 0 24 24" aria-hidden="true">
                            <path
                              d="M4 5h16a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H9l-4 3v-3H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z"
                              fill="currentColor"
                            />
                          </svg>
                          Conversation
                        </button>
                        <button
                          type="button"
                          className={showReport ? "active" : ""}
                          onClick={handleShowReport}
                        >
                          <svg className="segmented-icon" viewBox="0 0 24 24" aria-hidden="true">
                            <path
                              d="M7 3h7l5 5v12a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1zm7 1.5V9h4.5"
                              fill="currentColor"
                            />
                            <path d="M8.5 12h7M8.5 15h7M8.5 18h4" stroke="currentColor" strokeWidth="1.5" />
                          </svg>
                          Report
                        </button>
                      </div>
                    </div>
                  )}
                {backgroundDiscussionTurns.length > 0 && (
                  <div style={{ marginBottom: 14, textAlign: 'center' }}>
                    <button
                      type="button"
                      onClick={() => setShowBackgroundDiscussion((prev) => !prev)}
                      style={{
                        background: "none",
                        border: "none",
                        color: "var(--accent)",
                        cursor: "pointer",
                        fontWeight: 700,
                        fontSize: "0.95rem",
                        padding: "6px 0",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 6,
                        fontFamily: "inherit",
                      }}
                    >
                      <span>{showBackgroundDiscussion ? "▼" : "▶"}</span>
                      <span>📋 {showBackgroundDiscussion ? "Hide" : "See"} Topic Background Discussion</span>
                    </button>
                    {showBackgroundDiscussion && (
                      <div style={{
                        marginTop: 8,
                        borderLeft: "3px solid #93c5fd",
                        paddingLeft: 12,
                        background: "#f8fbff",
                        borderRadius: 10,
                        padding: "12px 14px",
                      }}>
                        {backgroundDiscussionTurns.map((turn, bgIdx) => {
                          const roleLower = turn.role.toLowerCase();
                          const displayRole = roleLower.includes("moderator")
                            ? "Background Discussion Moderator"
                            : "Background Discussion Expert";
                          const titleColor = roleLower.includes("moderator")
                            ? "#6366f1"
                            : "#0891b2";
                          return (
                            <div
                              key={`bg-${bgIdx}`}
                              className="conversation-card"
                              style={{
                                borderColor: "#c7d2fe",
                                background: "#fafaff",
                                marginBottom: bgIdx < backgroundDiscussionTurns.length - 1 ? 10 : 0,
                              }}
                            >
                              <div className="conversation-title" style={{ color: titleColor }}>
                                {displayRole}
                              </div>
                              <div
                                dangerouslySetInnerHTML={{
                                  __html: renderConversationHtml(turn.utterance || "", citationMap),
                                }}
                              />
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}

                {!showReport && conversationItems.length > 0 &&
                  conversationItems.map((item, index) => {
                    if (item.type === "pending") {
                      const role = item.turn.role || "Participant";
                      const roleLower = role.toLowerCase();
                      const titleColor = getPersonaTitleColor(role);
                      const titleStyle = titleColor ? { color: titleColor } : undefined;
                      const className = roleLower.includes("moderator")
                        ? "conversation-card moderator"
                        : roleLower.includes("general knowledge")
                        ? "conversation-card gkp"
                        : "conversation-card";
                      const visibleSteps = item.turn.steps.slice(0, item.turn.index + 1);
                      const isActivityRole =
                        roleLower.includes("moderator")
                        || roleLower.includes("general knowledge")
                        || isExpertRole(role);
                      const activityExpanded = activityExpandedByTurn[item.turn.id] ?? true;
                      const latestStep = visibleSteps.length
                        ? visibleSteps[visibleSteps.length - 1]
                        : "Waiting for next step";
                      const currentStepIndex = Math.max(
                        0,
                        Math.min(item.turn.index || 0, Math.max(0, item.turn.steps.length - 1))
                      );
                      const currentStepDetailsRaw = Array.isArray(item.turn.detailsByStep?.[currentStepIndex])
                        ? item.turn.detailsByStep[currentStepIndex]
                        : [];
                      const currentStepDetails = currentStepDetailsRaw.length
                        ? currentStepDetailsRaw
                        : ["Collecting detailed log..."];
                      return (
                        <div key={`pending-${item.turn.id}-${index}`} className={className}>
                          <div className="conversation-title" style={titleStyle}>{role}</div>
                          {isExpertRole(role) && activeSection && (
                            <div className="pending-subtitle">Topic: {activeSection}</div>
                          )}
                          {isActivityRole ? (
                            <div className="activity-log">
                              <button
                                type="button"
                                className="activity-toggle"
                                aria-expanded={activityExpanded}
                                onClick={() =>
                                  setActivityExpandedByTurn((prev) => ({
                                    ...prev,
                                    [item.turn.id]: !(prev[item.turn.id] ?? true),
                                  }))
                                }
                              >
                                <span className="activity-current activity-current-running">{latestStep}</span>
                                <span className={`activity-caret${activityExpanded ? " open" : ""}`}>
                                  v
                                </span>
                              </button>
                              {activityExpanded && (
                                <ul className="pending-step-details pending-step-log">
                                  {currentStepDetails.map((detail, detailIndex) => (
                                    <li key={`${item.turn.id}-detail-${currentStepIndex}-${detailIndex}`}>
                                      {detail}
                                    </li>
                                  ))}
                                </ul>
                              )}
                            </div>
                          ) : (
                            <ul className="pending-list">
                              {visibleSteps.map((step, stepIndex) => (
                                <li
                                  key={`${item.turn.id}-step-${stepIndex}`}
                                  className={stepIndex === visibleSteps.length - 1 ? "active" : ""}
                                >
                                  {step}
                                  {stepIndex === visibleSteps.length - 1
                                    && Array.isArray(item.turn.detailsByStep?.[stepIndex])
                                    && item.turn.detailsByStep[stepIndex].length > 0 && (
                                      <ul className="pending-step-details">
                                        {item.turn.detailsByStep[stepIndex].map((detail, detailIndex) => (
                                          <li key={`${item.turn.id}-step-${stepIndex}-detail-${detailIndex}`}>
                                            {detail}
                                          </li>
                                        ))}
                                      </ul>
                                    )}
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      );
                    }
                    if (item.type === "user") {
                      return (
                        <div key={`user-${item.turn.id}-${index}`} className="conversation-card user">
                          <div className="conversation-title">Human feedback</div>
                          <div
                            dangerouslySetInnerHTML={{
                              __html: renderConversationHtml(item.turn.text || "", citationMap),
                            }}
                          />
                        </div>
                      );
                    }
                    const role = item.turn.role || "Participant";
                    const roleLower = role.toLowerCase();
                    // Backend-persisted human feedback turns arrive in
                    // status.conversation with role "You"/"user"/"human ..." so
                    // they flow through this `system` render branch. Treat them
                    // as human-feedback cards (no thumbs / comment
                    // controls) to match the locally-staged user card.
                    const isHumanTurn =
                      roleLower === "you"
                      || roleLower === "user"
                      || roleLower.startsWith("human");
                    const displayRole = isHumanTurn ? "Human feedback" : role;
                    const titleColor = isHumanTurn ? null : getPersonaTitleColor(role);
                    const titleStyle = titleColor ? { color: titleColor } : undefined;
                    const turnIndex = item.turnIndex ?? -1;
                    const turnKey = `persona-${turnIndex}-${role}-${item.turn.utterance || ""}`;
                    const actionState = personaActions[turnKey] || createPersonaActionState();
                    const sectionForTurn = sectionByTurnIndex[turnIndex] || activeSection || "";
                    const selectedLikeCount = THUMBS_UP_REASON_OPTIONS.reduce(
                      (count, option) => count + (actionState.likedReasons?.[option.id] ? 1 : 0),
                      0
                    );
                    const selectedDislikeCount = THUMBS_DOWN_REASON_OPTIONS.reduce(
                      (count, option) => count + (actionState.dislikedReasons?.[option.id] ? 1 : 0),
                      0
                    );
                    const canSubmitLikeFeedback =
                      selectedLikeCount > 0 || Boolean((actionState.likedOther || "").trim());
                    const canSubmitDislikeFeedback =
                      selectedDislikeCount > 0 || Boolean((actionState.dislikedOther || "").trim());
                    const showLike = actionState.vote !== "down";
                    const showDislike = actionState.vote !== "up";
                    const className = isHumanTurn
                      ? "conversation-card user"
                      : roleLower.includes("moderator")
                      ? "conversation-card moderator"
                      : roleLower.includes("general knowledge")
                      ? "conversation-card gkp"
                      : "conversation-card";
                    const focusedSectionName = !isHumanTurn && roleLower.includes("moderator")
                      ? extractSectionNameFromModeratorUtterance(item.turn.utterance || "")
                      : null;
                    const focusedSectionKey = focusedSectionName
                      ? slugifyHeading(focusedSectionName)
                      : null;
                    const focusedSectionParagraphs = focusedSectionKey
                      ? ensureTwoSectionParagraphs(
                          focusedSectionName,
                          reportSectionParagraphMap[focusedSectionKey]
                            || mindMapSectionParagraphMap[focusedSectionKey]
                            || []
                        )
                      : [];
                    return (
                      <div key={`${role}-${index}`} className={className}>
                        <div className="conversation-title" style={titleStyle}>{displayRole}</div>
                        <div
                          dangerouslySetInnerHTML={{
                            __html: renderConversationHtml(item.turn.utterance || "", citationMap),
                          }}
                        />
                        {focusedSectionParagraphs.length > 0 && (
                          <div className="moderator-section-brief">
                            {focusedSectionParagraphs.map((paragraph, paragraphIndex) => (
                              <p
                                key={`${turnKey}-section-brief-${paragraphIndex}`}
                                dangerouslySetInnerHTML={{
                                  __html: renderConversationHtml(paragraph, citationMap),
                                }}
                              />
                            ))}
                          </div>
                        )}
                        {!isHumanTurn && !roleLower.includes("guest") && (
                          <div className="persona-action-area">
                            <div className="persona-actions">
                              {showLike && (
                              <button
                                type="button"
                                title="Like"
                                className={`persona-action ${actionState.vote === "up" ? "active-up" : ""}`}
                                onClick={() => handlePersonaVote(turnKey, "up")}
                                >
                                  &#128077;
                                </button>
                              )}
                              {showDislike && (
                                <button
                                  type="button"
                                  title="Dislike"
                                  className={`persona-action ${actionState.vote === "down" ? "active-down" : ""}`}
                                  onClick={() => handlePersonaVote(turnKey, "down")}
                                >
                                  &#128078;
                                </button>
                              )}
                              <button
                                type="button"
                                title="Comment"
                                className="persona-action"
                                onClick={() => handlePersonaCommentToggle(turnKey)}
                              >
                                &#128221;
                              </button>
                              </div>
                            {actionState.vote === "up" && actionState.feedbackPanelVisible && (
                              <div className="thumbup-feedback-panel">
                                <div className="thumbup-feedback-title">
                                  What did you like about this response?
                                </div>
                                <div className="thumbup-feedback-options">
                                  {THUMBS_UP_REASON_OPTIONS.map((option) => (
                                    <label key={`${turnKey}-${option.id}`} className="thumbup-feedback-option">
                                      <input
                                        type="checkbox"
                                        checked={Boolean(actionState.likedReasons?.[option.id])}
                                        onChange={() => handlePersonaLikeReasonToggle(turnKey, option.id)}
                                      />
                                      <span>{option.label}</span>
                                    </label>
                                  ))}
                                  <label className="thumbup-feedback-option thumbup-feedback-other">
                                    <span>Other:</span>
                                    <input
                                      type="text"
                                      value={actionState.likedOther || ""}
                                      onChange={(e) => handlePersonaLikeOtherChange(turnKey, e.target.value)}
                                      placeholder="Add your note"
                                    />
                                  </label>
                                </div>
                                <div className="thumbup-feedback-actions">
                                  <button
                                    type="button"
                                    disabled={!canSubmitLikeFeedback || feedbackReportUpdating}
                                    onClick={() =>
                                      handlePersonaLikeSubmit({
                                        turnKey,
                                        role,
                                        sectionName: sectionForTurn,
                                      })
                                    }
                                  >
                                    Submit
                                  </button>
                                </div>
                              </div>
                            )}
                            {actionState.vote === "down" && actionState.feedbackPanelVisible && (
                              <div className="thumbdown-feedback-panel">
                                <div className="thumbdown-feedback-title">
                                  What went wrong?
                                </div>
                                <div className="thumbdown-feedback-options">
                                  {THUMBS_DOWN_REASON_OPTIONS.map((option) => (
                                    <label key={`${turnKey}-${option.id}`} className="thumbdown-feedback-option">
                                      <input
                                        type="checkbox"
                                        checked={Boolean(actionState.dislikedReasons?.[option.id])}
                                        onChange={() => handlePersonaDislikeReasonToggle(turnKey, option.id)}
                                      />
                                      <span>{option.label}</span>
                                    </label>
                                  ))}
                                  <label className="thumbdown-feedback-option thumbdown-feedback-other">
                                    <span>Other:</span>
                                    <input
                                      type="text"
                                      value={actionState.dislikedOther || ""}
                                      onChange={(e) => handlePersonaDislikeOtherChange(turnKey, e.target.value)}
                                      placeholder="Add your note"
                                    />
                                  </label>
                                </div>
                                <div className="thumbdown-feedback-actions">
                                  <button
                                    type="button"
                                    disabled={!canSubmitDislikeFeedback || feedbackReportUpdating}
                                    onClick={() =>
                                      handlePersonaDislikeSubmit({
                                        turnKey,
                                        role,
                                        sectionName: sectionForTurn,
                                      })
                                    }
                                  >
                                    Submit
                                  </button>
                                </div>
                              </div>
                            )}
                            {actionState.editing && (
                              <div className="persona-comment">
                                <input
                                  value={actionState.draft || ""}
                                  onChange={(e) => handlePersonaCommentChange(turnKey, e.target.value)}
                                  placeholder="Add a comment"
                                />
                                <button
                                  type="button"
                                  disabled={!actionState.commentTouched || !(actionState.draft || "").trim()}
                                  onClick={() => handlePersonaCommentSubmit(turnKey)}
                                >
                                  Submit
                                </button>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}

                  {!showReport && shouldShowDecisionCard && !(continueLoading && pendingSystemTurn) && (
                    <div className="decision-card">
                      <div className="decision-actions">
                        {continueLoading ? (
                          pendingSystemTurn ? null : (
                          <button
                            type="button"
                            className="loading"
                            disabled
                          >
                            <span className="loading-copy running-copy">
                              Running the next persona, it may take few seconds
                              {" "}
                              <span className="dots" aria-hidden="true">
                                <span>.</span>
                                <span>.</span>
                                <span>.</span>
                              </span>
                            </span>
                          </button>
                          )
                        ) : isUpdatingPhase || waitingForInitialContext ? (
                          <div className="decision-updating">
                            <span className="loading-copy updating-copy">
                              Updating Mind map and the report ...
                            </span>
                          </div>
                        ) : !status?.waiting_for_input ? (
                          <div className="decision-updating">
                            <span className="loading-copy updating-copy">
                              Waiting for the next conversation turn ...
                            </span>
                          </div>
                        ) : (
                          <>
                            <button
                              type="button"
                              onClick={handleContinueConversation}
                              disabled={!status?.waiting_for_input}
                            >
                              Continue
                            </button>
                            {mode === "Co-Storm" && (
                              <div className="query-select decision-source-select">
                                {(() => {
                                  const selected =
                                    RETRIEVER_OPTIONS.find((o) => o.value === retriever)
                                    || RETRIEVER_OPTIONS[0];
                                  const SelIcon = selected.Icon;
                                  return (
                                    <button
                                      type="button"
                                      className="query-select-button"
                                      disabled={retrieverSwitching}
                                      onClick={() =>
                                        setDecisionRetrieverDropdownOpen((prev) => !prev)
                                      }
                                    >
                                      <SelIcon size={14} />
                                      <span>{selected.label}</span>
                                      <span className="chevron">▼</span>
                                    </button>
                                  );
                                })()}
                                {decisionRetrieverDropdownOpen && (
                                  <div className="query-select-dropdown left">
                                    <div className="query-select-title">Source</div>
                                    {RETRIEVER_OPTIONS.map((option) => {
                                      const OptIcon = option.Icon;
                                      return (
                                        <div
                                          key={option.value}
                                          className={`query-select-option${option.value === retriever ? " active" : ""}`}
                                          onMouseDown={(e) => {
                                            e.preventDefault();
                                            handleRetrieverChange(option.value);
                                            setDecisionRetrieverDropdownOpen(false);
                                          }}
                                        >
                                          <OptIcon size={15} />
                                          <span>{option.label}</span>
                                        </div>
                                      );
                                    })}
                                  </div>
                                )}
                              </div>
                            )}
                          </>
                        )}
                      </div>
                    </div>
                  )}

                  {showReport && reportText && (
                    <div className="report" dangerouslySetInnerHTML={{ __html: reportHtml }} />
                  )}
                </div>
              )}

            </div>
          )}
          {confirmDialog.open && (
            <div className="confirm-modal-backdrop" onClick={handleConfirmDialogCancel}>
              <div className="confirm-modal" onClick={(e) => e.stopPropagation()}>
                <h4>A session is still running</h4>
                <p>
                  {confirmDialog.actionType === "open_library"
                    ? "Opening this saved article/session will stop and archive the current running session. Continue?"
                    : "Starting a new session will stop and archive the current running session. Continue?"}
                </p>
                <div className="confirm-modal-actions">
                  <button
                    type="button"
                    onClick={handleConfirmDialogCancel}
                    disabled={confirmActionLoading}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="danger"
                    onClick={handleConfirmDialogConfirm}
                    disabled={confirmActionLoading}
                  >
                    {confirmActionLoading
                      ? "Processing..."
                      : confirmDialog.actionType === "open_library"
                      ? "Terminate & Open"
                      : "Terminate & Start New Session"}
                  </button>
                </div>
              </div>
            </div>
          )}
          {stormHistoryOpen && (
            <div className="storm-history-modal-backdrop" onClick={() => setStormHistoryOpen(false)}>
              <div className="storm-history-modal" onClick={(e) => e.stopPropagation()}>
                <div className="storm-history-modal-header">
                  <h3>BrainSTORMing Process</h3>
                  <button type="button" onClick={() => setStormHistoryOpen(false)}>Close</button>
                </div>
                {stormHistoryLoading ? (
                  <p>Loading brainstorming history...</p>
                ) : stormHistoryError ? (
                  <p>{typeof stormHistoryError === "string" ? stormHistoryError : JSON.stringify(stormHistoryError)}</p>
                ) : stormHistoryByExpert.length === 0 ? (
                  <p>No BrainSTORMing history found.</p>
                ) : (
                  <div>
                    <div className="storm-history-tabs">
                      {stormHistoryByExpert.map((group) => (
                        <button
                          key={`storm-history-tab-${group.expertName}`}
                          type="button"
                          className={`storm-history-tab ${
                            activeStormHistoryExpert?.expertName === group.expertName ? "active" : ""
                          }`}
                          onClick={() => setStormHistoryActiveExpert(group.expertName)}
                        >
                          {group.expertName}
                        </button>
                      ))}
                    </div>
                    {activeStormHistoryExpert && (
                      <>
                        <div className="storm-history-role-description">
                          <strong>The editor will focus on:</strong>{" "}
                          {activeStormHistoryExpert.expertDescription || "Core topic analysis and synthesis."}
                        </div>
                        {activeStormHistoryExpert.entries.map((item, index) => (
                          <div
                            key={`storm-history-${activeStormHistoryExpert.expertName}-${index}`}
                            className="storm-history-item"
                          >
                            <div className="storm-history-role">{activeStormHistoryExpert.expertName}</div>
                            <div><span className="storm-history-label">Question:</span> {item.question || "N/A"}</div>
                            <div style={{ marginTop: 6 }}>
                              <span className="storm-history-label">Answer:</span> {item.answer || "N/A"}
                            </div>
                          </div>
                        ))}
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </main>
        {showPinnedInput && (
          <form className="pinned-input" onSubmit={handleSendFeedback}>
            <div className="pinned-input-field">
              <input
                value={feedbackInput}
                onChange={(e) => setFeedbackInput(e.target.value)}
                placeholder={
                  waitingForUser && !isUpdatingPhase && !continueLoading && !waitingForInitialContext
                    ? "Join the conversation"
                    : "Wait for the current turn to finish"
                }
                disabled={!waitingForUser || isUpdatingPhase || continueLoading || waitingForInitialContext}
              />
              {mode === "Co-Storm" && (
                <div className="query-select pinned-input-source">
                  {(() => {
                    const selected =
                      RETRIEVER_OPTIONS.find((o) => o.value === retriever)
                      || RETRIEVER_OPTIONS[0];
                    const SelIcon = selected.Icon;
                    return (
                      <button
                        type="button"
                        className="query-select-button"
                        disabled={retrieverSwitching}
                        onClick={() =>
                          setPinnedRetrieverDropdownOpen((prev) => !prev)
                        }
                      >
                        <SelIcon size={14} />
                        <span>{selected.label}</span>
                        <span className="chevron">▼</span>
                      </button>
                    );
                  })()}
                  {pinnedRetrieverDropdownOpen && (
                    <div
                      className="query-select-dropdown right"
                      style={{ bottom: "calc(100% + 6px)", top: "auto" }}
                    >
                      <div className="query-select-title">Source</div>
                      {RETRIEVER_OPTIONS.map((option) => {
                        const OptIcon = option.Icon;
                        return (
                          <div
                            key={option.value}
                            className={`query-select-option${option.value === retriever ? " active" : ""}`}
                            onMouseDown={(e) => {
                              e.preventDefault();
                              handleRetrieverChange(option.value);
                              setPinnedRetrieverDropdownOpen(false);
                            }}
                          >
                            <OptIcon size={15} />
                            <span>{option.label}</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
            <button type="submit" disabled={!waitingForUser || isUpdatingPhase || continueLoading || waitingForInitialContext}>Send</button>
          </form>
        )}
      </div>
    </div>
  );
}




