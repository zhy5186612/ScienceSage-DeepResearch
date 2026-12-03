"""Aggregate judgments + run metadata into paper tables (results/*.csv, results/tables.md). Plan v6.

Plan v7 sections: run statistics (incl. visual elements and grounding fetch rate), E2 structure, rubric (overall = mean
of relevance, goal alignment, coverage, organization, breadth; headline = first three), paired rubric tests (incl.
ScienceSage v2 vs v1), JTBD rubric, verifiability (citation precision, full-support recall, credible-support rate,
uncited claim share), pairwise outcomes (both orders; a win needs both), length-controlled win rates, per-1,000-word
density next to length, position bias, inter-judge agreement, rendered-view judging.
Usage: python3 -I code/aggregate.py
  AGG_EXCLUDE=<file of run ids> AGG_RES=results/<name> python3 -I code/aggregate.py   # drop listed runs (and their pairs)
"""
import json, os, re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs_index import COND_DIR, JUDGE_RESULTS, LABEL, RUNS  # noqa: E402

EV = Path(__file__).resolve().parents[1]
RES = EV / os.environ.get("AGG_RES", "results"); RES.mkdir(parents=True, exist_ok=True)
J = JUDGE_RESULTS
EXCLUDE = set(l.strip() for l in open(EV / os.environ["AGG_EXCLUDE"]) if l.strip()) if os.environ.get("AGG_EXCLUDE") else set()
RNG = np.random.default_rng(7)
SCAFFOLD = ["executive summary", "category & market context", "consumer segments", "jobs-to-be-done", "pain points", "competitive landscape", "strategic implications"]
PAPER_DOM = re.compile(r"(doi\.org|openalex|semanticscholar|pubmed|ncbi\.nlm|sciencedirect|springer|wiley|mdpi|nature\.com|acs\.org|arxiv|tandfonline|sagepub|frontiersin|plos|oup\.com|cell\.com|researchgate|ieee|acm\.org|biorxiv|medrxiv|jstor|rsc\.org|scielo|europepmc|elsevier|karger|thieme|bmj|jamanetwork|nih\.gov)")
# Plan v7 rubric: headline = relevance, goal alignment, coverage; secondary = organization, breadth. The overall score
# is the mean of the five. (v6 criteria such as accuracy or novelty are ignored if present in old judgments.)
HEADLINE = ["relevance", "goal_alignment", "coverage"]
CORE = HEADLINE + ["organization", "breadth"]
# rubric comparisons: (label, cond A, cond B); conds are run_index keys (folder names)
COMPARISONS = [("V1 ScienceSage v2 vs v1", "Auto", "AutoV1"), ("E1 Auto vs Web", "Auto", "Web"), ("E1 Auto vs Paper", "Auto", "Paper"), ("E1 Auto vs Patent", "Auto", "Patent"),
               ("E1 Auto vs SLR", "Auto", "SLR"), ("E2 JTBD vs Wiki", "JTBDbyConsumer", "Auto"),
               ("E3 ScienceSage vs STORM", "Auto", "storm_upstream"), ("E5 ScienceSage vs Gemini agent", "Auto", "gemini_quickstart"),
               ("E35 STORM vs Gemini agent", "storm_upstream", "gemini_quickstart"), ("E4 sim. user vs no feedback", "simuser", "nofeedback"),
               ("E6 Free vs Wiki", "Free", "Auto"), ("E6J Free vs JTBD", "Free", "JTBDbyConsumer"),
               ("E6S Free vs STORM", "Free", "storm_upstream"), ("E6G Free vs Gemini agent", "Free", "gemini_quickstart"),
               ("E6C CoPilot Free vs Wiki (sim. user)", "FreeCoPilot", "simuser")]


def rid(cond, tid):
    return f"{COND_DIR.get(cond, cond)}/{tid}"


def excluded(r):
    if "A_cond" in r:
        return rid(r["A_cond"], r["topic_id"]) in EXCLUDE or rid(r["B_cond"], r["topic_id"]) in EXCLUDE
    cond = "Auto" if r.get("cond") == "wikipedia" else r.get("cond")
    return rid(cond, r["topic_id"]) in EXCLUDE


def jl(name):
    p = J / f"{name}.jsonl"
    return [r for r in (json.loads(l) for l in open(p)) if not excluded(r)] if p.exists() else []


def boot_ci(x, n=2000):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    m = [RNG.choice(x, len(x)).mean() for _ in range(n)]
    return (x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5))


def fmt(t):
    return "n/a" if np.isnan(t[0]) else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def source_type(u):
    if u.startswith("unresolved://"):
        return "web"
    if "patent" in u:
        return "patent"
    if not u.startswith("http"):
        return "internal"
    return "paper" if PAPER_DOM.search(u) else "web"


def visual_counts(text):
    tables = len(re.findall(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", text, re.M))
    mermaid = len(re.findall(r"```mermaid", text))
    blocks = re.findall(r"\$\$(.+?)\$\$", text, re.S) + re.findall(r"\\\[(.+?)\\\]", text, re.S) + \
        re.findall(r"\\\((.+?)\\\)", text, re.S) + re.findall(r"(?<![\$\w])\$([^$\n]{1,120}?)\$(?!\d)", text)
    math = sum(1 for b in blocks if re.search(r"\\[a-zA-Z]+|[\^_=]", b))  # LaTeX commands / sub-/superscripts: not currency
    return tables, mermaid, math


def grounding_fetch(d):
    """(grounding sources, of which pages fetched) from url_to_info.json meta written by GeminiGroundingRM."""
    p = next(iter(sorted(d.rglob("url_to_info.json"))), None)
    if not p:
        return 0, 0
    infos = (json.load(open(p)).get("url_to_info") or {}).values()
    g = [i.get("meta") or {} for i in infos if (i.get("meta") or {}).get("backend") == "gemini_grounding"]
    return len(g), sum(1 for m in g if m.get("page_fetched"))


def run_table():
    rows = []
    for d in RUNS.glob("[EV]*/*/*"):
        if not (d / "report_norm.md").exists() or "/".join(d.parts[-3:]) in EXCLUDE:
            continue
        nm = json.load(open(d / "norm_meta.json"))
        meta = json.load(open(d / "run_meta.json")) if (d / "run_meta.json").exists() else json.load(open(d / "meta.json"))
        ev = json.load(open(d / "evidence.json"))
        types = defaultdict(int)
        for v in ev.values():
            types[source_type(v["url"])] += 1
        u = meta.get("usage") or {}
        norm = (d / "report_norm.md").read_text()
        txt = norm.lower()
        heads = [h.strip("# ").strip() for h in re.findall(r"^#{1,2} .*$", txt, re.M)]
        tables, mermaid, math = visual_counts(norm)
        rm = json.load(open(d / "render" / "render_meta.json")) if (d / "render" / "render_meta.json").exists() else {}
        g_total, g_fetched = grounding_fetch(d)
        rows.append({"exp": d.parts[-3], "cond": d.parts[-2], "topic_id": d.name, "words": nm["words"], "n_refs": nm["n_refs"],
                     "n_cited_sentences": nm.get("n_cited_sentences", 0),
                     "unique_domains": nm["unique_domains"], "n_paper": types["paper"], "n_patent": types["patent"],
                     "n_web": types["web"], "n_internal": types["internal"], "n_source_types": sum(1 for v in types.values() if v),
                     "seconds": meta.get("seconds"), "tokens": (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0),
                     "tables": tables, "mermaid": mermaid, "math": math,
                     "mermaid_rendered": rm.get("mermaid_ok"), "mermaid_render_total": rm.get("mermaid_total"),
                     "grounding_sources": g_total, "grounding_pages_fetched": g_fetched,
                     "scaffold_sections": sum(1 for s in SCAFFOLD if any(s.split(" &")[0] in h for h in heads)),
                     "job_statements": len(re.findall(r"when [^.\n]{3,200}?,\s*i want [^.\n]{3,200}?,?\s*so (?:that )?i can", txt))})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "runs.csv", index=False)
    return df


def consistent_outcomes(pw):
    """Per (exp, topic, A_cond, B_cond, judge): A/B if both orders agree, else tie. Also order stats."""
    g = defaultdict(dict)
    for r in pw:
        g[(r["exp"], r["topic_id"], r["A_cond"], r["B_cond"], r["judge"])][r["order"]] = r
    out = []
    for k, v in g.items():
        if "AB" not in v or "BA" not in v:
            continue
        a, b = v["AB"]["winner"], v["BA"]["winner"]
        out.append({"exp": k[0], "topic_id": k[1], "A_cond": k[2], "B_cond": k[3], "judge": k[4],
                    "outcome": a if a == b else "tie", "order_consistent": a == b,
                    "first_wins": [x["position_winner"] for x in (v["AB"], v["BA"])]})
    return pd.DataFrame(out)


def cohen_kappa(x, y):
    cats = sorted(set(x) | set(y)); n = len(x)
    if n == 0:
        return np.nan
    po = sum(1 for a, b in zip(x, y) if a == b) / n
    pe = sum((list(x).count(c) / n) * (list(y).count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def lc_win_rate(g, words):
    """Length-controlled win rate of A over B (decisive pairs only): logistic regression of P(A wins) on
    log(words_A / words_B); the LC win rate is the fitted probability at equal length (AlpacaEval-2-LC style)."""
    d = g[g.outcome != "tie"].copy()
    if len(d) < 8:
        return np.nan, np.nan, len(d)
    d["x"] = [np.log(words.get((r.A_cond, r.topic_id), np.nan) / words.get((r.B_cond, r.topic_id), np.nan)) for r in d.itertuples()]
    d = d.dropna(subset=["x"])
    y = (d.outcome == "A").astype(float).values
    if y.min() == y.max():
        return float(y.mean()), np.nan, len(d)
    try:
        b0, b1 = logit_fit(d["x"].values, y)
        return float(1 / (1 + np.exp(-b0))), float(b1), len(d)
    except (np.linalg.LinAlgError, FloatingPointError):
        return np.nan, np.nan, len(d)


def logit_fit(x, y, iters=50):
    """Two-parameter logistic regression P(y=1) = sigmoid(b0 + b1 x) by Newton-Raphson (no statsmodels needed)."""
    X = np.column_stack([np.ones_like(x), x]).astype(float)
    b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b)))
        grad = X.T @ (y - p)
        hess = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    if not np.all(np.isfinite(b)) or np.abs(b).max() > 30:  # (quasi-)separation: no finite MLE
        raise FloatingPointError("separation")
    return b


def pairwise_tables(pw, words, title):
    md = []
    co = consistent_outcomes(pw)
    if not len(co):
        return md, co
    rows = []
    for (exp, a, b, j), g in co.groupby(["exp", "A_cond", "B_cond", "judge"]):
        n = len(g); wa, wb = int((g.outcome == "A").sum()), int((g.outcome == "B").sum())
        lc, slope, n_lc = lc_win_rate(g, words)
        rows.append({"exp": exp, "A": LABEL.get(a, a), "B": LABEL.get(b, b), "judge": j, "n": n,
                     "A_win%": round(100 * wa / n, 1), "tie%": round(100 * (n - wa - wb) / n, 1), "B_win%": round(100 * wb / n, 1),
                     "sign_p": round(binomtest(wa, wa + wb).pvalue, 4) if wa + wb else np.nan,
                     "LC_A_win%(decisive)": round(100 * lc, 1) if not np.isnan(lc) else np.nan,
                     "raw_A_win%(decisive)": round(100 * wa / (wa + wb), 1) if wa + wb else np.nan,
                     "length_slope": round(slope, 2) if not np.isnan(slope) else np.nan,
                     "order_consistency%": round(100 * g.order_consistent.mean(), 1)})
    md += [f"## {title} (a win requires winning in both orders; otherwise tie)\n", pd.DataFrame(rows).to_markdown(index=False), "",
           "LC = length-controlled: P(A wins | equal length) from a logistic regression on log(words_A/words_B), decisive pairs only; "
           "length_slope > 0 means the judge favours the longer report.\n"]
    pos = pd.DataFrame(pw)
    pos = pos[pos.position_winner != "tie"]
    pb = pos.groupby("judge").position_winner.apply(lambda s: round(100 * (s == "first").mean(), 1))
    md += ["Position bias: share of non-tie single-order verdicts won by the report shown first (50% = no bias)\n",
           pb.to_frame("first_position_win%").to_markdown(), ""]
    piv = co.pivot_table(index=["exp", "topic_id", "A_cond", "B_cond"], columns="judge", values="outcome", aggfunc="first").dropna()
    if piv.shape[1] == 2 and len(piv):
        k = cohen_kappa(list(piv.iloc[:, 0]), list(piv.iloc[:, 1]))
        agree = (piv.iloc[:, 0] == piv.iloc[:, 1]).mean()
        md += [f"Inter-judge agreement on pair outcomes: raw {100 * agree:.1f}%, Cohen's kappa {k:.2f} (n={len(piv)})\n"]
    return md, co


DIAG_CONDS = ["Auto", "Free", "AutoV1", "storm_upstream", "gemini_quickstart"]
FEATURES = ["log_words", "bullet_share", "bold_per_kw", "headings", "tables", "numbers_per_kw", "refs"]


def format_features(text):
    """Surface format of a report (body without the reference list), for the style-controlled regression."""
    body = re.split(r"\n#+\s*References", text)[0]
    lines = [l for l in body.splitlines() if l.strip()]
    words = max(1, len(body.split()))
    return {"log_words": np.log(words), "headings": sum(l.lstrip().startswith("#") for l in lines),
            "bullet_share": sum(bool(re.match(r"\s*([-*•]|\d+\.)\s", l)) for l in lines) / max(1, len(lines)),
            "bold_per_kw": 1000 * body.count("**") / 2 / words,
            "tables": len(re.findall(r"^\|[-: |]+\|$", body, re.M)),
            # numerals in the text, excluding citation markers such as [12], [3][4] or [5-7]
            "numbers_per_kw": 1000 * len(re.findall(r"\b\d+(?:\.\d+)?%?", re.sub(r"\[\d+(?:\s*[,\u2013-]\s*\d+)*\]", " ", body))) / words,
            "refs": len(set(re.findall(r"\[(\d+)\]", body)))}


def judge_diagnostics(pw, rub, cit):
    """Why do the judges prefer a system? (1) per-criterion pairwise verdicts; (2) rubric vs verifiability correlation;
    (3) rubric gap vs ScienceSage Auto with and without controls for surface format (cf. style control in Chatbot Arena)."""
    from scipy.stats import spearmanr
    md = ["## Judge diagnostics\n"]
    if pw:
        rows = []
        for r in pw:
            for k, v in (r.get("criteria") or {}).items():
                side = "tie" if v not in ("1", "2") else (("A" if v == "1" else "B") if r["order"] == "AB" else ("B" if v == "1" else "A"))
                rows.append({"exp": r["exp"], "A": LABEL.get(r["A_cond"], r["A_cond"]), "B": LABEL.get(r["B_cond"], r["B_cond"]),
                             "judge": r["judge"], "criterion": k, "side": side})
        if rows:
            t = pd.DataFrame(rows).groupby(["exp", "A", "B", "criterion", "judge"]).side.value_counts(normalize=True).unstack().fillna(0)
            t = (100 * t).round(0)
            t.to_csv(RES / "pairwise_criteria.csv")
            md += ["### Per-criterion pairwise verdicts (% of single-order verdicts won by A / B / tie)\n", t.to_markdown(), ""]
    if not rub:
        return md
    r = pd.DataFrame([{"cond": x["cond"], "topic_id": x["topic_id"], "judge": x["judge"],
                       "core": np.mean([v for k, v in x["scores"].items() if k in CORE])} for x in rub if x["cond"] in DIAG_CONDS])
    c = pd.DataFrame([x for x in cit if x.get("n_claims") and x["cond"] in DIAG_CONDS]) if cit else pd.DataFrame()
    if len(c):
        m = r.merge(c[["cond", "topic_id", "judge", "precision", "recall_full"]], on=["cond", "topic_id", "judge"])
        rows = []
        for k in ("precision", "recall_full"):
            g = m.dropna(subset=[k])
            rows.append({"metric": k, "scope": "all systems", "rho": round(spearmanr(g.core, g[k]).correlation, 2), "n": len(g)})
            for cond, gg in g.groupby("cond"):
                if len(gg) > 8:
                    rows.append({"metric": k, "scope": LABEL.get(cond, cond), "rho": round(spearmanr(gg.core, gg[k]).correlation, 2), "n": len(gg)})
        t = pd.DataFrame(rows); t.to_csv(RES / "rubric_vs_verifiability.csv", index=False)
        md += ["### Rubric (5-criterion mean) vs verifiability: Spearman rho per report x judge\n", t.to_markdown(index=False), ""]
    feats = []
    for cond in DIAG_CONDS:
        for tid in r[r.cond == cond].topic_id.unique():
            f = RUNS / COND_DIR[cond] / tid / "report_norm.md"
            if f.exists():
                feats.append({"cond": cond, "topic_id": tid, **format_features(f.read_text())})
    if not feats:
        return md
    F = pd.DataFrame(feats)
    md += ["### Surface format (median per report)\n",
           F.groupby("cond")[FEATURES].median().rename(index=lambda x: LABEL.get(x, x)).round(2).to_markdown(), ""]
    d = r.merge(F, on=["cond", "topic_id"])
    rows = []
    for judge, g in d.groupby("judge"):
        for controls in ([], FEATURES):
            X = pd.get_dummies(g.cond, dtype=float).drop(columns="Auto", errors="ignore")
            if controls:
                Z = (g[controls] - g[controls].mean()) / g[controls].std().replace(0, 1)
                X = pd.concat([X, Z.fillna(0)], axis=1)
            X.insert(0, "const", 1.0)
            b, *_ = np.linalg.lstsq(X.values, g.core.values, rcond=None)
            resid = g.core.values - X.values @ b
            row = {"judge": judge, "controls": "format" if controls else "none",
                   "R2": round(1 - (resid ** 2).sum() / ((g.core - g.core.mean()) ** 2).sum(), 2)}
            row.update({f"gap {LABEL.get(k, k)}": round(v, 2) for k, v in zip(X.columns, b) if k in DIAG_CONDS})
            rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(RES / "style_control.csv", index=False)
    md += ["### Rubric gap vs ScienceSage (Auto), OLS per judge, without and with format controls (z-scored features above)\n",
           t.to_markdown(index=False), ""]
    return md


def main():
    md = ["# Evaluation results, plan v6 (auto-generated by code/aggregate.py)\n"]
    runs = run_table()
    words = {}
    if len(runs):
        for r in runs.itertuples():
            words[(r.cond, r.topic_id)] = r.words
        agg = runs.groupby(["exp", "cond"]).agg(n=("topic_id", "count"), words=("words", "median"), refs=("n_refs", "median"),
                                                 domains=("unique_domains", "median"), source_types=("n_source_types", "mean"),
                                                 paper=("n_paper", "mean"), patent=("n_patent", "mean"), web=("n_web", "mean"),
                                                 internal=("n_internal", "mean"), minutes=("seconds", lambda s: np.median(s) / 60),
                                                 ktokens=("tokens", lambda s: np.median(s) / 1000)).round(2)
        agg.to_csv(RES / "runs_summary.csv"); md += ["## Run statistics (medians; source counts are means)\n", agg.to_markdown(), ""]
        vis = runs.groupby(["exp", "cond"]).agg(
            reports_with_table=("tables", lambda s: int((s > 0).sum())), tables=("tables", "median"),
            reports_with_mermaid=("mermaid", lambda s: int((s > 0).sum())), mermaid=("mermaid", "median"),
            reports_with_math=("math", lambda s: int((s > 0).sum())), math=("math", "median"),
            mermaid_render_ok=("mermaid_rendered", lambda s: s.sum()), mermaid_rendered_of=("mermaid_render_total", lambda s: s.sum()))
        md += ["## Visual elements (counts per report; medians; render check on E1/Auto, E3, E5)\n", vis.to_markdown(), ""]
        dens = runs.assign(k=runs.words / 1000).groupby(["exp", "cond"]).apply(lambda g: pd.Series({
            "cited_sentences_per_1k": (g.n_cited_sentences / g.k).median(), "refs_per_1k": (g.n_refs / g.k).median(),
            "domains_per_1k": (g.unique_domains / g.k).median(),
            "visuals_per_1k": ((g.tables + g.mermaid + g.math) / g.k).median()})).round(2)
        md += ["## Density per 1,000 words (medians)\n", dens.to_markdown(), ""]
        gr = runs[runs.grounding_sources > 0].groupby(["exp", "cond"]).agg(
            runs=("topic_id", "count"), grounding_sources=("grounding_sources", "sum"), pages_fetched=("grounding_pages_fetched", "sum"))
        if len(gr):
            gr["fetched%"] = (100 * gr.pages_fetched / gr.grounding_sources).round(1)
            md += ["## Gemini-grounding sources (ScienceSage / STORM url_to_info): pages fetched vs grounding-segment fallback\n", gr.to_markdown(), ""]
        e2 = pd.concat([runs[(runs.exp == "E2")].assign(style="JTBD"),
                        runs[(runs.exp == "E1") & (runs.cond == "Auto") & runs.topic_id.isin(runs[runs.exp == "E2"].topic_id)].assign(style="Wiki")])
        if len(e2):
            md += ["## E2 JTBD structural compliance (mean per report; 7 scaffold sections max)\n",
                   e2.groupby("style")[["scaffold_sections", "job_statements", "words"]].mean().round(2).to_markdown(), ""]

    rub = jl("rubric")
    if rub:
        rows = [{"exp": r["exp"], "cond": r["cond"], "topic_id": r["topic_id"], "judge": r["judge"], "crit": c, "score": s}
                for r in rub for c, s in r["scores"].items()]
        df = pd.DataFrame(rows); df.to_csv(RES / "rubric_long.csv", index=False)
        ov = df[df.crit.isin(CORE)].groupby(["exp", "cond", "topic_id", "judge"]).score.mean().reset_index()
        tab = ov.groupby(["exp", "cond", "judge"]).score.apply(lambda s: fmt(boot_ci(s))).unstack("judge")
        md += ["## Rubric overall (mean of relevance, goal alignment, coverage, organization, breadth; 1-5) with bootstrap 95% CI\n", tab.to_markdown(), ""]
        hl = df[df.crit.isin(HEADLINE)].groupby(["exp", "cond", "topic_id", "judge"]).score.mean().reset_index()
        md += ["## Rubric headline (mean of relevance, goal alignment, coverage; 1-5) with bootstrap 95% CI\n",
               hl.groupby(["exp", "cond", "judge"]).score.apply(lambda s: fmt(boot_ci(s))).unstack("judge").to_markdown(), ""]
        crit = df[df.crit.isin(CORE)].groupby(["exp", "cond", "crit"]).score.mean().unstack("crit").round(2)
        md += ["## Rubric per criterion (both judges pooled)\n", crit.to_markdown(), ""]
        piv = ov.pivot_table(index=["exp", "cond", "topic_id"], columns="judge", values="score").dropna()
        if len(piv) > 3 and piv.shape[1] == 2:
            rho = spearmanr(piv.iloc[:, 0], piv.iloc[:, 1])
            md += [f"Inter-judge Spearman rho on per-report core overall: {rho.correlation:.2f} (n={len(piv)}, p={rho.pvalue:.3g})\n"]
        by = {c: g.set_index(["topic_id", "judge"]).score for c, g in ov.groupby("cond")}
        tests = []
        for label, a, b in COMPARISONS:
            if a not in by or b not in by:
                continue
            idx = by[a].index.intersection(by[b].index)
            if len(idx) < 5:
                continue
            d = (by[a][idx] - by[b][idx]).values
            row = {"comparison": label, "n_pairs(topic x judge)": len(idx), "overall_mean_diff": round(d.mean(), 3),
                   "overall_wilcoxon_p": wilcoxon(d).pvalue if np.any(d != 0) else 1.0}
            tests.append(row)
        if tests:
            md += ["## Paired rubric tests (A minus B; topic x judge pairs)\n", pd.DataFrame(tests).to_markdown(index=False), ""]

    jt = jl("jtbd")
    if jt:
        df = pd.DataFrame([{"cond": r["cond"], "judge": r["judge"], "crit": c, "score": s} for r in jt for c, s in r["scores"].items()])
        md += ["## E2 JTBD rubric (1-5; wikipedia = the E1/Auto Wiki report on the same topic)\n",
               df.groupby(["cond", "crit"]).score.mean().unstack("crit").round(2).to_markdown(), ""]

    cit = [r for r in jl("citation") if r.get("n_claims")]
    if cit:
        df = pd.DataFrame(cit); df.to_csv(RES / "citation.csv", index=False)
        t = df.groupby(["exp", "cond", "judge"]).agg(n=("topic_id", "count"), recall_full=("recall_full", "mean"),
                                                      recall_partial=("recall_partial_or_full", "mean"), precision=("precision", "mean")).round(3)
        md += ["## Citation quality (ALCE-style; sampled cited sentences; judge-verified against retrieved snippets / fetched pages)\n", t.to_markdown(), ""]

    unc = [r for r in jl("uncited") if r.get("n_sentences")]
    if unc or cit:
        rows = {}
        for r in cit:
            rows.setdefault((r["exp"], r["cond"]), {}).setdefault("prec", []).append(r.get("precision"))
            rows[(r["exp"], r["cond"])].setdefault("rec", []).append(r.get("recall_full"))
            rows[(r["exp"], r["cond"])].setdefault("cred", []).append(r.get("credible_support"))
        for r in unc:
            rows.setdefault((r["exp"], r["cond"]), {}).setdefault("unc", []).append(r.get("uncited_claim_share"))
            rows[(r["exp"], r["cond"])].setdefault("unc_raw", []).append(r.get("uncited_share"))
        m = lambda v: round(float(np.nanmean([x for x in v if x is not None])), 3) if v and any(x is not None for x in v) else np.nan
        vt = pd.DataFrame([{"exp": k[0], "cond": k[1], "citation_precision": m(v.get("prec")), "full_support_recall": m(v.get("rec")),
                            "credible_support": m(v.get("cred")), "uncited_claim_share": m(v.get("unc")),
                            "uncited_sentence_share": m(v.get("unc_raw"))} for k, v in sorted(rows.items())])
        vt.to_csv(RES / "verifiability.csv", index=False)
        md += ["## Verifiability (judges pooled): citation precision, full-support recall, credible-support rate (higher is "
               "better); uncited claim share (lower is better)\n", vt.to_markdown(index=False), ""]

    pw = jl("pairwise")
    if pw:
        part, co = pairwise_tables(pw, words, "Pairwise preference, text")
        co.to_csv(RES / "pairwise_outcomes.csv", index=False); md += part
    pv = jl("pairwise_verified")
    if pv:
        part, co = pairwise_tables(pv, words, "Pairwise preference, text, verified (secondary: judge sees each report's verification)")
        co.to_csv(RES / "pairwise_verified_outcomes.csv", index=False); md += part
    for vt, title in (("pairwise_lenneutral", "Pairwise preference, text, length-neutral instruction (secondary, test A)"),
                      ("pairwise_practitioner", "Pairwise preference, text, R&D-practitioner persona (secondary, test B)")):
        pv2 = jl(vt)
        if pv2:
            part, co2 = pairwise_tables(pv2, words, title)
            co2.to_csv(RES / f"{vt}_outcomes.csv", index=False); md += part
    md += judge_diagnostics(pw, jl("rubric"), jl("citation"))

    rr = jl("rendered_rubric")
    if rr:
        df = pd.DataFrame([{"cond": r["cond"], "topic_id": r["topic_id"], "judge": r["judge"], "crit": c, "score": s}
                           for r in rr for c, s in r["scores"].items()])
        df.to_csv(RES / "rendered_rubric_long.csv", index=False)
        ov = df.groupby(["cond", "topic_id", "judge"]).score.mean().reset_index()
        tab = ov.groupby(["cond", "judge"]).score.apply(lambda s: fmt(boot_ci(s))).unstack("judge")
        md += ["## Rendered-view rubric (page screenshots; mean of 4 presentation criteria, 1-5, bootstrap 95% CI)\n", tab.to_markdown(), "",
               df.groupby(["cond", "crit"]).score.mean().unstack("crit").round(2).to_markdown(), ""]
    rp = jl("rendered_pairwise")
    if rp:
        part, co = pairwise_tables(rp, words, "Pairwise preference, rendered view")
        co.to_csv(RES / "rendered_pairwise_outcomes.csv", index=False); md += part

    (RES / "tables.md").write_text("\n".join(md))
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()
