"""Plan v8 (2026-11-29; Publication/paper/draft_plan.md 8.7): three-group scorecard and the three pairwise schemes.

Groups (equal weights, fixed before results): verifiability = citation precision, full-support recall, credible support,
1 - uncited-claim share; content = relevance, goal alignment, coverage, breadth (text rubric, (s-1)/4); readability = visual
clarity, visual aids, visual correctness, overall presentation (rendered rubric, (s-1)/4). Group = mean of its available
sub-metrics; overall = weighted mean of the three groups (NaN when a group is missing).
Pairwise schemes for the paper's 12 comparisons (paper_tables.PAIRS), per judge:
  scorecard  A wins if ahead (>= TOL) in at least 2 of 3 groups; else the overall score decides; |diff| < TOL is a tie
  a2         pairwise_scorecard judgments (text + scorecards), a win needs both presentation orders
  b          pairwise_12d judgments (page screenshots, 12 aspects), a win needs both orders
Writes results/v8/: scorecard_reports.csv, scorecard_summary.csv, outcomes_<scheme>.csv, group_outcomes_<scheme>.csv,
sensitivity.csv and v8_tables.md. Usage: python3 -I code/scorecard.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import cohen_kappa, consistent_outcomes  # noqa: E402
from paper_tables import GROUPS, JUDGES, PAIRS  # noqa: E402
from runs_index import JUDGE_RESULTS  # noqa: E402

EV = Path(__file__).resolve().parents[1]
OUT = EV / "results" / "v8"
TOL = 0.01
SUB = {"verifiability": ["precision", "recall_full", "credible", "cited_claims"],
       "content": ["relevance", "goal_alignment", "coverage", "breadth"],
       "readability": ["visual_clarity", "visual_aids", "visual_correctness", "overall_presentation"]}
GROUPS3 = list(SUB)
W_EQUAL = {g: 1 / 3 for g in GROUPS3}
SENS = {"equal": W_EQUAL, **{f"{g} 1/2": {h: (0.5 if h == g else 0.25) for h in GROUPS3} for g in GROUPS3}}
SCHEMES = {"scorecard": "Scorecard (2 of 3 groups)", "a2": "LLM pairwise with scorecard (A2)", "b": "12 aspects, no metrics (B)"}


def rows(name):
    f = JUDGE_RESULTS / f"{name}.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def report_table():
    R = {}
    key = lambda r: (r["cond"], r["topic_id"], r["judge"])
    for r in rows("citation"):
        if r.get("n_claims"):
            R.setdefault(key(r), {}).update(precision=r["precision"], recall_full=r["recall_full"], credible=r["credible_support"])
    for r in rows("uncited"):
        if r.get("uncited_claim_share") is not None:
            R.setdefault(key(r), {}).update(uncited=r["uncited_claim_share"], cited_claims=1 - r["uncited_claim_share"])
    for r in rows("rubric"):
        R.setdefault(key(r), {}).update({f"raw_{k}": v for k, v in (r.get("scores") or {}).items()},
                                        **{k: (v - 1) / 4 for k, v in (r.get("scores") or {}).items() if k in SUB["content"]})
    for r in rows("rendered_rubric"):
        R.setdefault(key(r), {}).update({f"raw_{k}": v for k, v in (r.get("scores") or {}).items()},
                                        **{k: (v - 1) / 4 for k, v in (r.get("scores") or {}).items() if k in SUB["readability"]})
    df = pd.DataFrame([{"cond": c, "topic_id": t, "judge": j, **v} for (c, t, j), v in R.items()])
    for g, subs in SUB.items():
        df[g] = df[[s for s in subs if s in df]].mean(axis=1, skipna=True)
    df["overall"] = overall(df, W_EQUAL)
    return df


def overall(df, w):
    return sum(df[g] * w[g] for g in GROUPS3)  # NaN if any group is missing


def scorecard_outcome(a, b, w=W_EQUAL):
    da = {g: a[g] - b[g] for g in GROUPS3}
    if any(pd.isna(v) for v in da.values()):
        return None
    ahead_a, ahead_b = sum(v >= TOL for v in da.values()), sum(v <= -TOL for v in da.values())
    if ahead_a >= 2:
        return "A"
    if ahead_b >= 2:
        return "B"
    d = sum(w[g] * da[g] for g in GROUPS3)
    return "A" if d >= TOL else ("B" if d <= -TOL else "tie")


def scorecard_pairs(df, w=W_EQUAL):
    idx = {(r.cond, r.topic_id, r.judge): r for r in df.itertuples()}
    out = []
    for exp, a, b, label, _ in PAIRS:
        for (c, t, j), ra in idx.items():
            if c != a:
                continue
            rb = idx.get((b, t, j))
            if rb is None:
                continue
            o = scorecard_outcome(ra._asdict(), rb._asdict(), w)
            if o is not None:
                out.append({"exp": exp, "topic_id": t, "A_cond": a, "B_cond": b, "judge": j, "outcome": o,
                            **{f"{g}_diff": getattr(ra, g) - getattr(rb, g) for g in GROUPS3}})
    return pd.DataFrame(out)


def llm_outcomes(task):
    rs = [r for r in rows(task) if r["exp"] in {p[0] for p in PAIRS}]
    if not rs:
        return pd.DataFrame(), pd.DataFrame()
    co = consistent_outcomes(rs)
    # group verdicts, consistent across orders, mapped from positions to A/B
    g = {}
    for r in rs:
        for grp, v in (r.get("groups") or {}).items():
            side = "tie" if v not in ("1", "2") else (("A" if v == "1" else "B") if r["order"] == "AB" else ("B" if v == "1" else "A"))
            g.setdefault((r["exp"], r["topic_id"], r["A_cond"], r["B_cond"], r["judge"], grp), {})[r["order"]] = side
    go = pd.DataFrame([{"exp": k[0], "topic_id": k[1], "A_cond": k[2], "B_cond": k[3], "judge": k[4], "group": k[5],
                        "outcome": v["AB"] if v.get("AB") == v.get("BA") else "tie"} for k, v in g.items() if len(v) == 2])
    return co, go


def wtl(o):
    n = len(o)
    w, t, l = (o == "A").sum(), (o == "tie").sum(), (o == "B").sum()
    p = binomtest(int(w), int(w + l)).pvalue if w + l else 1.0
    return n, 100 * w / n if n else np.nan, 100 * t / n if n else np.nan, 100 * l / n if n else np.nan, p


def md_table(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in df[cols].itertuples(index=False)]
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = report_table()
    df.to_csv(OUT / "scorecard_reports.csv", index=False)
    md = ["# Plan v8: three-group scorecard and pairwise schemes (auto-generated by code/scorecard.py)\n"]

    # coverage of the scorecard
    paper_conds = sorted({p[1] for p in PAIRS} | {p[2] for p in PAIRS})
    cov = df[df.cond.isin(paper_conds)].groupby(["cond", "judge"]).agg(
        reports=("topic_id", "count"), verif=("verifiability", lambda s: s.notna().sum()),
        content=("content", lambda s: s.notna().sum()), readability=("readability", lambda s: s.notna().sum()),
        complete=("overall", lambda s: s.notna().sum())).reset_index()
    md += ["## Coverage (reports with each group available)\n"] + md_table(cov, list(cov.columns)) + [""]

    # Table 2 style summary: component rows, both judges pooled
    raw = ["precision", "recall_full", "credible", "uncited"] + [f"raw_{k}" for k in SUB["content"] + SUB["readability"]]
    summ = []
    for label, conds, _ in GROUPS:
        g = df[df.cond.isin(conds)]
        summ.append({"row": label.replace("\\quad ", "  "), "n": g[["cond", "topic_id"]].drop_duplicates().shape[0],
                     **{k: round(g[k].mean(), 2) for k in raw if k in g}, **{k: round(g[k].mean(), 3) for k in GROUPS3 + ["overall"]}})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "scorecard_summary.csv", index=False)
    md += ["## Scorecard by component (both judges pooled; raw units, groups and overall 0-1)\n"] + md_table(summ, list(summ.columns)) + [""]
    per_judge = df[df.cond.isin(["Auto", "storm_upstream", "gemini_quickstart"])].groupby(["cond", "judge"])[GROUPS3 + ["overall"]].mean().round(3).reset_index()
    md += ["## Baseline systems per judge (groups and overall, 0-1)\n"] + md_table(per_judge, list(per_judge.columns)) + [""]

    # pairwise schemes
    outs = {"scorecard": scorecard_pairs(df)}
    outs["scorecard"].to_csv(OUT / "outcomes_scorecard.csv", index=False)
    gouts = {}
    for s, task in (("a2", "pairwise_scorecard"), ("b", "pairwise_12d")):
        co, go = llm_outcomes(task)
        outs[s], gouts[s] = co, go
        if len(co):
            co.to_csv(OUT / f"outcomes_{s}.csv", index=False); go.to_csv(OUT / f"group_outcomes_{s}.csv", index=False)
    lines = []
    for exp, a, b, label, _ in PAIRS:
        for s, name in SCHEMES.items():
            o = outs[s]
            if not len(o):
                continue
            for j, jl_ in list(JUDGES) + [("pooled", "pooled")]:
                g = o[(o.exp == exp) & (o.A_cond == a) & (o.B_cond == b)] if len(o) else o
                g = g if j == "pooled" else g[g.judge == j]
                if not len(g):
                    continue
                n, w, t, l, p = wtl(g.outcome)
                lines.append({"comparison": label, "scheme": s, "judge": jl_, "n": n, "A win %": round(w, 1), "tie %": round(t, 1),
                              "B win %": round(l, 1), "sign p (wins vs losses)": round(p, 4)})
    pw = pd.DataFrame(lines)
    pw.to_csv(OUT / "pairwise_summary.csv", index=False)
    md += ["## Pairwise W/T/L per scheme (a win needs both orders for A2 and B; pooled = both judges' outcomes together)\n"]
    md += md_table(pw, list(pw.columns)) + [""]

    # group-level verdicts of the LLM schemes vs the scorecard's group differences
    for s in ("a2", "b"):
        go = gouts.get(s)
        if go is None or not len(go):
            continue
        t = go.groupby(["exp", "group", "outcome"]).size().unstack(fill_value=0).reset_index()
        md += [f"## Group verdicts, {SCHEMES[s]} (counts over topics x judges)\n"] + md_table(t, list(t.columns)) + [""]

    # judge agreement and order consistency
    agr = []
    for s, o in outs.items():
        if not len(o):
            continue
        piv = o.pivot_table(index=["exp", "topic_id", "A_cond", "B_cond"], columns="judge", values="outcome", aggfunc="first").dropna()
        if {"gpt", "sonnet"} <= set(piv.columns) and len(piv):
            agr.append({"scheme": s, "pairs": len(piv), "agreement %": round(100 * (piv.gpt == piv.sonnet).mean(), 1),
                        "kappa": round(cohen_kappa(list(piv.gpt), list(piv.sonnet)), 2),
                        "order consistency %": round(100 * o.order_consistent.mean(), 1) if "order_consistent" in o else "n/a"})
    if agr:
        md += ["## Judge agreement on outcomes and order consistency\n"] + md_table(pd.DataFrame(agr), list(agr[0].keys())) + [""]

    # weight sensitivity (baselines)
    sens = []
    for name, w in SENS.items():
        d2 = df.copy(); d2["overall"] = overall(d2, w)
        for c in ("Auto", "storm_upstream", "gemini_quickstart"):
            sens.append({"weights": name, "system": c, "overall": round(d2[d2.cond == c].overall.mean(), 3)})
        sp = scorecard_pairs(d2, w)
        for exp, a, b, label, _ in PAIRS:
            if exp in ("E3", "E5", "E35"):
                g = sp[sp.exp == exp]
                n, wn, t, l, p = wtl(g.outcome)
                sens.append({"weights": name, "system": label, "overall": f"W/T/L {wn:.0f}/{t:.0f}/{l:.0f}"})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    md += ["## Weight sensitivity (overall score; scorecard outcomes, both judges pooled)\n"] + md_table(sens, list(sens.columns)) + [""]

    # human alignment (author's blind pairs in these comparisons)
    hf = EV / "results" / "human_check_pairs.csv"
    if hf.exists():
        h = pd.read_csv(hf)
        h = h[h.human.isin(["A", "B", "tie"])]
        al = []
        for s, o in outs.items():
            if not len(o):
                continue
            for j, jl_ in JUDGES:
                m = h.merge(o[o.judge == j], left_on=["exp", "topic_id", "A", "B"], right_on=["exp", "topic_id", "A_cond", "B_cond"])
                if len(m):
                    opp = ((m.human == "A") & (m.outcome == "B")) | ((m.human == "B") & (m.outcome == "A"))
                    al.append({"scheme": s, "judge": jl_, "pairs": len(m), "agreement %": round(100 * (m.human == m.outcome).mean(), 1),
                               "kappa": round(cohen_kappa(list(m.human), list(m.outcome)), 2), "opposite %": round(100 * opp.mean(), 1)})
        if al:
            md += ["## Agreement with the author's blind pair ratings\n"] + md_table(pd.DataFrame(al), list(al[0].keys())) + [""]
    (OUT / "v8_tables.md").write_text("\n".join(md))
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main()
