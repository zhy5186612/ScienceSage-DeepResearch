"""Plan v8 paper tables from results/v8 (run code/scorecard.py first).

Writes to $PAPER_TABLES_DIR (default results/latex/):
  eval_v8.tex           tab:metrics (three-group scorecard by component) and tab:pairs (three pairwise schemes, judges pooled)
  eval_v8_appendix.tex  tab:pairsj (per judge), tab:sens (weight sensitivity), tab:diag (content scores vs surface format)
  human_v8.tex          tab:human (agreement of each scheme with the author's blind pair ratings)
Usage: python3 -I code/paper_tables_v8.py
"""
import os
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate as A  # noqa: E402
from paper_tables import GROUPS, JUDGES, PAIRS  # noqa: E402
from runs_index import run_dir  # noqa: E402
from scorecard import GROUPS3, SENS, overall, scorecard_pairs  # noqa: E402

EV = Path(__file__).resolve().parents[1]
V8 = EV / "results" / "v8"
DST = Path(os.getenv("PAPER_TABLES_DIR") or EV / "results" / "latex")
SCHEMES = (("scorecard", "Scorecard"), ("a2", "LLM + scorecard"), ("b", "LLM, no metrics"))


def f2(x):
    """Two decimals, half up after removing float noise (a mean of exactly 0.855 must not print as 0.85 or 0.86
    depending on summation order)."""
    if pd.isna(x):
        return "--"
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def wtl_cell(o, star=""):
    n = len(o)
    if not n:
        return "--"
    return "/".join(f"{100 * (o == x).mean():.0f}" for x in ("A", "tie", "B")) + star


def stars(outs, exp, a, b):
    """Stars when the sign test (wins vs losses) is significant for BOTH judges separately, in the same direction."""
    ps, dirs = [], set()
    for j, _ in JUDGES:
        o = outs[(outs.exp == exp) & (outs.A_cond == a) & (outs.B_cond == b) & (outs.judge == j)].outcome
        w, l = int((o == "A").sum()), int((o == "B").sum())
        ps.append(binomtest(w, w + l).pvalue if w + l else 1.0)
        dirs.add(w > l)
    if len(dirs) > 1:
        return ""
    return "$^{**}$" if max(ps) < 0.01 else ("$^{*}$" if max(ps) < 0.05 else "")


def metrics_table(df):
    cols = [("precision", "Prec.$\\uparrow$"), ("recall_full", "Full$\\uparrow$"), ("credible", "Cred.$\\uparrow$"),
            ("uncited", "Unc.$\\downarrow$"), ("verifiability", "\\textbf{V}$\\uparrow$"),
            ("raw_relevance", "Rel.$\\uparrow$"), ("raw_goal_alignment", "Goal$\\uparrow$"), ("raw_coverage", "Cov.$\\uparrow$"), ("raw_breadth", "Br.$\\uparrow$"),
            ("content", "\\textbf{C}$\\uparrow$"),
            ("raw_visual_clarity", "Clar.$\\uparrow$"), ("raw_visual_aids", "Aids$\\uparrow$"), ("raw_visual_correctness", "Corr.$\\uparrow$"),
            ("raw_overall_presentation", "Pres.$\\uparrow$"), ("readability", "\\textbf{R}$\\uparrow$"), ("overall", "\\textbf{All}$\\uparrow$")]
    L = ["\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}\\renewcommand{\\arraystretch}{0.92}",
         "\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lr|ccccc|ccccc|ccccc|c@{}}\\toprule",
         " & & \\multicolumn{5}{c|}{Verifiability} & \\multicolumn{5}{c|}{Content (1--5)} & \\multicolumn{5}{c|}{Readability (1--5, rendered)} & \\\\",
         "System / component & $n$ & " + " & ".join(c for _, c in cols) + " \\\\ \\midrule"]
    rows = []
    for label, conds, kind in GROUPS:
        g = df[df.cond.isin(conds)]
        rows.append((label, kind, g[["cond", "topic_id"]].drop_duplicates().shape[0], [f2(g[k].mean()) for k, _ in cols]))
    # bold the best value of each column (lowest for the uncited share) among the component rows and among the systems
    blocks = {"comp": [r for r in rows if r[1] in ("Source", "Mode", "Style")], "base": [r for r in rows if r[1] == "base"]}
    best = {b: [(min if k == "uncited" else max)(float(r[3][i]) for r in rs if r[3][i] != "--") for i, (k, _) in enumerate(cols)]
            for b, rs in blocks.items()}
    for label, kind, n, cells in rows:
        b = "base" if kind == "base" else ("comp" if kind in ("Source", "Mode", "Style") else None)
        if label == "SS-DR default":
            L.append("\\midrule")
        cells = [f"\\textbf{{{c}}}" if b and c != "--" and float(c) == best[b][i] else c for i, c in enumerate(cells)]
        L.append(f"{label} & {n} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule\\end{tabular}}",
          "\\caption{Scorecard (both judges pooled; $n$: reports). Verifiability: citation precision, full support of sampled cited "
          "sentences, full support by a credible source, uncited-claim share; content: text rubric (relevance, goal alignment, "
          "coverage, breadth); readability: rubric on the "
          "rendered pages (clarity, usefulness of visual aids, visual correctness, overall presentation). \\textbf{V}, \\textbf{C}, "
          "\\textbf{R}: group scores, the mean of the four sub-metrics scaled to 0--1 (uncited share reversed); \\textbf{All}: "
          "their equally weighted mean. Component rows pool all SS-DR reports at that level; conditions are not fully crossed "
          "(Internal and JTBD: internal topics; CoPilot: external topics). SS-DR default: AutoPilot, Auto source, Wiki style. Bold: best value in each column among the component rows and among "
          "the three systems.}"
          "\\label{tab:metrics}\\end{table*}"]
    return L


def pairs_table(outs):
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3pt}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}lccc@{}}\\toprule",
         "Comparison (A vs B) & " + " & ".join(n for _, n in SCHEMES) + " \\\\ \\midrule",
         "\\multicolumn{4}{@{}l}{\\emph{SS-DR components}} \\\\"]
    for exp, a, b, label, _ in PAIRS:
        if exp == "E3":
            L += ["\\midrule", "\\multicolumn{4}{@{}l}{\\emph{Baselines}} \\\\"]
        cells = []
        for s, _ in SCHEMES:
            o = outs[s]
            g = o[(o.exp == exp) & (o.A_cond == a) & (o.B_cond == b)] if len(o) else o
            cells.append(wtl_cell(g.outcome, stars(o, exp, a, b)) if len(g) else "--")
        L.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule\\end{tabular}}",
          "\\caption{Pairwise results, \\% of topic--judge outcomes where A wins / ties / B wins (both judges pooled; per judge in "
          "Table~\\ref{tab:pairsj}). Scorecard: A wins if ahead in at least two of the three groups, otherwise by the overall score. "
          "LLM + scorecard: the judge reads both reports with their scorecards; LLM, no metrics: the judge sees only the rendered "
          "pages and rates the same twelve aspects. LLM verdicts need both presentation orders. $^{*}p<.05$, $^{**}p<.01$: sign test "
          "on wins vs.\\ losses significant for both judges in the same direction. SS-DR: default configuration.}\\label{tab:pairs}\\end{table}"]
    return L


def pairs_judge_table(outs):
    L = ["\\begin{table}[!ht]\\centering\\small\\setlength{\\tabcolsep}{2.5pt}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}lcccccc@{}}\\toprule",
         " & \\multicolumn{2}{c}{Scorecard} & \\multicolumn{2}{c}{LLM + scorecard} & \\multicolumn{2}{c}{LLM, no metrics} \\\\ "
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Comparison & GPT & Sonnet & GPT & Sonnet & GPT & Sonnet \\\\ \\midrule"]
    for exp, a, b, label, _ in PAIRS:
        cells = []
        for s, _ in SCHEMES:
            for j, _ in JUDGES:
                o = outs[s]
                g = o[(o.exp == exp) & (o.A_cond == a) & (o.B_cond == b) & (o.judge == j)]
                w, l = int((g.outcome == "A").sum()), int((g.outcome == "B").sum())
                p = binomtest(w, w + l).pvalue if w + l else 1.0
                cells.append(wtl_cell(g.outcome, "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")))
        if exp == "E3":
            L.append("\\midrule")
        L.append(f"{label} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule\\end{tabular}}",
          "\\caption{Pairwise results per judge (GPT-6.1 Sol, Sonnet 5.5), \\% A wins / ties / B wins; sign test on wins vs.\\ "
          "losses, $^{*}p<.05$, $^{**}p<.01$.}\\label{tab:pairsj}\\end{table}"]
    return L


def sens_table(df):
    L = ["\\begin{table}[!ht]\\centering\\small\\setlength{\\tabcolsep}{3pt}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}lccccc@{}}\\toprule",
         " & \\multicolumn{3}{c}{Overall score$\\uparrow$} & \\multicolumn{2}{c}{Scorecard W/T/L (\\%)} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
         "Weights (V/C/R) & SS-DR & STORM & Gemini & vs STORM & vs Gemini \\\\ \\midrule"]
    names = {"equal": "1/3, 1/3, 1/3", "verifiability 1/2": "1/2, 1/4, 1/4", "content 1/2": "1/4, 1/2, 1/4", "readability 1/2": "1/4, 1/4, 1/2"}
    for name, w in SENS.items():
        d2 = df.copy(); d2["overall"] = overall(d2, w)
        ov = [d2[d2.cond == c].overall.mean() for c in ("Auto", "storm_upstream", "gemini_quickstart")]
        sp = scorecard_pairs(d2, w)
        cells = [wtl_cell(sp[sp.exp == e].outcome) for e in ("E3", "E5")]
        L.append(f"{names[name]} & " + " & ".join(f2(x) for x in ov) + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule\\end{tabular}}",
          "\\caption{Weight sensitivity: overall scores and scorecard outcomes of SS-DR's default configuration when one group "
          "gets half the weight (both judges pooled).}\\label{tab:sens}\\end{table}"]
    return L


def diag_table(df):
    """Content-score gap to SS-DR default (mean of the four content criteria, 1--5) by OLS, without and with z-scored format
    features (aggregate.FEATURES), per judge."""
    d = df[df.cond.isin(["Auto", "storm_upstream", "gemini_quickstart"])].copy()
    feats = [{"cond": r.cond, "topic_id": r.topic_id, **A.format_features((run_dir(r.cond, r.topic_id) / "report_norm.md").read_text())}
             for r in d[["cond", "topic_id"]].drop_duplicates().itertuples()]
    d = d.merge(pd.DataFrame(feats), on=["cond", "topic_id"])
    rows = []
    for j, g in d.groupby("judge"):
        for ctrl in ([], A.FEATURES):
            X = pd.get_dummies(g.cond)[["storm_upstream", "gemini_quickstart"]].astype(float)
            if ctrl:
                X = pd.concat([X, (g[ctrl] - g[ctrl].mean()) / g[ctrl].std()], axis=1)
            X.insert(0, "const", 1.0)
            b = np.linalg.lstsq(X.values, (g.content * 4).values, rcond=None)[0]
            rows.append((dict(JUDGES)[j], "format" if ctrl else "none", b[2], b[1]))
    pd.DataFrame(rows, columns=["judge", "controls", "gemini_gap", "storm_gap"]).to_csv(V8 / "content_style_control.csv", index=False)
    L = ["\\begin{table}[!ht]\\centering\\small\\setlength{\\tabcolsep}{3pt}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}llcc@{}}\\toprule",
         "Judge & Format controls & Gemini agent gap & STORM gap \\\\ \\midrule"]
    L += [f"{j} & {c} & {g:+.2f} & {s:+.2f} \\\\" for j, c, g, s in rows]
    L += ["\\bottomrule\\end{tabular}}",
          "\\caption{Content-score gap to SS-DR's default configuration (mean of the four content criteria, 1--5; OLS per judge) "
          "without and with controls for surface format (length, bullet share, bold, headings, tables, \\# numerals per 1,000 "
          "words with citation markers excluded, distinct citations).}\\label{tab:diag}\\end{table}"]
    return L


def human_table(outs):
    h = pd.read_csv(EV / "results" / "human_check_pairs.csv")
    h = h[h.human.isin(["A", "B", "tie"])]
    keys = h.merge(outs["scorecard"][["exp", "topic_id", "A_cond", "B_cond"]].drop_duplicates(),
                   left_on=["exp", "topic_id", "A", "B"], right_on=["exp", "topic_id", "A_cond", "B_cond"])[["exp", "topic_id", "A", "B", "human"]]
    L = ["\\begin{table}[!ht]\\centering\\footnotesize\\renewcommand{\\arraystretch}{0.92}\\setlength{\\tabcolsep}{1.8pt}",
         "\\begin{tabular}{@{}lcccc@{}}\\toprule",
         "Judging & \\multicolumn{2}{c}{Human vs GPT-6.1} & \\multicolumn{2}{c}{Human vs Sonnet 5.5} \\\\ "
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & agree$\\uparrow$ & opposite$\\downarrow$ & agree$\\uparrow$ & opposite$\\downarrow$ \\\\ \\midrule"]
    for name, o in [(n, outs[s]) for s, n in SCHEMES]:
        cells = []
        for j, _ in JUDGES:
            m = keys.merge(o[o.judge == j], left_on=["exp", "topic_id", "A", "B"], right_on=["exp", "topic_id", "A_cond", "B_cond"])
            opp = (((m.human == "A") & (m.outcome == "B")) | ((m.human == "B") & (m.outcome == "A"))).mean()
            cells += [f"{100 * (m.human == m.outcome).mean():.0f}\\%", f"{100 * opp:.0f}\\%"]
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule\\end{tabular}",
          f"\\caption{{Agreement of the human blind ratings with each judging scheme on the {len(keys)} rated pairs in the paper's "
          "comparisons: share of exact agreement on the winner and share of pairs with opposite winners.}"
          "\\label{tab:human}\\end{table}"]
    return L


def consistency_table(outs):
    """Judge agreement on pairwise outcomes (GPT vs Sonnet, same pairs) and order consistency of the LLM verdicts."""
    L = ["\\begin{table}[!ht]\\centering\\footnotesize\\renewcommand{\\arraystretch}{0.92}\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}lccc@{}}\\toprule",
         " & GPT vs Sonnet & \\multicolumn{2}{c}{Order-consistent} \\\\ \\cmidrule(lr){3-4}",
         "Scheme & agree$\\uparrow$ & GPT$\\uparrow$ & Sonnet$\\uparrow$ \\\\ \\midrule"]
    for s, name in SCHEMES:
        o = outs[s]
        piv = o.pivot_table(index=["exp", "topic_id", "A_cond", "B_cond"], columns="judge", values="outcome", aggfunc="first").dropna()
        oc = ["--", "--"] if "order_consistent" not in o else [f"{100 * o[o.judge == j].order_consistent.mean():.0f}\\%" for j, _ in JUDGES]
        L.append(f"{name} & {100 * (piv.gpt == piv.sonnet).mean():.0f}\\% & " + " & ".join(oc) + " \\\\")
    L += ["\\bottomrule\\end{tabular}",
          f"\\caption{{Consistency over the {len(piv)} pairs: agreement of the two judges on the outcome (A / B / tie) and share "
          "of LLM verdicts that are the same in both presentation orders (the scorecard is deterministic).}\\label{tab:consist}\\end{table}"]
    return L


def format_table(outs):
    """Share of decisive verdicts that go to the report with more tables, diagrams or words, on the human-rated pairs."""
    h = pd.read_csv(EV / "results" / "human_check_pairs.csv")
    h = h[h.human.isin(["A", "B", "tie"])]
    keys = h.merge(outs["scorecard"][["exp", "topic_id", "A_cond", "B_cond"]].drop_duplicates(),
                   left_on=["exp", "topic_id", "A", "B"], right_on=["exp", "topic_id", "A_cond", "B_cond"])

    def cell(df, col, feat):
        d = df[(df[f"A_{feat}"] != df[f"B_{feat}"]) & df[col].isin(["A", "B"])]
        more = d[f"A_{feat}"] > d[f"B_{feat}"]
        hit = ((d[col] == "A") & more) | ((d[col] == "B") & ~more)
        if not len(hit):
            return "--"
        p = binomtest(int(hit.sum()), len(hit)).pvalue
        return f"{100 * hit.mean():.0f} ({len(hit)})" + ("$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else ""))
    cols = [("Human", keys, "human")]
    for s, name in SCHEMES:
        for j, _ in JUDGES:
            m = keys.merge(outs[s][outs[s].judge == j][["exp", "topic_id", "A_cond", "B_cond", "outcome"]],
                           on=["exp", "topic_id", "A_cond", "B_cond"])
            cols.append((j, m, "outcome"))
    L = ["\\begin{table}[!ht]\\centering\\small\\setlength{\\tabcolsep}{2.5pt}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}lccccccc@{}}\\toprule",
         " & & \\multicolumn{2}{c}{Scorecard} & \\multicolumn{2}{c}{LLM + scorecard} & \\multicolumn{2}{c}{LLM, no metrics} \\\\ "
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Report with & Human & GPT & Sonnet & GPT & Sonnet & GPT & Sonnet \\\\ \\midrule"]
    for feat, lab in (("tables", "more tables"), ("diagrams", "more diagrams"), ("words", "more words")):
        L.append(f"{lab} & " + " & ".join(cell(df, col, feat) for _, df, col in cols) + " \\\\")
    L += ["\\bottomrule\\end{tabular}}",
          f"\\caption{{Format and preference on the {len(keys)} human-rated pairs: \\% of decisive verdicts (number of decisive "
          "verdicts) that go to the report with more tables, Mermaid diagrams or words; sign test $^{*}p<.05$, $^{**}p<.01$.}"
          "\\label{tab:format}\\end{table}"]
    return L


def main():
    df = pd.read_csv(V8 / "scorecard_reports.csv")
    outs = {s: pd.read_csv(V8 / f"outcomes_{s}.csv") for s, _ in SCHEMES}
    DST.mkdir(parents=True, exist_ok=True)
    hdr = "% auto-generated by Experiment/llm_judge_eval/code/paper_tables_v8.py (do not edit by hand)\n"
    (DST / "eval_v8.tex").write_text(hdr + "\n".join(metrics_table(df) + [""] + pairs_table(outs)) + "\n")
    (DST / "eval_v8_appendix.tex").write_text(hdr + "\n".join(pairs_judge_table(outs) + [""] + sens_table(df) + [""] + diag_table(df)
                                                          + [""] + consistency_table(outs)) + "\n")
    if (EV / "results" / "human_check_pairs.csv").exists():  # human ratings are not in the public release
        (DST / "human_v8.tex").write_text(hdr + "\n".join(human_table(outs) + [""] + format_table(outs)) + "\n")
    print("wrote", *sorted(DST.glob("*_v8*.tex")))


if __name__ == "__main__":
    main()
