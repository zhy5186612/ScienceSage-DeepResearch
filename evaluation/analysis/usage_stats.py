"""Deployment usage for the paper (Table 1 and Figure 3), from a read-only snapshot of the shared library.

Inputs: library_stats_<date>_raw/0[1-5]_*.txt (next to this script), the outputs of library_stats/0[1-5]_*.py,
run on the library server through `ssh <server> 'python3 -' < script` (nothing is written on the server).
Outputs: usage_<date>.json, $PAPER_DIR/tables/usage.tex and $PAPER_DIR/figures/usage.{pdf,png} (default PAPER_DIR: out/).
Unique users (305) come from SSO logs, not from the library (it records no user identity).
Usage: python3 -I evaluation/analysis/usage_stats.py 2026-11-28
"""
import ast
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.getenv("PAPER_DIR") or HERE / "out")
DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-28"
RAW = HERE / f"library_stats_{DATE}_raw"
SSO_USERS = 305


def section(text, name):
    m = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return [l.strip() for l in m.group(1).splitlines() if l.strip()] if m else []


def counter(lines):
    out = {}
    for l in lines:
        k, v = l.rsplit(None, 1)
        out[k] = int(v)
    return out


def parse():
    t1 = (RAW / "01_meta_counts.txt").read_text()
    t2 = (RAW / "02_runner_args.txt").read_text()
    t3 = (RAW / "03_costorm_roles_wordcount.txt").read_text()
    t4 = (RAW / "04_routing_turns_refs_tokens.txt").read_text()
    t5 = (RAW / "05_distinct_topics.txt").read_text()
    s = {"snapshot": DATE, "sso_users": SSO_USERS}
    s["folders"] = int(re.search(r"dirs (\d+)", t1).group(1))
    s["sessions"] = s["folders"] - int(re.search(r"bad_meta (\d+)", t1).group(1))  # folders with a readable meta.json
    s["months"] = counter(section(t1, "months"))
    s["status"] = counter(section(t1, "status"))
    s["mode"] = counter(section(t1, "mode"))
    s["style"] = counter(section(t1, "style"))
    s["topic_script"] = counter(section(t1, "topic script"))
    ms = {}
    for l in section(t1, "month x status"):
        k, v = l.rsplit(None, 1)
        mo, st = ast.literal_eval(k)
        ms.setdefault(mo, {})[st] = int(v)
    s["month_status"] = ms
    s["retriever"] = ast.literal_eval(re.search(r"retriever (\{.*?\})", t2).group(1))
    m = re.search(r"completed report words: n (\d+) median ([\d.]+)", t3)
    s["report_words"] = {"n": int(m.group(1)), "median": float(m.group(2))}
    m = re.search(r"runs with Auto routing lines (\d+) routing decisions (\d+)", t4)
    s["routing"] = {"runs": int(m.group(1)), "decisions": int(m.group(2))}
    s["routing"]["sources"] = dict(ast.literal_eval(re.search(r"source selected \(per decision\) (\[.*?\])", t4).group(1)))
    s["routing"]["n_sources"] = {int(k): v for k, v in ast.literal_eval(re.search(r"#sources per decision (\[.*?\])", t4).group(1))}
    m = re.search(r'CoPilot "You" turns per session n=(\d+).*?sessions>=1 (\d+)', t4)
    s["copilot_feedback"] = {"sessions": int(m.group(1)), "with_feedback": int(m.group(2))}
    # 04 counts sessions without a recorded mode as CoPilot; 06 splits by recorded mode (same snapshot cut-off).
    # Report recorded CoPilot sessions only, so the row matches the AutoPilot / CoPilot counts.
    f6 = RAW / "06_copilot_feedback_by_mode.txt"
    if f6.exists():
        t6 = f6.read_text()
        with_fb = ast.literal_eval(re.search(r"with >=1 user turn (\{.*?\})", t6).group(1))
        s["copilot_feedback"] = {"sessions": s["mode"].get("Co-Storm", 0), "with_feedback": with_fb.get("Co-Storm", 0),
                                 "unrecorded_mode": {"sessions": s["mode"].get("None", 0), "with_feedback": with_fb.get("None", 0)}}
    m = re.search(r"refs per completed report Storm n=(\d+) median=([\d.]+)", t4)
    s["autopilot_refs"] = {"n": int(m.group(1)), "median": float(m.group(2))}
    m = re.search(r"AutoPilot tokens/run n=(\d+) median=([\d.]+)", t4)
    s["autopilot_tokens"] = {"n": int(m.group(1)), "median": float(m.group(2))}
    m = re.search(r"sessions_with_topic (\d+) distinct_topics (\d+) nonlatin_script_topics (\d+)", t5)
    s["topics"] = {"sessions": int(m.group(1)), "distinct": int(m.group(2)), "nonlatin": int(m.group(3))}
    return s


def rate(ms, months):
    c = sum(ms.get(m, {}).get("completed", 0) for m in months)
    n = sum(sum(ms.get(m, {}).values()) for m in months)
    return c, n


def write_table(s):
    ms, r, rt = s["month_status"], s["retriever"], s["routing"]
    beta = [m for m in ms if "202604" <= m <= "202605"]
    later = [m for m in ms if m >= "202606"]
    cb, nb = rate(ms, beta)
    cl, nl = rate(ms, later)
    multi = sum(v for k, v in rt["n_sources"].items() if k >= 2)
    auto_n = sum(r.values())
    fb = s["copilot_feedback"]
    last = max(s["months"])
    rows = [
        ("Unique users (SSO, Mar--Nov 2026)", f"{s['sso_users']}"),
        (f"Library sessions / distinct topics", f"{s['sessions']} / {s['topics']['distinct']}"),
        ("Topics in non-Latin scripts", f"{100 * s['topics']['nonlatin'] / s['topics']['sessions']:.0f}\\%"),
        ("AutoPilot / CoPilot sessions", f"{s['mode'].get('Storm', 0)} / {s['mode'].get('Co-Storm', 0)}"),
        ("Wiki / JTBD style", f"{s['style'].get('wikipedia', 0)} / {s['style'].get('JTBDbyConsumer', 0)}"),
        (f"Auto source kept (AutoPilot, $n{{=}}{auto_n}$)", f"{100 * r.get('Auto', 0) / auto_n:.0f}\\%"),
        ("Routed search queries / to $\\ge$2 sources", f"{rt['decisions']:,}".replace(",", "{,}") + f" / {100 * multi / rt['decisions']:.0f}\\%"),
        ("CoPilot sessions with user feedback", f"{100 * fb['with_feedback'] / fb['sessions']:.0f}\\% ({fb['with_feedback']}/{fb['sessions']})"),
        ("Completion rate, Apr--May $\\rightarrow$ Jun--Nov", f"{100 * cb / nb:.0f}\\% $\\rightarrow$ {100 * cl / nl:.0f}\\%"),
        ("Median report length / references", f"{s['report_words']['median']:,.0f}".replace(",", "{,}") + f" words / {s['autopilot_refs']['median']:.0f}"),
        ("Median LLM tokens per AutoPilot report", f"{s['autopilot_tokens']['median'] / 1000:.0f}K"),
    ]
    unrec = s["mode"].get("None", 0)
    L = ["% auto-generated by Experiment/analysis/usage_stats.py (do not edit by hand)",
         "\\begin{table}[t]", "\\centering\\small\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lr@{}}", "\\toprule"]
    L += [f"{a} & {b} \\\\" for a, b in rows]
    L += ["\\bottomrule", "\\end{tabular}",
          f"\\caption{{Deployment usage (snapshot of the shared library, {DATE}; users can delete sessions, so counts are a lower "
          f"bound). {unrec} early sessions lack a recorded mode; references and tokens are for completed AutoPilot reports.}}",
          "\\label{tab:usage}", "\\end{table}"]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables/usage.tex").write_text("\n".join(L) + "\n")


def write_figure(s):
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated palette, light mode)
    ms = s["month_status"]
    keys = sorted(ms)
    names = {"03": "Mar", "04": "Apr", "05": "May", "06": "Jun", "07": "Jul", "08": "Aug", "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec"}
    months = [names[k[4:]] for k in keys]
    months[-1] += "*"
    completed = [ms[k].get("completed", 0) for k in keys]
    other = [sum(ms[k].values()) - c for k, c in zip(keys, completed)]
    rt = s["routing"]
    order = [("semantic_scholar", "Semantic Scholar"), ("openalex", "OpenAlex"), ("google_search", "Google web"),
             ("google_patents", "Google Patents"), ("slr2020_2025", "Internal reports")]
    share = [100 * rt["sources"].get(k, 0) / rt["decisions"] for k, _ in order]
    ns = rt["n_sources"]
    ncat = ["1", "2", "3", "4"]
    nshare = [100 * ns.get(int(k), 0) / rt["decisions"] for k in ncat]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": "white"})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.9, 1.95), gridspec_kw={"width_ratios": [1.55, 1.1, 0.62]})
    x = range(len(months))
    a.bar(x, completed, width=0.62, color=BLUE, edgecolor=SURFACE, linewidth=1.0, label="Completed")
    a.bar(x, other, width=0.62, bottom=completed, color=ORANGE, edgecolor=SURFACE, linewidth=1.0, label="Failed / unfinished")
    a.set_xticks(list(x), months, fontsize=6.2)
    a.set_ylabel("Sessions per month")
    a.yaxis.grid(True, color=GRID, linewidth=0.6); a.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        a.spines[sp].set_visible(False)
    a.tick_params(length=0)
    top = max(c_ + o for c_, o in zip(completed, other))
    a.set_ylim(0, top * 1.45)
    a.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.0, labelcolor=INK, handlelength=1.0, columnspacing=0.8,
             borderaxespad=0.1)
    a.set_title(f"(a) Library sessions, 2026 (*to {DATE[8:]} {months[-1][:-1]})", fontsize=7, color=INK, loc="left")
    y = list(range(len(order)))[::-1]
    b.barh(y, share, height=0.58, color=BLUE, edgecolor=SURFACE, linewidth=1.0)
    b.set_yticks(y, [n for _, n in order])
    b.set_xlim(0, 80)
    b.set_xlabel(f"% of {rt['decisions']:,} routed queries")
    for yy, v in zip(y, share):
        b.text(v + 1.2, yy, f"{v:.1f}%", va="center", fontsize=6.3, color=INK)
    b.xaxis.grid(True, color=GRID, linewidth=0.6); b.set_axisbelow(True)
    for sp in ("top", "right", "bottom"):
        b.spines[sp].set_visible(False)
    b.tick_params(length=0)
    b.set_title("(b) Sources selected per query", fontsize=7, color=INK, loc="left")
    c.bar(ncat, nshare, width=0.6, color=BLUE, edgecolor=SURFACE, linewidth=1.0)
    for xx, v in zip(ncat, nshare):
        c.text(xx, v + 1.5, f"{v:.0f}%", ha="center", fontsize=6.3, color=INK)
    c.set_ylim(0, max(nshare) * 1.25)
    c.set_xlabel("Sources per routed query")
    c.set_yticks([])
    for sp in ("top", "right", "left"):
        c.spines[sp].set_visible(False)
    c.tick_params(length=0)
    c.set_title("(c) Number of sources", fontsize=7, color=INK, loc="left")
    fig.tight_layout(w_pad=1.2)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    out = OUT / "figures/usage"
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")


def main():
    s = parse()
    (HERE / f"usage_{DATE}.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    write_table(s)
    write_figure(s)
    print(json.dumps({k: s[k] for k in ("folders", "topics", "mode", "style", "retriever", "routing", "copilot_feedback")}, indent=1))


if __name__ == "__main__":
    main()
