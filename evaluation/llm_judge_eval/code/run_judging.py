"""Run all LLM-judge tasks over completed, normalized runs (plan v6). Resumable (judge.call caches by prompt hash).

Judges: GPT-6.1 Sol and Claude Sonnet 5.5 (judge.JUDGES), every item, pairwise in both orders.
Items:
  rubric      every run (STORM/Co-STORM criteria + goal alignment + presentation; accuracy / reference coverage /
              faithfulness on all v6 topics)
  jtbd        E2: JTBD reports and their Wiki counterparts (E1/Auto) on the 20 internal topics
  citation    runs whose evidence (retrieved snippets / fetched pages) is available
  pairwise    E1 Auto vs {Web, Paper, Patent, SLR}; E2 JTBD vs Wiki; E3 Auto vs STORM; E5 Auto vs Gemini agent;
              E35 STORM vs Gemini agent; E4 sim. user vs no feedback
  rendered_rubric   page screenshots (code/render_reports.py) of every report in the paper's comparisons (plan v8 readability)
  rendered_pairwise visual-subset topics: ScienceSage vs STORM and ScienceSage vs Gemini agent
  pairwise_scorecard / pairwise_12d   plan v8 pairwise schemes (LLM + scorecard; rendered pages, no metrics) for the
              paper's comparisons, both orders
Writes judgments/results/<task>.jsonl (rewritten each pass from cache) and judgments/stats.json.
Usage (inside a compute_submit job): python3 -I code/run_judging.py [--pilot] [--tasks rubric,jtbd,...]
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parent
sys.path.insert(0, str(HERE))
import judge, pg_auth  # noqa: E402
from runs_index import JUDGE_RESULTS, RUNS, run_dir, topics  # noqa: E402

JTBD_EXTRA = ("The reader is a consumer and product researcher at a consumer-goods company who works with the Jobs-To-Be-Done "
              "(JTBD) framework; prefer the report that better supports that work.\n")
TASKS = ("rubric", "jtbd", "citation", "uncited", "pairwise", "pairwise_verified", "pairwise_lenneutral", "pairwise_practitioner",
         "rendered_rubric", "rendered_pairwise", "pairwise_scorecard", "pairwise_12d")
# Plan v8 (2026-11-29; Publication/paper/draft_plan.md 8.7): readability (rendered rubric) for every report in the paper's
# comparisons, and two pairwise schemes on three equally weighted groups (verifiability, content, readability) for the 13
# comparisons of the pairwise table: A2 "pairwise_scorecard" (text + the judge's own 12 scores) and B "pairwise_12d" (page
# screenshots only, 12 aspects). PAIR_EXPS=E3,E5,E35 restricts the two schemes (e.g., baselines first).
V8_TASKS = ("pairwise_scorecard", "pairwise_12d")
V8_EXPS = {"E1", "E2", "E4", "E6", "E6J", "E6C", "E3", "E5", "E35"}
READ_CONDS = {"Auto", "Web", "Paper", "Patent", "SLR", "JTBDbyConsumer", "Free", "nofeedback", "simuser", "FreeCoPilot",
              "storm_upstream", "gemini_quickstart"}
# Secondary pairwise variants testing the author's reflections on the human check (2026-11-27): a length-neutral instruction
# (A) and an R&D-practitioner persona that values readability and structure (B); run for the paper's pairwise comparisons.
VARIANT_TASKS = ("pairwise_lenneutral", "pairwise_practitioner")
VARIANT_EXPS = {"E1", "E2", "E4", "E6", "E6J", "E6C", "E3", "E5", "E35"}
# Secondary metric (plan v7.1): pairwise with each report's verification shown to the judge. Run for every comparison in the
# paper's pairwise table: the SS-DR components (sources E1, styles E2/E6/E6J, CoPilot E4/E6C) and the baselines
# (E3, E5, E35; E6S/E6G are also judged but not tabulated). Extended to the components on 2026-11-27 (author request).
VERIFIED_EXPS = {"E1", "E2", "E4", "E6", "E6J", "E6C", "E3", "E5", "E35", "E6S", "E6G"}
PILOT = {"pub01", "pg02"}


def ready(d):
    return (d / "report_norm.md").exists()


def verification(j, d, report):
    """This judge's own citation check and uncited-claim check of the report (cached calls), as a text note."""
    evf = d / "evidence.json"
    check = judge.citation_check(j, report, json.load(open(evf))) if evf.exists() else None
    return judge.verification_note(check, judge.uncited_check(j, report))


def pages(d):
    return sorted((d / "render").glob("page_*.jpg"))


def build_items(T, pilot):
    rub, jt, cit, pairs, rrub, rpairs = [], [], [], [], [], []
    keep = (lambda tid: tid in PILOT) if pilot else (lambda tid: True)
    for exp_dir in sorted(p for p in RUNS.glob("*") if p.is_dir() and p.name[0] in "EV"):
        for cond_dir in sorted(exp_dir.iterdir()):
            for d in sorted(cond_dir.iterdir()):
                if not d.is_dir() or not ready(d) or d.name not in T or not keep(d.name):
                    continue
                item = {"exp": exp_dir.name, "cond": cond_dir.name, "topic_id": d.name, "dir": str(d), "pg": False}
                rub.append(item)
                if item["exp"] == "E2":
                    jt.append(item)
                if json.load(open(d / "norm_meta.json")).get("evidence_available"):
                    cit.append(item)

    def pair(exp, a, b, tid, extra=""):
        da, db = run_dir(a, tid), run_dir(b, tid)
        if ready(da) and ready(db):
            pairs.append({"exp": exp, "topic_id": tid, "A": str(da), "B": str(db), "A_cond": a, "B_cond": b, "extra": extra})

    for tid, t in T.items():
        if not keep(tid):
            continue
        for c in ("Web", "Paper", "Patent") + (("SLR",) if t["group"] == "internal" else ()):
            pair("E1", "Auto", c, tid)
        pair("E3", "Auto", "storm_upstream", tid)
        pair("E5", "Auto", "gemini_quickstart", tid)
        pair("E35", "storm_upstream", "gemini_quickstart", tid)
        pair("V1", "Auto", "AutoV1", tid)  # ScienceSage v2 vs v1 (ablation)
        # plan v7.1, Free style: vs Wiki (style ablation), vs STORM, vs the Gemini agent
        pair("E6", "Free", "Auto", tid)
        pair("E6S", "Free", "storm_upstream", tid)
        pair("E6G", "Free", "gemini_quickstart", tid)
        if t["group"] == "internal":
            pair("E2", "JTBDbyConsumer", "Auto", tid, JTBD_EXTRA)
            wiki = run_dir("Auto", tid)
            if ready(wiki):  # JTBD rubric also on the Wiki counterpart
                jt.append({"exp": "E2", "cond": "wikipedia", "topic_id": tid, "dir": str(wiki), "pg": False})
            pair("E6J", "Free", "JTBDbyConsumer", tid, JTBD_EXTRA)  # Free vs JTBD (same reader framing as E2)
            free = run_dir("Free", tid)
            if ready(free):
                jt.append({"exp": "E6", "cond": "Free", "topic_id": tid, "dir": str(free), "pg": False})
        else:
            pair("E4", "simuser", "nofeedback", tid)
            pair("E6C", "FreeCoPilot", "simuser", tid)  # CoPilot with sim. user: Free vs Wiki style
        if t.get("visual"):
            for b in ("storm_upstream", "gemini_quickstart"):
                da, db = run_dir("Auto", tid), run_dir(b, tid)
                if pages(da) and pages(db):
                    rpairs.append({"exp": "R", "topic_id": tid, "A": str(da), "B": str(db), "A_cond": "Auto", "B_cond": b})
            for b in ("Auto", "gemini_quickstart"):  # Free style, rendered view
                da, db = run_dir("Free", tid), run_dir(b, tid)
                if pages(da) and pages(db):
                    rpairs.append({"exp": "R", "topic_id": tid, "A": str(da), "B": str(db), "A_cond": "Free", "B_cond": b})
    rrub += [{"exp": "R", "cond": it["cond"], "topic_id": it["topic_id"], "dir": it["dir"]} for it in rub
             if it["cond"] in READ_CONDS and pages(Path(it["dir"]))]
    return rub, jt, cit, pairs, rrub, rpairs


def load_scores():
    """This judge's stored scores per report: {(cond, topic_id, judge): {...}} from the result files of earlier passes."""
    def rows(name):
        f = JUDGE_RESULTS / f"{name}.jsonl"
        return [json.loads(l) for l in open(f)] if f.exists() else []
    S = {}
    for r in rows("citation"):
        if r.get("n_claims"):
            S.setdefault((r["cond"], r["topic_id"], r["judge"]), {}).update(
                precision=r["precision"], recall_full=r["recall_full"], credible=r["credible_support"])
    for r in rows("uncited"):
        if r.get("uncited_claim_share") is not None:
            S.setdefault((r["cond"], r["topic_id"], r["judge"]), {})["uncited"] = r["uncited_claim_share"]
    for name, key in (("rubric", "content"), ("rendered_rubric", "readability")):
        for r in rows(name):
            S.setdefault((r["cond"], r["topic_id"], r["judge"]), {})[key] = r.get("scores") or {}
    return S


def scorecard_text(S, j, cond, tid):
    s = S.get((cond, tid, j), {})
    f = lambda k, fmt="{:.2f}": fmt.format(s[k]) if s.get(k) is not None else "not available"
    c, r = s.get("content", {}), s.get("readability", {})
    g = lambda d, k: str(d[k]) if k in d else "n/a"
    unc = f"{100 * s['uncited']:.0f}% of prose sentences" if s.get("uncited") is not None else "not available"
    return (f"- Verifiability (checked against the passages this report's system retrieved): citation precision {f('precision')}; "
            f"share of sampled cited sentences fully supported {f('recall_full')}; share fully supported by a credible source "
            f"{f('credible')}; factual claims without a citation: {unc}.\n"
            f"- Content (1-5): relevance {g(c, 'relevance')}, goal alignment {g(c, 'goal_alignment')}, coverage {g(c, 'coverage')}, "
            f"breadth {g(c, 'breadth')}.\n"
            f"- Readability (1-5, judged on the rendered pages): visual clarity {g(r, 'visual_clarity')}, usefulness of visual aids "
            f"{g(r, 'visual_aids')}, visual correctness {g(r, 'visual_correctness')}, overall presentation {g(r, 'overall_presentation')}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    pg_auth.load_repo_env()
    T = topics()
    rub, jt, cit, pairs, rrub, rpairs = build_items(T, a.pilot)
    tasks = set(a.tasks.split(","))
    out_dir = JUDGE_RESULTS; out_dir.mkdir(parents=True, exist_ok=True)
    results = {k: [] for k in TASKS}
    lock = threading.Lock()
    work = []
    for j in judge.JUDGES:
        if "rubric" in tasks:
            work += [("rubric", j, it) for it in rub]
        if "jtbd" in tasks:
            work += [("jtbd", j, it) for it in jt]
        if "citation" in tasks:
            work += [("citation", j, it) for it in cit]
        if "uncited" in tasks:
            work += [("uncited", j, it) for it in rub]
        if "pairwise" in tasks:
            for p in pairs:
                work += [("pairwise", j, dict(p, order="AB")), ("pairwise", j, dict(p, order="BA"))]
        for vt in VARIANT_TASKS:
            if vt in tasks:
                for p in pairs:
                    if p["exp"] in VARIANT_EXPS:
                        work += [(vt, j, dict(p, order="AB")), (vt, j, dict(p, order="BA"))]
        if "pairwise_verified" in tasks:
            for p in pairs:
                if p["exp"] in VERIFIED_EXPS:
                    work += [("pairwise_verified", j, dict(p, order="AB")), ("pairwise_verified", j, dict(p, order="BA"))]
        if "rendered_rubric" in tasks:
            work += [("rendered_rubric", j, it) for it in rrub]
        exps8 = set(os.environ["PAIR_EXPS"].split(",")) if os.environ.get("PAIR_EXPS") else V8_EXPS
        for vt in V8_TASKS:
            if vt in tasks:
                for p in pairs:
                    if p["exp"] in V8_EXPS and p["exp"] in exps8:
                        work += [(vt, j, dict(p, order="AB")), (vt, j, dict(p, order="BA"))]
        if "rendered_pairwise" in tasks:
            for p in rpairs:
                work += [("rendered_pairwise", j, dict(p, order="AB")), ("rendered_pairwise", j, dict(p, order="BA"))]
    print(f"items: rubric={len(rub)} jtbd={len(jt)} citation={len(cit)} pairs={len(pairs)} rendered={len(rrub)}/"
          f"{len(rpairs)} -> calls(approx)={len(work)}", flush=True)
    S = load_scores() if "pairwise_scorecard" in tasks else {}
    sem = {j: threading.Semaphore(int(os.environ.get(f"CONC_{j.upper()}", "8"))) for j in judge.JUDGES}

    def do(task, j, it):
        with sem[j]:
            gl = T[it["topic_id"]]["purpose"]; tp = T[it["topic_id"]]["topic"]  # E4: the hidden WildSeek intent
            if task in V8_TASKS:
                extra, small, raw = it.get("extra", ""), False, {}
                if task == "pairwise_scorecard":
                    ra, rb = (Path(it["A"]) / "report_norm.md").read_text(), (Path(it["B"]) / "report_norm.md").read_text()
                    ca, cb = scorecard_text(S, j, it["A_cond"], it["topic_id"]), scorecard_text(S, j, it["B_cond"], it["topic_id"])
                    first, second, c1, c2 = (ra, rb, ca, cb) if it["order"] == "AB" else (rb, ra, cb, ca)
                    w, raw = judge.pairwise_scorecard(j, first, second, c1, c2, tp, gl, extra)
                else:
                    pa, pb = pages(Path(it["A"])), pages(Path(it["B"]))
                    first, second = (pa, pb) if it["order"] == "AB" else (pb, pa)
                    w, raw, small = judge.pairwise_12d(j, first, second, tp, gl, extra)
                win = "tie" if w == "tie" else (("A" if w == "first" else "B") if it["order"] == "AB" else ("B" if w == "first" else "A"))
                return task, {**{k: it[k] for k in ("exp", "topic_id", "A_cond", "B_cond", "order")}, "judge": j,
                              "position_winner": w, "winner": win, "groups": raw.get("groups"), "aspects": raw.get("aspects"),
                              "downscaled": small, "rationale": raw.get("rationale")}
            if task in ("pairwise", "pairwise_verified", "rendered_pairwise") + VARIANT_TASKS:
                if task in VARIANT_TASKS:
                    ra, rb = (Path(it["A"]) / "report_norm.md").read_text(), (Path(it["B"]) / "report_norm.md").read_text()
                    first, second = (ra, rb) if it["order"] == "AB" else (rb, ra)
                    w, raw = judge.pairwise_variant(j, task, first, second, tp, gl, it.get("extra", ""))
                elif task == "pairwise":
                    ra, rb = (Path(it["A"]) / "report_norm.md").read_text(), (Path(it["B"]) / "report_norm.md").read_text()
                    first, second = (ra, rb) if it["order"] == "AB" else (rb, ra)
                    w, raw = judge.pairwise(j, first, second, tp, gl, it.get("extra", ""))
                elif task == "pairwise_verified":
                    ra, rb = (Path(it["A"]) / "report_norm.md").read_text(), (Path(it["B"]) / "report_norm.md").read_text()
                    na, nb = verification(j, Path(it["A"]), ra), verification(j, Path(it["B"]), rb)
                    first, second, n1, n2 = (ra, rb, na, nb) if it["order"] == "AB" else (rb, ra, nb, na)
                    w, raw = judge.pairwise_verified(j, first, second, n1, n2, tp, gl, it.get("extra", ""))
                else:
                    pa, pb = pages(Path(it["A"])), pages(Path(it["B"]))
                    first, second = (pa, pb) if it["order"] == "AB" else (pb, pa)
                    w, raw = judge.rendered_pairwise(j, first, second, tp, gl)
                win = "tie" if w == "tie" else (("A" if w == "first" else "B") if it["order"] == "AB" else ("B" if w == "first" else "A"))
                return task, {**{k: it[k] for k in ("exp", "topic_id", "A_cond", "B_cond", "order")}, "judge": j,
                              "position_winner": w, "winner": win, "criteria": raw.get("criteria"), "rationale": raw.get("rationale")}
            base = {k: it[k] for k in ("exp", "cond", "topic_id")}
            if task == "rendered_rubric":
                sc, raw = judge.rendered_rubric(j, pages(Path(it["dir"])), tp, gl)
                return task, {**base, "judge": j, "scores": sc,
                              **{k: raw.get(k) for k in ("n_tables_seen", "n_diagrams_seen", "n_equations_seen")}}
            rep = (Path(it["dir"]) / "report_norm.md").read_text()
            if task == "rubric":
                sc, raw = judge.rubric(j, rep, tp, gl, include_pg=it["pg"])
                return task, {**base, "judge": j, "scores": sc}
            if task == "jtbd":
                sc, raw = judge.jtbd_rubric(j, rep, tp, gl)
                return task, {**base, "judge": j, "scores": sc}
            if task == "uncited":
                r = judge.uncited_check(j, rep)
                return task, {**base, "judge": j, **(r or {"n_sentences": 0})}
            ev = json.load(open(Path(it["dir"]) / "evidence.json"))
            r = judge.citation_check(j, rep, ev)
            return task, {**base, "judge": j, **({k: v for k, v in r.items() if k != "claims"} if r else {"n_claims": 0})}

    t0 = time.time(); n = 0; errs = 0
    with ThreadPoolExecutor(max_workers=sum(int(os.environ.get(f"CONC_{j.upper()}", "8")) for j in judge.JUDGES)) as ex:
        futs = [ex.submit(do, *w) for w in work]
        for f in as_completed(futs):
            try:
                task, rec = f.result()
                with lock:
                    results[task].append(rec)
            except Exception as e:
                errs += 1
                print("ERROR", type(e).__name__, str(e)[:300], flush=True)
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(work)} done, {errs} errors, {time.time() - t0:.0f}s, stats={judge.STATS}", flush=True)
    for k, v in results.items():
        if k in tasks:
            with open(out_dir / f"{k}.jsonl", "w") as f:
                for r in v:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"stats": judge.STATS, "errors": errs, "seconds": round(time.time() - t0, 1)}, open(out_dir.parent / f"stats_{out_dir.name}.json", "w"), indent=1)
    print("done", judge.STATS, "errors", errs, flush=True)


if __name__ == "__main__":
    main()
