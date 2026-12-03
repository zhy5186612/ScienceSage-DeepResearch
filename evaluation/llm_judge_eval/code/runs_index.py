"""Run layout: condition name -> run folder (shared by orchestrate.py, run_judging.py, aggregate.py,
scorecard.py). Environment:
    EVAL_RUNS     runs folder under llm_judge_eval/ (default "runs"; development: "runs_dev")
    EVAL_TOPICS   topic file under config/ (default "topics_v6.jsonl"; development: "topics_dev.jsonl")
    JUDGE_RESULTS judgment results folder (default "judgments/results")"""
import json
import os
from pathlib import Path

EV = Path(__file__).resolve().parents[1]
RUNS = EV / os.environ.get("EVAL_RUNS", "runs")
TOPICS_FILE = EV / "config" / os.environ.get("EVAL_TOPICS", "topics_v6.jsonl")
JUDGE_RESULTS = EV / os.environ.get("JUDGE_RESULTS", "judgments/results")
COND_DIR = {
    "Auto": "E1/Auto", "Web": "E1/Web", "Paper": "E1/Paper", "Patent": "E1/Patent", "SLR": "E1/SLR",
    "JTBDbyConsumer": "E2/JTBDbyConsumer",
    "storm_upstream": "E3/storm_upstream",
    "nofeedback": "E4/nofeedback", "simuser": "E4/simuser",
    "gemini_quickstart": "E5/gemini_quickstart",
    "AutoV1": "V1/AutoV1",  # ScienceSage v1 (plan v6 snapshot), for the v1 -> v2 ablation
    "Free": "E6/Free", "FreeCoPilot": "E6/FreeCoPilot",  # plan v7.1: Free style (AutoPilot; CoPilot with sim. user)
}
# Display names for tables
LABEL = {"AutoV1": "ScienceSage v1 (Auto)", "Auto": "ScienceSage (Auto)", "storm_upstream": "STORM", "gemini_quickstart": "Gemini agent",
         "JTBDbyConsumer": "JTBD", "simuser": "CoPilot + sim. user", "nofeedback": "CoPilot, no feedback",
         "Free": "ScienceSage Free (Auto)", "FreeCoPilot": "CoPilot Free + sim. user"}


def run_dir(cond, topic_id):
    return RUNS / COND_DIR[cond] / topic_id


def run_id(cond, topic_id):
    return f"{COND_DIR[cond]}/{topic_id}"


def topics():
    return {t["id"]: t for t in (json.loads(l) for l in open(TOPICS_FILE))}
