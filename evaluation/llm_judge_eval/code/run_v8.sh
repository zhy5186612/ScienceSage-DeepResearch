#!/bin/bash
# Plan v8 chain (Publication/paper/draft_plan.md 8.7), unattended, on this host (Chrome + CDN for rendering):
# render the remaining reports -> readability judging -> scorecard -> A2 and B on the baselines (E3, E5, E35) -> scorecard
# -> A2 and B on all 12 comparisons -> scorecard. Each judging pass is repeated once when it logged errors (cached calls are
# free). Stage markers in results/v8/: STAGE_readability_done, STAGE_baselines_done, STAGE_all_done.
# Usage: bash code/run_v8.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/v8
log() { echo "[$(date '+%F %T')] $*"; }
judge_pass() {  # judge_pass <tasks> [PAIR_EXPS]
  for attempt in 1 2; do
    log "judging $1 ${2:+(PAIR_EXPS=$2)} attempt $attempt"
    PAIR_EXPS="${2:-}" python3 -I code/run_judging.py --tasks "$1" | tail -3
    errs=$(python3 -c "import json;print(json.load(open('judgments/stats_results.json'))['errors'])")
    [ "$errs" = "0" ] && break
    log "  $errs errors; retrying"
  done
}
log "render"; python3 -I code/render_reports.py | grep -vc "^$" | xargs -I{} echo "  rendered/checked {} reports"
judge_pass rendered_rubric
python3 -I code/scorecard.py > /dev/null && touch results/v8/STAGE_readability_done && log "scorecard after readability"
judge_pass pairwise_scorecard E3,E5,E35
judge_pass pairwise_12d E3,E5,E35
python3 -I code/scorecard.py > /dev/null && touch results/v8/STAGE_baselines_done && log "scorecard after baselines"
judge_pass pairwise_scorecard
judge_pass pairwise_12d
python3 -I code/scorecard.py > /dev/null && touch results/v8/STAGE_all_done && log "scorecard after all comparisons"
log "done"
