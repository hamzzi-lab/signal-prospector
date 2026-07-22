#!/bin/bash
# Prospector nightly: for every active ICP, detect fresh signals, score, enrich
# the top leads, and draft outreach. Free-first; nothing is auto-sent.
# Schedule with cron, e.g.:
#   0 3 * * *  /path/to/prospector/scripts/nightly.sh >> /path/to/logs/nightly.log 2>&1
set -euo pipefail

# Resolve the repo root relative to this script so the job is location-independent.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate

LIMIT="${PROSPECTOR_NIGHTLY_LIMIT:-6}"
MINSCORE="${PROSPECTOR_NIGHTLY_MINSCORE:-70}"

# Iterate active ICP names (one per line) and run the pipeline for each.
python - <<'PY' | while IFS= read -r icp; do
from prospector import db, config
conn = db.init_db(config.DB_PATH)
for rec in db.list_icps(conn, active_only=True):
    print(rec["name"])
PY
  [ -z "$icp" ] && continue
  echo "=== Prospector pipeline: $icp ==="
  python cli.py run --icp "$icp" --limit "$LIMIT" --channel email --min-score "$MINSCORE" || \
    echo "pipeline failed for $icp"
done

# Retry email resolution for contacts still missing an email (e.g. people-first
# leads found while SearXNG was throttled). Global, one fail-soft pass; search
# conditions vary night to night so coverage fills in over time. Never fabricates.
FIRST_ICP=$(python - <<'PY'
from prospector import db, config
conn = db.init_db(config.DB_PATH)
icps = db.list_icps(conn, active_only=True)
print(icps[0]["name"] if icps else "")
PY
)
if [ -n "$FIRST_ICP" ]; then
  echo "=== Prospector re-enrich (retry missing emails) ==="
  python cli.py re-enrich --icp "$FIRST_ICP" --limit "${PROSPECTOR_REENRICH_LIMIT:-100}" || echo "re-enrich failed"
fi

# Draft the next cadence step for contacted, unanswered leads (draft-first).
python cli.py followups || echo "followups failed"

# Weekly optimization (cheap, idempotent) so drafts learn from any outcomes.
python cli.py optimize >/dev/null 2>&1 || true
echo "Prospector nightly done."
