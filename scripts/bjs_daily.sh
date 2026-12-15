#!/usr/bin/env bash
# BJS Soft Solutions daily lead batch.
# This script is prepared for scheduling but is never installed or enabled by this repository change.
# It discovers up to 30 USA-only leads, enriches contacts, and exports dated files.
# It never sends email or creates outreach drafts.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source .venv/bin/activate

ICP="${BJS_ICP_NAME:-BJS Soft Solutions - USA Digital Services}"
LIMIT="${BJS_DAILY_LIMIT:-30}"
MINSCORE="${BJS_MIN_SCORE:-60}"
STAMP="$(date -u +%Y-%m-%d)"
OUTDIR="${BJS_EXPORT_DIR:-$ROOT/data/bjs_daily}"
mkdir -p "$OUTDIR"

# Idempotent profile setup. Values are intentionally explicit so the USA-only scope
# and service intent survive a fresh database or a scheduled run.
python cli.py init-icp "$ICP" \
  --titles "Founder,Co-Founder,CEO,President,Owner,CTO,CIO,Chief Digital Officer,VP Engineering,VP Marketing,Director of Marketing,Head of Digital" \
  --industries "SaaS,software,technology,healthcare,financial services,professional services,education,nonprofit,ecommerce,manufacturing,logistics,real estate" \
  --geos "United States,USA,US" \
  --keywords "website redesign,website development,mobile app,custom software,software development,AI automation,workflow automation,SEO,AEO,digital marketing,dedicated developers,RFP,request for proposal,request for information,procurement,solicitation,statement of work,implementation partner,development agency" \
  --exclude "internship,student,staffing agency,recruiting agency,employment agency,job board,career portal" \
  --languages "en" >/dev/null

# Run discovery and enrichment only. Draft-first/no-send is enforced with --no-draft.
python cli.py run --icp "$ICP" --limit "$LIMIT" --min-score "$MINSCORE" --no-draft --channel email
python cli.py re-enrich --icp "$ICP" --limit "${BJS_REENRICH_LIMIT:-100}" || true

python cli.py export --xlsx "$OUTDIR/bjs_soft_solutions_${STAMP}.xlsx" --min-score "$MINSCORE"
python cli.py export --csv "$OUTDIR/bjs_soft_solutions_${STAMP}.csv" --min-score "$MINSCORE"

echo "BJS batch complete: up to $LIMIT leads, minimum score $MINSCORE, output $OUTDIR"
