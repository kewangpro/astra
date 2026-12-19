#!/usr/bin/env bash
# Phase 149/152 path-verify smokes — one mission at a time.
#
# Refuses to dispatch while any non-terminal mission exists.
# Ordered: rpt_smoke_v1 → grpo_packed_async_smoke_v1 → grft_harvest_smoke_v1
# Optional Mini CLI: grft_harvest (set RUN_GRFT_CLI=1).
# Phase 152: path_verify recipes reach true **completed** (no metric-loop / cancel).
#
# Usage:
#   ./scripts/smoke_phase149.sh
#   API=http://127.0.0.1:8200 SKIP_RPT=1 ./scripts/smoke_phase149.sh
#   RUN_GRFT_CLI=1 ASTRA_SANDBOX_HOST=mac-mini-64.local ./scripts/smoke_phase149.sh
set -euo pipefail

API="${API:-http://127.0.0.1:8200}"
POLL_S="${POLL_S:-20}"
MAX_POLLS="${MAX_POLLS:-90}"
MINI_HOST="${ASTRA_SANDBOX_HOST:-mac-mini-64.local}"
MINI_PYTHON="${ASTRA_SANDBOX_PYTHON:-/Users/kewang/finetune-env/bin/python}"
SKIP_RPT="${SKIP_RPT:-0}"
RUN_GRFT_CLI="${RUN_GRFT_CLI:-0}"

NON_TERM='running|evaluating|planning|training|dispatched|cancelling|pending'
TERM_OK='completed'
TERM_BAD='failed|cancelled|stalled'

die() { echo "ERROR: $*" >&2; exit 1; }
info() { echo "→ $*" >&2; }

assert_idle() {
  local active
  active="$(python3 - <<PY
import json, urllib.request
API = "${API}"
NON = set("running evaluating planning training dispatched cancelling pending".split())
with urllib.request.urlopen(API + "/missions") as r:
    ms = json.load(r)
active = [m for m in ms if (m.get("status") or "").lower() in NON]
for m in active:
    print(m.get("id", ""), m.get("status"), (m.get("goal") or "")[:60])
if active:
    raise SystemExit(1)
PY
)" || {
    echo "$active" >&2
    die "non-terminal mission(s) present; refuse to dispatch"
  }
  info "idle OK"
}

dispatch() {
  local recipe="$1"
  local body="${2:-}"
  [[ -n "$body" ]] || body="{}"
  assert_idle
  info "dispatch $recipe body=$body"
  local resp mid attempt http_code
  resp=""
  for attempt in 1 2 3 4 5; do
    http_code="$(curl -sS -o /tmp/astra_dispatch_body.$$ -w "%{http_code}" -X POST \
      "$API/recipes/${recipe}/dispatch" \
      -H 'Content-Type: application/json' \
      -d "$body")"
    resp="$(cat /tmp/astra_dispatch_body.$$ 2>/dev/null || true)"
    rm -f /tmp/astra_dispatch_body.$$
    if [[ "$http_code" == "201" ]] && [[ -n "$resp" ]]; then
      break
    fi
    info "dispatch attempt $attempt failed http=$http_code body_len=${#resp}"
    resp=""
    sleep "$((attempt * 2))"
  done
  [[ -n "$resp" ]] || die "dispatch failed after retries (recipe=$recipe)"
  mid="$(python3 -c "import json,sys; print(json.load(sys.stdin)['mission_id'])" <<<"$resp")" \
    || die "dispatch JSON invalid: $resp"
  [[ -n "$mid" ]] || die "no mission_id from dispatch: $resp"
  echo "$mid"
}

wait_terminal() {
  local mid="$1"
  local label="${2:-mission}"
  local i st
  for ((i = 0; i < MAX_POLLS; i++)); do
    st="$(curl -sf "$API/missions/$mid" | python3 -c "import json,sys; print(json.load(sys.stdin).get('status','').lower())")"
    info "poll $label $i: $st ($mid)"
    if [[ "$st" =~ ^($TERM_OK)$ ]]; then
      return 0
    fi
    if [[ "$st" =~ ^($TERM_BAD)$ ]]; then
      curl -sf "$API/missions/$mid" | python3 -c "import json,sys; m=json.load(sys.stdin); print('error_log:', m.get('error_log'))" >&2 || true
      die "$label ended status=$st"
    fi
    sleep "$POLL_S"
  done
  die "$label timed out after $((MAX_POLLS * POLL_S))s"
}

echo "=== Phase 149 smoke (API=$API) ==="
curl -sf "$API/health" >/dev/null || die "API health failed at $API"
assert_idle

SUMMARY=()

if [[ "$SKIP_RPT" != "1" ]]; then
  MID="$(dispatch rpt_smoke_v1 '{}')"
  wait_terminal "$MID" rpt_smoke_v1
  SUMMARY+=("rpt_smoke_v1 completed $MID")
else
  SUMMARY+=("rpt_smoke_v1 skipped")
fi

MID="$(dispatch grpo_packed_async_smoke_v1 '{"use_case":"ensemble"}')"
wait_terminal "$MID" grpo_packed_async_smoke_v1
SUMMARY+=("grpo_packed_async_smoke_v1 completed $MID")

MID="$(dispatch grft_harvest_smoke_v1 '{"use_case":"ensemble"}')"
wait_terminal "$MID" grft_harvest_smoke_v1
SUMMARY+=("grft_harvest_smoke_v1 completed $MID")

if [[ "$RUN_GRFT_CLI" == "1" ]]; then
  info "Mini grft_harvest CLI on $MINI_HOST"
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$MINI_HOST" \
    "mkdir -p /tmp/astra_smoke/grft && cd /Users/kewang/astra-pkg && \
     PYTHONUNBUFFERED=1 $MINI_PYTHON -m astrarl.cli grft_harvest \
       --model mlx-community/gemma-3-1b-it-4bit \
       --out-dir /tmp/astra_smoke/grft \
       --max-tasks 2 --seed-rollouts 1 --evolution-rounds 1 \
       --branches-per-round 1 --max-turns 4 --max-tokens 48 \
       --temp 0.8 --rollout-backend mlx --fact-extractor deterministic \
       --val-ratio 0.5 --seed 42 && test -f /tmp/astra_smoke/grft/harvest_summary.json"
  SUMMARY+=("grft_harvest_cli OK /tmp/astra_smoke/grft/harvest_summary.json")
fi

echo "=== Phase 149 smoke summary ==="
for line in "${SUMMARY[@]}"; do
  echo "  PASS $line"
done
echo "OK"
