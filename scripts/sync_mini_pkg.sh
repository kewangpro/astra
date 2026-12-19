#!/usr/bin/env bash
# Sync Astra platform packages to the remote Apple Silicon training host (Mini)
# and refresh the editable install in Mini's finetune-env so remote missions
# never drift behind local code (e.g., new packages like astrapretrain/astradata).
#
# Usage:
#   ./scripts/sync_mini_pkg.sh
#   ASTRA_SANDBOX_HOST=mac-mini-64.local ./scripts/sync_mini_pkg.sh
#   ENSEMBLE_FINETUNE_SRC=/path/to/ensemble/finetune ./scripts/sync_mini_pkg.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MINI_HOST="${ASTRA_SANDBOX_HOST:-mac-mini-64.local}"
MINI_PKG_ROOT="${ASTRA_PKG_ROOT:-/Users/kewang/astra-pkg}"
MINI_FINETUNE_DIR="${ASTRA_FINETUNE_DIR:-/Users/kewang/finetune}"
MINI_PYTHON="${ASTRA_SANDBOX_PYTHON:-/Users/kewang/finetune-env/bin/python}"
MINI_PIP="$(dirname "$MINI_PYTHON")/pip"
ENSEMBLE_FINETUNE_SRC="${ENSEMBLE_FINETUNE_SRC:-/Users/kewang/PyProjects/ensemble/finetune}"

SYNC_PATHS=(
  astragym
  astrarl
  astratune
  astrapretrain
  astra_plugin
  astradata
  astraeval
  envs
  demo_reasoning
  pyproject.toml
  README.md
)

cd "$REPO_ROOT"

echo "→ Syncing Astra platform packages to ${MINI_HOST}:${MINI_PKG_ROOT}/"
ssh "$MINI_HOST" "mkdir -p '${MINI_PKG_ROOT}'"

rsync -az --delete \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.DS_Store' \
  --exclude '*.egg-info' \
  "${SYNC_PATHS[@]}" \
  "${MINI_HOST}:${MINI_PKG_ROOT}/"

echo "→ Refreshing editable install in ${MINI_PIP}"
ssh "$MINI_HOST" "'${MINI_PIP}' install --no-deps -e '${MINI_PKG_ROOT}'"

if [[ -f "${ENSEMBLE_FINETUNE_SRC}/grpo.py" && -f "${ENSEMBLE_FINETUNE_SRC}/agrpo.py" ]]; then
  echo "→ Syncing Ensemble facades to ${MINI_HOST}:${MINI_FINETUNE_DIR}/"
  ssh "$MINI_HOST" "mkdir -p '${MINI_FINETUNE_DIR}'"
  rsync -az "${ENSEMBLE_FINETUNE_SRC}/grpo.py" "${ENSEMBLE_FINETUNE_SRC}/agrpo.py" \
    "${MINI_HOST}:${MINI_FINETUNE_DIR}/"
else
  echo "→ Skip Ensemble facades (missing ${ENSEMBLE_FINETUNE_SRC}/grpo.py)" >&2
fi

echo "→ Verifying platform imports on ${MINI_HOST}"
ssh "$MINI_HOST" "'${MINI_PYTHON}' -c 'import astragym, astrarl, astratune, astrapretrain, astra_plugin, astradata, astraeval; print(\"sync-mini OK:\", astrarl.__file__)'"
