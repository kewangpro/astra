#!/usr/bin/env bash
# Run the Astra backend and restart it if it dies abnormally.
#
# A hard crash (e.g. a native abort) used to leave the backend down until someone
# noticed. On startup the lifespan hook already resets interrupted missions to
# PENDING and restarts their loops, so a quick respawn is all that's missing.
#
#   exit 0                    -> clean stop, do not restart
#   SIGTERM/SIGINT to this    -> stop the backend, do not restart
#   any other exit / signal   -> restart after a short backoff
#
# Gives up after MAX_CRASHES abnormal exits inside WINDOW_S seconds, so a boot-time
# crash loop cannot spin forever.
set -u

# Prevent macOS OpenBLAS / OpenMP thread-pool crashes (SIGSEGV in gemm_thread_n
# or SIGABRT on duplicate libomp init when Torch + NumPy + MLX coexist).
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

PORT="${1:-8200}"
UVICORN="${UVICORN:-.venv/bin/uvicorn}"
MAX_CRASHES="${ASTRA_MAX_CRASHES:-5}"
WINDOW_S="${ASTRA_CRASH_WINDOW_S:-300}"
BACKOFF_S="${ASTRA_RESTART_BACKOFF_S:-3}"

child=""
stopping=0
trap 'stopping=1; [ -n "$child" ] && kill "$child" 2>/dev/null' TERM INT

crashes=()
while [ "$stopping" -eq 0 ]; do
  "$UVICORN" backend.main:app --host 0.0.0.0 --port "$PORT" &
  child=$!
  wait "$child"
  code=$?
  child=""
  [ "$stopping" -eq 1 ] && break
  [ "$code" -eq 0 ] && break

  now=$(date +%s)
  recent=()
  for t in "${crashes[@]+"${crashes[@]}"}"; do
    [ $((now - t)) -lt "$WINDOW_S" ] && recent+=("$t")
  done
  crashes=("${recent[@]+"${recent[@]}"}" "$now")
  echo "[run_backend] backend exited abnormally (code=$code); ${#crashes[@]} crash(es) in last ${WINDOW_S}s" >&2
  if [ "${#crashes[@]}" -ge "$MAX_CRASHES" ]; then
    echo "[run_backend] giving up after $MAX_CRASHES crashes in ${WINDOW_S}s" >&2
    exit 1
  fi
  sleep "$BACKOFF_S"
done
