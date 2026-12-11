#!/usr/bin/env bash
# Whole-run A/B of Fool v32260 with batched GPU inference: starts the inference servers (gpu/infer_server.py, one or
# more per GPU), launches K run_eval shards per variant with --infer remote:SOCKET, waits, and stops the servers.
#
# usage: run_ab.sh [-o OUTDIR] [-s START] [-n COUNT] [-k SHARDS] [-g GPUS] [-m SERVERS_PER_GPU] [VARIANT ...]
#   VARIANT: greedy | df (greedy --draw-first) | lethal (--lethal) | reorder (--reorder)
#            | vo (--veto --overblock) | rules (--rules all: every rule, as the live advisor, card swaps too)
#            | rules-noswap (--rules all --no-swap: every rule but rule 2's card swaps)
#            | swap (--reorder --swap)
#            | rules-nonext (--rules all --no-next-lethal: every rule but the next-turn lethal rule)
#            | next-lethal (--next-lethal)
#            | ad (--ad: AD tree search in Boss/Elite fights) | rules-ad (--rules all --ad)
#            | mcts-be | mcts-all                                       (default: greedy df)
#            | audit (examples/value_audit: the value head's Bellman residual and sibling ranks at
#              Boss/Elite decisions; VA_WORLDS [16], VA_CANDS [4], VA_STRIDE [10])
#            | fight-label (examples/fight_label: fight-outcome labels for the fight value net; FL_ARGS extra flags;
#              output OUTDIR/fight-label/s<k>.jsonl.gz)
#            | fight-eval (examples/fight_eval: many-world labels and sibling moves for the fight net; FE_NET the
#              net file, FE_ARGS extra flags)
#            | boss2-eval (examples/boss2_eval: act-3 second boss from V(s) snapshots; SEEDS = the task file, FE_NET,
#              FE_ARGS e.g. "--policies C --worlds 4")
#            | seg-net-audit (examples/seg_net_audit: S2 for search_net: policy, greedy, search and AD plays played
#              to the fight's end by greedy + rules; FE_NET, FE_ARGS)
#            | seg-net-check (examples/seg_net_check: the segment search's direct leaf frames against the host's,
#              and search_net's costs; FE_NET, FE_ARGS)
#            | seg-audit (examples/seg_audit: greedy vs AD vs segment search picks at AD-gated
#              Boss/Elite decisions, played to the fight's end; VA_WORLDS [16], VA_STRIDE [18])
#   SHARDS:  run_eval processes per variant (default 200)
#   GPUS:    comma list of GPU indices (default: every GPU nvidia-smi lists)
# Environment (defaults in brackets):
#   BIN     run_eval binary              [$HERE/../../../../../target/release/examples/run_eval]
#   CKPT    v32260 PyTorch checkpoint     [/root/mcts_eval/model/v32260_ema.pt]
#   MODEL   v32260 ONNX (tract variants)  [/root/mcts_eval/model/fool_v32260.onnx]
#   SEEDS   seed list                     [/root/mcts_eval/seeds/RV1.json]
#   PY      python with torch             [python]
#   SERVER_ARGS  extra infer_server.py flags (e.g. "--deadline-ms 3 --max-batch 256")
#   RUN_ARGS     extra run_eval flags for every variant (e.g. "--dread --telemetry")
#   SERVER_CPUS  comma list, one CPU per server in launch order: each server is pinned to its CPU, and the workers to
#                every other CPU but those and their hyperthread siblings (a reply's wakeup otherwise lets the woken
#                worker take the server's core; see experiments/advisor/throughput_rules_ad.md)
#   CLIENT_NICE  niceness of the workers (e.g. 5), so a server is not preempted by them
#   INFER=tract  plays the variants on tract instead (no servers): the baseline
#
# Output: OUTDIR/<variant>/s<k>.jsonl (+ .log), OUTDIR/server_<gpu>_<m>.log (batch sizes, frames/s), OUTDIR/gpu.log
# (nvidia-smi samples). Re-running the same command resumes (each shard skips the seeds its file holds).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${BIN:-$HERE/../../../../../target/release/examples/run_eval}"
CKPT="${CKPT:-/root/mcts_eval/model/v32260_ema.pt}"
MODEL="${MODEL:-/root/mcts_eval/model/fool_v32260.onnx}"
SEEDS="${SEEDS:-/root/mcts_eval/seeds/RV1.json}"
PY="${PY:-python}"
INFER="${INFER:-remote}"
OUT="$PWD/ab_out"
START=0
COUNT=2000
K=200
M=1
GPUS=""
while getopts "o:s:n:k:g:m:" opt; do
  case "$opt" in
    o) OUT="$OPTARG" ;;
    s) START="$OPTARG" ;;
    n) COUNT="$OPTARG" ;;
    k) K="$OPTARG" ;;
    g) GPUS="$OPTARG" ;;
    m) M="$OPTARG" ;;
    *) sed -n '2,22p' "$0"; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(greedy df)
[ -z "$GPUS" ] && [ "$INFER" = remote ] && GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
SOCKDIR="$(mktemp -d /tmp/adinfer.XXXXXX)"

servers=()
workers=()
monitor=""
cleanup() {
  trap - EXIT INT TERM
  [ ${#workers[@]} -gt 0 ] && kill "${workers[@]}" 2>/dev/null || true
  [ ${#servers[@]} -gt 0 ] && kill "${servers[@]}" 2>/dev/null || true
  [ -n "$monitor" ] && kill "$monitor" 2>/dev/null || true
  wait 2>/dev/null || true
  rm -rf "$SOCKDIR"
}
trap cleanup EXIT
trap 'echo "interrupted"; exit 130' INT TERM

socks=()
srv_cpus=()
[ -n "${SERVER_CPUS:-}" ] && IFS=, read -ra srv_cpus <<< "$SERVER_CPUS"
client_cpus=""
if [ ${#srv_cpus[@]} -gt 0 ]; then
  declare -A taken=()
  for c in "${srv_cpus[@]}"; do
    taken[$c]=1
    for s in $(tr ',' ' ' < "/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list" | sed 's/-/ /'); do taken[$s]=1; done
  done
  for ((c = 0; c < $(nproc --all); c++)); do [ -z "${taken[$c]:-}" ] && client_cpus+="${client_cpus:+,}$c"; done
fi
srv_prefix() { [ ${#srv_cpus[@]} -gt 0 ] && echo "taskset -c ${srv_cpus[$1]}"; }
client_prefix=()
[ -n "$client_cpus" ] && client_prefix+=(taskset -c "$client_cpus")
[ -n "${CLIENT_NICE:-}" ] && client_prefix+=(nice -n "$CLIENT_NICE")
if [ "$INFER" = remote ]; then
  IFS=, read -ra gl <<< "$GPUS"
  for g in "${gl[@]}"; do
    for ((m = 0; m < M; m++)); do
      s="$SOCKDIR/ad${g}_$m.sock"
      # shellcheck disable=SC2086
      $(srv_prefix ${#servers[@]}) "$PY" "$HERE/infer_server.py" --ckpt "$CKPT" --device "cuda:$g" --socket "$s" --log-every 30 ${SERVER_ARGS:-} \
        > "$OUT/server_${g}_$m.log" 2>&1 &
      servers+=($!)
      socks+=("$s")
    done
  done
  echo "starting ${#servers[@]} inference servers on GPUs $GPUS"
  for i in "${!socks[@]}"; do
    for ((t = 0; t < 300; t++)); do
      [ -S "${socks[$i]}" ] && break
      kill -0 "${servers[$i]}" 2>/dev/null || { echo "server ${socks[$i]} died:"; tail -5 "$OUT/server_"*.log; exit 1; }
      sleep 1
    done
    [ -S "${socks[$i]}" ] || { echo "server ${socks[$i]} did not start"; exit 1; }
  done
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > "$OUT/gpu.log" 2>&1 &
  monitor=$!
fi

export RAYON_NUM_THREADS=1
n=0
for v in "${VARIANTS[@]}"; do
  bin="$BIN"
  extra=(-v)
  case "$v" in
    audit)
      bin="$(dirname "$BIN")/value_audit"
      extra=()
      args=(--worlds "${VA_WORLDS:-16}" --cands "${VA_CANDS:-4}" --stride "${VA_STRIDE:-10}")
      ;;
    seg-audit)
      bin="$(dirname "$BIN")/seg_audit"
      extra=()
      args=(--worlds "${VA_WORLDS:-16}" --stride "${VA_STRIDE:-18}")
      ;;
    fight-label)
      bin="$(dirname "$BIN")/fight_label"
      extra=()
      # shellcheck disable=SC2206
      args=(${FL_ARGS:-})
      ;;
    boss2-eval)
      bin="$(dirname "$BIN")/boss2_eval"
      extra=()
      # shellcheck disable=SC2206
      args=(--net "${FE_NET:?FE_NET: the fight net (fight_nnue.bin)}" ${FE_ARGS:-})
      ;;
    seg-net-audit)
      bin="$(dirname "$BIN")/seg_net_audit"
      extra=()
      # shellcheck disable=SC2206
      args=(--net "${FE_NET:?FE_NET: the fight net (fight_nnue.bin)}" ${FE_ARGS:-})
      ;;
    seg-net-check)
      bin="$(dirname "$BIN")/seg_net_check"
      extra=()
      # shellcheck disable=SC2206
      args=(--net "${FE_NET:?FE_NET: the fight net (fight_nnue.bin)}" ${FE_ARGS:-})
      ;;
    fight-eval)
      bin="$(dirname "$BIN")/fight_eval"
      extra=()
      # shellcheck disable=SC2206
      args=(--net "${FE_NET:?FE_NET: the fight net (fight_nnue.bin)}" ${FE_ARGS:-})
      ;;
    greedy) args=(--mode greedy) ;;
    df) args=(--mode greedy --draw-first) ;;
    lethal) args=(--mode greedy --lethal) ;;
    reorder) args=(--mode greedy --reorder) ;;
    vo) args=(--mode greedy --veto --overblock) ;;
    rules) args=(--mode greedy --rules all) ;;
    ad) args=(--mode greedy --ad) ;;
    rules-ad) args=(--mode greedy --rules all --ad) ;;
    rules-noswap) args=(--mode greedy --rules all --no-swap) ;;
    swap) args=(--mode greedy --swap) ;;
    rules-nonext) args=(--mode greedy --rules all --no-next-lethal) ;;
    next-lethal) args=(--mode greedy --next-lethal) ;;
    mcts-be) args=(--mode mcts --rooms boss,elite) ;;
    mcts-all) args=(--mode mcts --rooms all) ;;
    *) echo "unknown variant $v" >&2; exit 2 ;;
  esac
  # shellcheck disable=SC2206
  args+=(${RUN_ARGS:-})
  # Auto-include --telemetry --record-actions whenever running run_eval against a sts2bench seed pool
  # (opt-out with NO_TELEMETRY=1; avoids re-running 10k evals just to collect telemetry/replays).
  if [ "${NO_TELEMETRY:-0}" != "1" ] && [ "$bin" = "$BIN" ] && [[ "$SEEDS" == *sts2bench* ]]; then
    [[ " ${args[*]} " == *" --telemetry "* ]] || args+=(--telemetry)
    [[ " ${args[*]} " == *" --record-actions "* ]] || args+=(--record-actions)
  fi
  mkdir -p "$OUT/$v"
  for ((k = 0; k < K; k++)); do
    if [ "$INFER" = remote ]; then
      inf="remote:${socks[$((n % ${#socks[@]}))]}"
    else
      inf=tract
    fi
    if [ "$v" = fight-label ]; then
      # Large output (AD frames): gzip it on the fly.
      "${client_prefix[@]}" "$bin" --seeds "$SEEDS" --start "$START" --count "$COUNT" --shard "$k/$K" --model "$MODEL" --infer "$inf" \
        "${args[@]}" --out /dev/stdout 2>>"$OUT/$v/s$k.log" | gzip -1 > "$OUT/$v/s$k.jsonl.gz" &
    else
      "${client_prefix[@]}" "$bin" --seeds "$SEEDS" --start "$START" --count "$COUNT" --shard "$k/$K" --model "$MODEL" --infer "$inf" \
        "${args[@]}" --out "$OUT/$v/s$k.jsonl" "${extra[@]}" 2>>"$OUT/$v/s$k.log" &
    fi
    workers+=($!)
    n=$((n + 1))
  done
  echo "$v: $K shards, seeds $START..$((START + COUNT - 1))"
done
echo "started ${#workers[@]} run_eval processes ($INFER); progress: cat $OUT/*/*.jsonl | wc -l"
t0=$(date +%s)
fail=0
for p in "${workers[@]}"; do wait "$p" || fail=$((fail + 1)); done
workers=()
echo "finished in $(( $(date +%s) - t0 )) s ($fail processes exited non-zero; exit 75 = inference server lost)"
for v in "${VARIANTS[@]}"; do
  echo "$v: $(cat "$OUT/$v"/*.jsonl 2>/dev/null | wc -l) runs"
done
