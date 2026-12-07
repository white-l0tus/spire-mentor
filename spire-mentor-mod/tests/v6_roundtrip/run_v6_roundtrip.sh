#!/usr/bin/env bash
# Wire v6 round trip on a recorded real-game session: the mod's FrameWire
# builds the v6 requests from the session's request log and frame log, the
# AlphaDefect SimAdvisor answers them (and the original log, for the old
# path's moves), and the mod's AdviceV6 reads the answers back.
# Exit 0 = every frame request came back v6, contract ok, usable.
#
# Usage: run_v6_roundtrip.sh <requests.jsonl> <frames.jsonl> <SimAdvisor> <model.onnx> <data-root> <out-dir>
#   requests.jsonl: SimAdvisor --record-requests of a frame_lane = shadow session
#   frames.jsonl:   the mod's frame log of the same session (kit_info + frame records)
#   SimAdvisor:     a Linux build of crates/sts2-alphadefect's SimAdvisor
#   model.onnx:     with its manifest (<stem>.manifest.json) beside it
set -euo pipefail
[[ $# -eq 6 ]] || { sed -n '2,13p' "$0" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
requests="$1" frames="$2" advisor="$3" model="$4" data_root="$5" out="$6"
DOTNET="${DOTNET:-dotnet}"
mkdir -p "$out" "$HERE/.build"
"$DOTNET" build "$HERE/V6RoundTrip.csproj" -c Release -nologo -v q \
  -p:BaseIntermediateOutputPath="$HERE/.build/obj/" \
  -p:MSBuildProjectExtensionsPath="$HERE/.build/obj/" \
  -o "$HERE/.build/bin" >"$HERE/.build/build.log" 2>&1 \
  || { cat "$HERE/.build/build.log" >&2; exit 3; }
rt() { "$DOTNET" "$HERE/.build/bin/V6RoundTrip.dll" "$@"; }
rt build "$requests" "$frames" "$out/v6_requests.jsonl"
for tag in v6 legacy; do
  corpus="$out/v6_requests.jsonl"
  [[ $tag == legacy ]] && corpus="$requests"
  "$advisor" --replay "$corpus" --brain recorded --no-coach --alphadefect-model "$model" \
    --data-root "$data_root" --out "$out/replies_$tag.jsonl" >"$out/replay_$tag.log" 2>&1
  tail -1 "$out/replay_$tag.log"
done
rt check "$out/v6_requests.jsonl" "$out/replies_v6.jsonl" "$out/replies_legacy.jsonl"
