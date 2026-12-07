#!/usr/bin/env bash
# Wire v6 round trip for every decision kind (design 7 W2-5): the AlphaDefect
# headless engine plays random runs, the live kit encodes every decision from
# a LiveContext filled the way the mod fills it, the mod's FrameKitReader /
# FrameWire write the frame log and the v6 requests (FrameDump), the
# AlphaDefect SimAdvisor answers them, and the mod's AdviceV6 reads the
# answers back (V6RoundTrip check). Card selects in and out of a fight, card
# rewards, bundles, the loot, the crystal sphere, events, rest sites, shops,
# chests and the map -- with use_potion_ooc candidates (potions granted at the
# start of a run, as the G1 map had Entropic Brew).
# Exit 0 = every frame came back as advice.v 6, contract ok, usable, every
# required kind answered, and a map frame with a potion among them.
#
# Usage: run_v6_roundtrip_screens.sh <engine-dir> <SimAdvisor> <model.onnx> <data-root> <out-dir>
#   engine-dir: the kit checkout's engine/ (Sts2Headless, catalog, the built
#               Sts2LiveFrame/bin/Release/net9.0/Sts2LiveFrame.dll)
#   SimAdvisor: a Linux build of crates/sts2-alphadefect's SimAdvisor
#   model.onnx: with its manifest (<stem>.manifest.json) beside it
# RUNS (default FOOL:6), POTION_RUNS (FOOL:3), RARE_RUNS (FOOL:3) size the corpora.
set -euo pipefail
[[ $# -eq 5 ]] || { sed -n '2,20p' "$0" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
engine="$1" advisor="$2" model="$3" data_root="$4" out="$5"
DOTNET="${DOTNET:-dotnet}"
mkdir -p "$out" "$HERE/.build"
"$DOTNET" build "$HERE/V6RoundTrip.csproj" -c Release -nologo -v q \
  -p:BaseIntermediateOutputPath="$HERE/.build/obj/" \
  -p:MSBuildProjectExtensionsPath="$HERE/.build/obj/" \
  -o "$HERE/.build/bin" >"$HERE/.build/build.log" 2>&1 \
  || { cat "$HERE/.build/build.log" >&2; exit 3; }
"$DOTNET" build "$HERE/FrameDump/FrameDump.csproj" -c Release -nologo -v q -p:Sts2EngineDir="$engine" \
  >"$HERE/.build/framedump.build.log" 2>&1 \
  || { cat "$HERE/.build/framedump.build.log" >&2; exit 3; }
dump() { "$DOTNET" "$HERE/FrameDump/bin/Release/net9.0/FrameDump.dll" "$@"; }
dump --frames "$out/frames_a.jsonl" --requests "$out/v6_a.jsonl" --runs "${RUNS:-FOOL:6}" --seed DFBW2A --god --id-prefix a | grep '^\[dump\]'
dump --frames "$out/frames_p.jsonl" --requests "$out/v6_p.jsonl" --runs "${POTION_RUNS:-FOOL:3}" --seed DFBW2P --god \
  --grant-potion ENTROPIC_BREW,BLOOD_POTION,FRUIT_JUICE --id-prefix p | grep '^\[dump\]'
STS2_FORCE_CRYSTAL_SPHERE=1 dump --frames "$out/frames_r.jsonl" --requests "$out/v6_r.jsonl" --runs "${RARE_RUNS:-FOOL:3}" \
  --seed DFBW2R --god --grant SCROLL_BOXES --id-prefix r | grep '^\[dump\]'
cat "$out/v6_a.jsonl" "$out/v6_p.jsonl" "$out/v6_r.jsonl" >"$out/v6_screens.jsonl"
# The annotation lane (display only) re-reads the old path on a rebuild of the
# board, which these dumped requests do not carry: off, so it neither slows
# the replay nor fills its log with rebuild failures.
STS2_LIVE_ANNOTATE=off "$advisor" --replay "$out/v6_screens.jsonl" --brain recorded --no-coach --alphadefect-model "$model" \
  --data-root "$data_root" --out "$out/replies_screens.jsonl" >"$out/replay_screens.log" 2>&1
tail -1 "$out/replay_screens.log"
"$DOTNET" "$HERE/.build/bin/V6RoundTrip.dll" check "$out/v6_screens.jsonl" "$out/replies_screens.jsonl" \
  --require-kinds "${REQUIRE_KINDS:-CardSelect,CardReward,Bundle,Rewards,Event,RestSite,Shop,Minigame,Map}" --require-map-potion
