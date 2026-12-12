// Replay tapes with the built wasm package under Node and compare each
// document, byte for byte, with the native one `verify_tapes --out` kept.
//
//   node scripts/replay_node.mjs DIR
//
// DIR holds SEED[.dread].json (native) and SEED[.dread].tape.json.
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { initSync, replay_run_json } from "../pkg/sts2_wasm.js";

const dir = process.argv[2];
initSync({ module: readFileSync(new URL("../pkg/sts2_wasm_bg.wasm", import.meta.url)) });

let runs = 0;
let differ = 0;
const times = [];
for (const file of readdirSync(dir).filter((f) => f.endsWith(".tape.json")).sort()) {
  const name = file.slice(0, -".tape.json".length);
  const tape = readFileSync(join(dir, file), "utf8");
  const native = readFileSync(join(dir, `${name}.json`), "utf8");
  const { seed, character, dread, game_version } = JSON.parse(native);
  const start = performance.now();
  const got = replay_run_json(seed, character, dread, tape, game_version);
  times.push(performance.now() - start);
  runs += 1;
  if (got !== native) {
    differ += 1;
    let i = 0;
    while (got[i] === native[i]) i += 1;
    console.log(`${name}: differs at byte ${i}`);
    console.log(`  native ...${native.slice(i - 80, i + 80)}`);
    console.log(`  wasm   ...${got.slice(i - 80, i + 80)}`);
  }
}
times.sort((a, b) => a - b);
console.log(
  `${runs} runs, ${differ} differ from native; wasm ms median ${times[runs >> 1]?.toFixed(0)}, max ${times.at(-1)?.toFixed(0)}`,
);
process.exit(differ > 0 || runs === 0 ? 1 : 0);
