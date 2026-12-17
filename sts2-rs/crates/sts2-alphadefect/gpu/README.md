# Batched GPU inference for `run_eval`

`run_eval` plays whole Fool A10 (v0.114.0) runs on the Rust engine. By default, every decision runs v32260 through tract on the process's own core. Plan rollouts (`--draw-first`, the dominance lines) run it many more times. With `--infer remote:SOCKET`, every one of those model calls goes to an inference server instead. The server batches the frames of many `run_eval` processes onto one GPU.

| File | What |
|---|---|
| `infer_server.py` | The server. It listens on a Unix socket, gathers frames from all its clients and runs them as one batch on one GPU. |
| `batchnet.py` | `BatchFrameNet`: the FrameNet graph (`experiments/advisor/framenet.py`, the graph the ONNX export and tract run) over a padded batch. It has no host syncs, so each padded shape is one CUDA graph. |
| `run_ab.sh` | The launcher. It starts the servers, runs K shards per variant against them, waits, and stops the servers. |
| `../src/remote.rs` | The client. `Model::open("remote:SOCKET")` gives the same `Model` / `Output` as tract. |
| `../examples/infer_check.rs` | Compares a server with tract on saved frames and on live runs. |

## How it works

- **One server per GPU, or two.** It is written in Python and PyTorch, and loads `v32260_ema.pt` into the training stack's `PolicyValueNet`.
- **When a batch is sent.** The server sends a batch when one of these holds:
  - every connected client is waiting (pending or in flight);
  - the batch reaches `--max-batch` (256);
  - its oldest frame has waited `--deadline-ms` (2).
- **Pipelining.** Up to `--inflight` (2) batches are queued on the GPU at once. The next batch is gathered while one runs.
- **Padding and graphs.**
  - A batch is sorted by token count. It is split where padding it all to the longest frame would cost more than one more graph replay.
  - Each group is padded to a `(frames, tokens, candidates)` bucket and runs as that bucket's CUDA graph. Graphs are captured on first use, and all of them share one memory pool.
  - A shape larger than every bucket runs eagerly.
- **The `--impl ref` path.** It runs `PolicyValueNet.forward_all` over `features.Ragged` / `collate_ragged`. This is the reference: it is slower, because it syncs on data-dependent shapes.
- **Precision.** fp32 by default, with TF32 off.
  - `--dtype tf32` and `--dtype bf16` exist but are not exact.
  - On the 377 saved frames, the worst logit difference is 0.13 with tf32 and 0.91 with bf16, against 1e-4 in fp32.
- **Wire format.** Both ends document it (the server's docstring and `src/remote.rs`).
  - A request is the frame's header, tokens and candidates as little-endian `i32` / `f32`. The privileged features are not sent: they are zero, as they are for tract.
  - A reply is logits, value, aux and fh.
- **No fallback.** If the server is gone, a read is short or a batch fails, the client prints the reason and the process exits with code 75.
  - Records already written stay. Re-running the same command resumes past them.
  - If no server answers at start, `run_eval` exits with code 2.

## Launch

On the Vast host, the tree is laid out as the crate's path dependencies expect. The adapter and `AlphaDefect-Public` (`python/`, `engine/catalog` and `engine/game_version.txt`) sit beside `spire-mentor`.

**`engine/game_version.txt` (`v0.114.0`) must be there.** Without it the server's Python stack picks another content catalog and remaps the checkpoint's content prior (its log prints `内容先验按特征名对齐：1196 列 → 1072 列…`). The server still answers, but its policy is wrong: greedy won 0 of RV1 0–47 that way, against 18 on tract. If the server's log shows that line, stop the run.

The layout:

```text
/root/sts2/sm-gpu/{spire-mentor, fool-cloud/alphadefect-rv1/rust-adapter, AlphaDefect-Public, target}
cd /root/sts2/sm-gpu/spire-mentor/sts2-rs/crates/sts2-alphadefect
CARGO_TARGET_DIR=/root/sts2/sm-gpu/target cargo build --release -j 64 --example run_eval --example infer_check

cd /root/sts2/gpu
PY=/usr/local/bin/python CKPT=/root/sts2/gpu/model/v32260_ema.pt \
  /root/sts2/sm-gpu/spire-mentor/sts2-rs/crates/sts2-alphadefect/gpu/run_ab.sh \
  -o ab_out -s 0 -n 2000 -k 300 -m 2 greedy df
```

- `-k` is the number of shards per variant. `-m` is the number of servers per GPU. `-g 0,1` restricts the run to some GPUs.
- The variants are `greedy`, `df` (`--draw-first`), `lethal` (`--lethal`), `reorder` (`--reorder`), `vo` (`--veto --overblock`), `rules` (`--rules all`: every rule, as the live advisor runs them), `mcts-be` and `mcts-all`.
- `INFER=tract` plays the same shards on tract, with no servers. This is the baseline.
- `SERVER_ARGS="--deadline-ms 3"` passes extra flags to every server, and `RUN_ARGS="--dread --telemetry"` to every `run_eval`.
- `RUN_ARGS="--concurrent 8"` plays 8 runs at a time in every `run_eval`, over one connection that sends their frames together. Use fewer shards (`-k`) with it: each run still needs its own core while it is not waiting for the server.
- If the tree is laid out differently, set these:
  - `BIN`: the `run_eval` binary;
  - `ALPHADEFECT_PY`: the `AlphaDefect-Public/python` directory;
  - `MODEL`, `SEEDS`.
- Outputs:
  - `ab_out/<variant>/s<k>.jsonl`: one record per run. It includes `infer` and `model_calls`.
  - `ab_out/server_<gpu>_<m>.log`: every 30 s, the frames/s, the batch-size histogram, how busy the device queue was, the graph count and the loop's time split.
  - `ab_out/gpu.log`: nvidia-smi samples.
- A single server, by hand:
  - `python infer_server.py --ckpt v32260_ema.pt --device cuda:0 --socket /tmp/ad0.sock`
  - then `run_eval ... --infer remote:/tmp/ad0.sock`.
- A self-check and timing against `check_framenet.py`'s frames: `python infer_server.py --ckpt v32260_ema.pt --selftest frames.npy`.

## Checkpoints with `tactical_calc` (`ADINFER2`)

A checkpoint whose `config.model.tactical_calc` is 1, 2 or 3 reads the tactical extension block (`glob_tc` 24 per frame, `cand_tc` 16 per candidate). The number is the block's schema version. Version 2 differs in one column: `glob_tc[23]` is 13, not 0, in a Dread frame without a dominion (the boss fights), so that the model can tell it from a Standard one. Version 3 is version 2 with `cand_tc` 19 wide: the turn search's damage regret, missed win and wasted block (`fool_alphadefect_adapter::obs::tac`).

- **Hello.** The server sends `b"ADINFER2" + (34, 22, 14, 24, 16)`. Each request is the `ADINFER1` request followed by `f32[24]` and `f32[C × 16]`. Replies are unchanged. Other checkpoints speak `ADINFER1`, byte for byte as before.
- **Version.** A version 2 server sends `b"TACV" + u32 2` after its hello, in the same send. A version 1 server's hello is unchanged, so old clients still work with it; an old client against a version 2 server stops at its first reply (exit code 75). A version 3 server's hello says 19, not 16, and sends `b"TACV" + u32 3 + u32 cap` after it: `cap` is the node cap of the search the checkpoint was trained with (`config.tactical_calc_cap`, 1024 by default), and `run_eval` encodes with it unless `--tactical-calc-cap N` says otherwise. A server started from an `infer_server.py` older than this does not say its version: give `run_eval` `--tactical-calc 2` there. `run_eval` prints the version it plays with, and whether the model said so.
- **Client.** `run_eval` reads the hello and turns the switch on for its run's host (`ObsState::set_tactical`), so every observed frame carries the block, the search worlds' too. Their records carry the version, `"tactical_calc": 1`, `2` or `3` (and `"tactical_calc_cap"` with 3). Other examples do not turn it on: against such a server they exit with code 75 at the first call.
- **Server.** `--impl auto` (the default) sends a checkpoint with layers `BatchFrameNet` does not have (`POLICY_ONLY` in `infer_server.py`: `tactical_calc`, `domain_calc`, `xmem_attn`, `typed_stem`, …) through `--impl policy`: `sts2eval.policy_batch.BatchPolicy` from `AlphaDefect-Public` (`game-v0.114.0`, `b74e355` or later) behind this file's socket loop. Precision is `fp32_strict` (`--bf16` or `--dtype bf16`: `bf16_trunk`). `--stage-b`, `--selftest`, `--no-graphs`, `--length-batching` and `tf32` are batch-path flags.
- **Adapter.** Build against an adapter whose `Host::observe` fills the block (`rust-adapter` `feat/adinfer2`).

## Checkpoints of observation format 28

The hello names the frame widths, not the observation format, and formats 27 and 28 have the same widths. Give `run_eval` `--obs-format 28` for a server whose checkpoint was trained on format 28: the frames' header 0 then says so. The `--impl policy` server refuses a frame of another format than its checkpoint's; do not rely on the batch path to notice. A compiled checkpoint (`--infer aoti:`) whose `manifest.json` has `obs_format` needs no flag.

## Measured (2026-11-29, Vast 4×RTX 4090, EPYC 7663 224 vCPU)

**Agreement with tract.**

| Check | Result |
|---|---|
| `infer_check`, 377 saved frames | 100 % argmax agreement. Max abs diff: logits 1.2e-4, value 1.0e-5, aux 1.5e-5, fh 4e-6. |
| `infer_check`, about 2,800 live frames per host | 100 % argmax agreement. Max abs diff: logits 1.4e-4, value 2.2e-5, aux 2.8e-5, fh 5e-6. |
| Whole runs, RV1 0–1999, greedy | Win and floor equal on every seed (794 wins each). Seed 808 differs by one step: at step 85, tract's top-two gap is 2.9e-6, a tie between equal candidates. |
| Whole runs, RV1 0–1999, `--draw-first` | Win and floor equal on every seed (781 wins each). Seeds 16 and 808 differ in steps. Seed 480 differs in one reorder taken. |
| Whole runs, local, RV1 0–49 greedy and 0–27 `--draw-first` | Identical. |

**Throughput (steady state).**

| Setting | Greedy | Draw-first | Mixed A/B |
|---|---|---|---|
| tract, 220 processes | about 9,300 runs/h | about 5,800 runs/h¹ | 4,000 runs in 46 min |
| remote, 2 servers/GPU, 600 workers | 40 runs/s, about 145,000 runs/h | 25 runs/s, about 90,000 runs/h | 6,000 runs in 227 s (32 runs/s) |

¹ Scaled from the mixed job.

- Each server handles about 3,800 frames/s, at a mean batch of 55–65. The GPUs show 75–80 % utilization.
- With one server per GPU, the Python loop is the limit: about 4,800 frames/s per server.
- With four servers per GPU, the GPU time-slices between processes, and the total is lower.

## Limits

- **The server's Python loop costs about 100 µs per frame** (read, pack, reply). One server tops out near 5,000 frames/s, which is why there are two per GPU. Going further would take a threaded or native I/O loop, or MPS.
- **Graph capture.** It takes 8–15 s per server in the first minute (about 150 graphs).
- **Unix only.** The remote backend is `cfg(unix)`. The in-game advisor (Windows) keeps tract, and `Model::load` is unchanged.
