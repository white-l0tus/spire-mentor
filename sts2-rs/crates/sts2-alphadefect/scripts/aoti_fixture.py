#!/usr/bin/env python3
"""The Python reference for `src/aoti`, on the frames of `aoti_check dump`.

tensors FRAMES OUT.gz   the batches `collate_ragged` + `StaticBatch` make of them: the fixture of `src/aoti/tests.rs`
                        (`STS2_AOTI_FIXTURE=OUT.gz` runs the tests on another one)
outputs FRAMES CKPT OUTPUTS.jsonl   PolicyRunner's answers against `aoti_check eval`'s

Reads AlphaDefect-Public's `python/` (ALPHADEFECT_PY, else the checkout beside spire-mentor); writes nothing there.
"""
import argparse
import gzip
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get("ALPHADEFECT_PY") or str(Path(__file__).resolve().parents[5] / "AlphaDefect-Public/python"))

import torch  # noqa: E402
from sts2env import protocol as p  # noqa: E402
from sts2rl import domain_calc  # noqa: E402
from sts2rl.actor_cg import StaticBatch  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402

CONTRACT = dict(attend=False, dedup="all", xmem=True, domain_calc=True, tactical_calc=True)
PRIVATE = ("draw_", "priv_", "roll_", "fut_", "orc_")       # export_onnx.PublicExport leaves these out
DTYPES = {torch.float32: "f32", torch.int64: "i64", torch.int32: "i32", torch.bool: "bool", torch.bfloat16: "bf16"}
SIZES = (1, 7, 1, 32, 2, 16, 1, 3, 64, 5, 8, 1)             # frames per batch, in turn: padding over what a larger batch left


def frames(path):
    buf, at, out = Path(path).read_bytes(), 0, []

    def take(dtype, *shape):
        nonlocal at
        n = int(np.prod(shape))
        a = np.frombuffer(buf, dtype, n, at).reshape(shape).copy()
        at += 4 * n
        return a
    pad = lambda a, w: np.pad(a, ((0, 0), (0, w - a.shape[1])))      # noqa: E731
    while at < len(buf):
        s, c = take("<i4", 2)
        h, ti = take("<i4", p.HEADER_INTS), take("<i4", s, p.TOK_INTS)
        tf = pad(take("<f4", s, p.TOK_FEATS_V28), p.TOK_FEATS)
        ci, cf = take("<i4", c, p.CAND_INTS), pad(take("<f4", c, p.CAND_FEATS_V28), p.CAND_FEATS)
        out.append(p.Obs(h, ti, tf, np.zeros((s, p.TOK_PRIV), np.float32), ci, cf,
                         tac_glob=take("<f4", p.TAC_GLOB), tac_cand=take("<f4", c, p.TAC_CAND)))
    return out


def tensors(a):
    obs = frames(a.frames)
    blob, arrays, batches = bytearray(), {}, []

    def add(name, x):
        x = np.ascontiguousarray(x)
        arrays[name] = [len(blob), x.size]
        blob.extend(x.tobytes())
    # The domain calculator on its own, frame by frame (every candidate, duplicates too).
    dc = []
    for o in obs:
        r = Ragged.from_obs([o], np.ones(1, np.int64))
        glob = np.flatnonzero(o.tok_ints[:, 0] == p.TokenKind.GLOBAL)
        assert len(glob) == 1
        dc.append(domain_calc.compute(r, np.zeros(len(o.tok_ints), np.int64), glob))
    add("glob_dc", np.concatenate([g for g, _ in dc]))
    add("cand_dc", np.concatenate([c for _, c in dc]))
    at = k = 0
    specs = None
    while at < len(obs):
        n = min(SIZES[k % len(SIZES)], len(obs) - at)
        b = collate_ragged(Ragged.from_obs(obs[at:at + n], np.ones(n, np.int64)), **CONTRACT)
        need = [n, b.core_idx.shape[1], b.mem_W, len(b.tok_ints), b.width]
        # The smallest bucket it fits; batches of a size share theirs, so that a fixture's packer is reused.
        dims = next(d for d in a.buckets if all(x <= y for x, y in zip(need, d)))
        b = b.to("cpu")
        st = StaticBatch(b, tuple(dims), torch.device("cpu"))
        st.copy(b)
        x = {key: v for key, v in st.inputs.items() if torch.is_tensor(v) and not key.startswith(PRIVATE)}
        specs = specs or [dict(name=key, dtype=DTYPES[v.dtype], rank=v.ndim) for key, v in x.items()]
        for key, v in x.items():
            add(f"{k}.{key}", v.numpy())
        batches.append(dict(start=at, count=n, need=need, bucket=a.buckets.index(dims), shapes={key: list(v.shape) for key, v in x.items()}))
        at, k = at + n, k + 1
    used = sorted({b["bucket"] for b in batches})
    manifest = dict(schema_version=1, device="cpu", precision="fp32_strict", contract=CONTRACT, input_specs=specs,
                    output_specs=[dict(name="logits", dtype="f32", rank=2), dict(name="v_pub", dtype="f32", rank=1)],
                    buckets=[dict(id=f"b{i}", file=f"bucket_b{i}.pt2", dims=a.buckets[i],
                                  input_shapes=next(b["shapes"] for b in batches if b["bucket"] == i),
                                  output_shapes=dict(logits=[a.buckets[i][0] + 1, a.buckets[i][4]], v_pub=[a.buckets[i][0] + 1])) for i in used])
    head = json.dumps(dict(manifest=manifest, arrays=arrays, frames=Path(a.frames).stat().st_size,
                           batches=[dict(b, bucket=f"b{b['bucket']}", shapes=None) for b in batches])).encode()
    data = struct.pack("<I", len(head)) + head + Path(a.frames).read_bytes() + blob
    Path(a.out).write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"{len(obs)} frames, {len(batches)} batches, {len(specs)} tensors: {Path(a.out).stat().st_size >> 10} KB")


def outputs(a):
    from sts2eval.contract import EpisodeKind
    from sts2eval.policy import PolicyRunner
    run = PolicyRunner.from_checkpoint(a.ckpt, weights=a.weights)
    got = [json.loads(line) for line in Path(a.outputs).read_text().splitlines()]
    obs = frames(a.frames)
    assert len(got) == len(obs)
    dl = dv = flips = masks = 0
    for o, g in zip(obs, got):
        w = run.forward([o], [EpisodeKind.RUN])
        lg = np.array([-np.inf if x is None else x for x in g["logits"]])
        ref = w.logits[0, :o.num_actions].astype(np.float64)
        ok = np.isfinite(ref)
        masks += not np.array_equal(ok, np.isfinite(lg))
        dl = max(dl, np.abs(ref[ok] - lg[ok]).max())
        dv = max(dv, abs(float(w.value[0]) - g["value"]))
        flips += int(ref.argmax()) != int(lg.argmax())
    print(f"{len(obs)} frames: max abs diff logits {dl:.3g}, value {dv:.3g}; {flips} argmax flips, {masks} other -inf masks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("tensors")
    t.add_argument("frames"); t.add_argument("out")
    t.add_argument("--buckets", type=lambda s: [list(map(int, b.split(":"))) for b in s.split(",")],
                   default="1:128:192:320:256,8:128:192:1024:256,32:128:192:4096:256,64:128:192:8192:256", help="B:K:W:S:M, smallest first")
    t.set_defaults(run=tensors)
    o = sub.add_parser("outputs")
    o.add_argument("frames"); o.add_argument("ckpt"); o.add_argument("outputs")
    o.add_argument("--weights", default="auto")
    o.set_defaults(run=outputs)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
