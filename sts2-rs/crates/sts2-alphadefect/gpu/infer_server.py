"""Batched GPU inference for `run_eval --infer remote:SOCKET`: the v32260 PolicyValueNet on one GPU behind a Unix socket.

Many run_eval processes (each one run at a time, one synchronous model call at a time) connect to one server. The server
collects their frames and runs them as one ragged batch through `PolicyValueNet.forward_all` (the training stack's own
`features.Ragged` / `collate_ragged`, run mode), then answers each client. A batch is flushed when every connected client
is waiting, when it reaches --max-batch frames, or when its oldest frame has waited --deadline-ms.

usage: python infer_server.py --ckpt v32260_ema.pt --socket /tmp/ad0.sock [--device cuda:0] [--max-batch 512]
                              [--deadline-ms 2] [--dtype fp32|bf16] [--alphadefect PATH/AlphaDefect-Public/python]
       python infer_server.py --ckpt v32260_ema.pt --selftest frames.npy [--device cuda:0]

Wire format (little-endian; `src/remote.rs` is the other end):
  hello (server -> client, on connect): b"ADINFER1", u32 HEADER_INTS=34, u32 TOK_FEATS=22, u32 CAND_FEATS=14
  request:  u32 S, u32 C, i32[34] header, i32[S*5] tok_ints, f32[S*22] tok_feats, i32[C*5] cand_ints, f32[C*14] cand_feats
            (tok_priv is not sent: it is zero, as in the tract model)
  response: u32 C (0xFFFFFFFF = error, then u32 len + utf-8 message), f32 value, f32 aux[2], f32 logits[C], f32 fh[C*5]
"""
from __future__ import annotations

import argparse
import os
import selectors
import signal
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

HEADER_INTS, TOK_INTS, TOK_FEATS, CAND_INTS, CAND_FEATS = 34, 5, 22, 5, 14
HELLO = b"ADINFER1" + struct.pack("<III", HEADER_INTS, TOK_FEATS, CAND_FEATS)
ERR = 0xFFFFFFFF
# CUDA-graph buckets: a batch is padded up to the next (frames, tokens, candidates) size; larger shapes run eagerly.
B_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
S_BUCKETS = (32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384)
C_BUCKETS = (8, 16, 24, 32, 48, 64, 96, 128)


def default_alphadefect() -> Path:
    # gpu/ -> sts2-alphadefect -> crates -> sts2-rs -> <checkout> -> <parent>: the layout the crate's path deps assume.
    return Path(__file__).resolve().parents[5] / "AlphaDefect-Public" / "python"


class Net:
    """The checkpoint's PolicyValueNet on one device, answering lists of raw frames.

    impl "batch" (default): batchnet.BatchFrameNet over the frames padded to a common size (FrameNet's graph, as the ONNX/tract
    model, with no host syncs). impl "ref": the training stack's PolicyValueNet.forward_all over features.Ragged /
    collate_ragged (the reference; slower, it syncs on data-dependent shapes)."""

    def __init__(self, ckpt: str, device: str, dtype: str, alphadefect: Path, impl: str = "batch", graphs: bool = True):
        sys.path.insert(0, str(alphadefect))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import torch
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        from sts2rl.features import Ragged, collate_ragged
        from sts2env import protocol as P

        self.torch, self.Ragged, self.collate = torch, Ragged, collate_ragged
        self.tf_cols, self.cf_cols = P.TOK_FEATS, P.CAND_FEATS        # the parser pads frames to these widths
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
        load_state(net, blob["state"], blob.get("content_names"))
        self.net = net.to(device)
        self.impl = impl
        if impl == "batch":
            from batchnet import BatchFrameNet
            self.bnet = BatchFrameNet(self.net).to(device).eval()
        self.graphs = {} if (impl == "batch" and graphs and device.startswith("cuda")) else None
        self.pool = torch.cuda.graph_pool_handle() if self.graphs is not None else None
        self.device = device
        self.autocast = dtype == "bf16"
        torch.backends.cuda.matmul.allow_tf32 = dtype == "tf32"
        torch.backends.cudnn.allow_tf32 = dtype == "tf32"

    def run(self, frames: list[tuple]) -> list[tuple]:
        """frames: (header [34] i32, tok_ints [S,5] i32, tok_feats [S,22] f32, tok_priv [S,2] f32 | None, cand_ints [C,5] i32,
        cand_feats [C,14] f32). Returns per frame (logits [C], value, aux [2], fh [C,5]) as float32 numpy."""
        return self._run_batch(frames) if self.impl == "batch" else self._run_ref(frames)

    def _packed(self, *args):
        """BatchFrameNet's outputs as one flat float32 tensor (one copy back to the host)."""
        torch = self.torch
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
            lg, v, aux, fh = self.bnet(*args)
        return torch.cat([lg.float().reshape(-1), v.float().reshape(-1), aux.float().reshape(-1), fh.float().reshape(-1)])

    def _graph(self, B: int, S: int, C: int):
        """The CUDA graph for one padded shape, captured on first use. The graphs share one memory pool: they run one at a
        time and their outputs are copied out right after each replay."""
        key = (B, S, C)
        g = self.graphs.get(key)
        if g is not None:
            return g
        torch = self.torch
        dv = self.device
        static = [torch.zeros((B, HEADER_INTS), dtype=torch.long, device=dv),
                  torch.zeros((B, S, TOK_INTS), dtype=torch.long, device=dv),
                  torch.zeros((B, S, TOK_FEATS), device=dv), torch.zeros((B, S, 2), device=dv),
                  torch.zeros((B,), dtype=torch.long, device=dv),
                  torch.zeros((B, C, CAND_INTS), dtype=torch.long, device=dv), torch.zeros((B, C, CAND_FEATS), device=dv)]
        st = torch.cuda.Stream(device=dv)
        st.wait_stream(torch.cuda.current_stream(dv))
        with torch.inference_mode(), torch.cuda.stream(st):
            for _ in range(2):
                self._packed(*static)
        torch.cuda.current_stream(dv).wait_stream(st)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self.pool):
            out = self._packed(*static)
        g = self.graphs[key] = (graph, static, out)
        return g

    def _run_batch(self, frames: list[tuple]) -> list[tuple]:
        torch = self.torch
        if len(frames) > B_BUCKETS[-1]:
            out = []
            for i in range(0, len(frames), B_BUCKETS[-1]):
                out += self._run_batch(frames[i:i + B_BUCKETS[-1]])
            return out
        n = len(frames)
        ns = np.array([f[1].shape[0] for f in frames], np.int64)
        nc = np.array([f[4].shape[0] for f in frames], np.int64)
        S, C = int(ns.max()), int(nc.max())
        use_graph = self.graphs is not None and S <= S_BUCKETS[-1] and C <= C_BUCKETS[-1]
        if use_graph:       # padded to a bucket: a captured graph per (B, S, C) bucket
            B = next(x for x in B_BUCKETS if x >= n)
            S = next(x for x in S_BUCKETS if x >= S)
            C = next(x for x in C_BUCKETS if x >= C)
        else:
            B, S, C = n, max(16, -(-S // 16) * 16), max(8, -(-C // 8) * 8)
        hd = np.zeros((B, HEADER_INTS), np.int64)
        hd[:n] = np.stack([f[0] for f in frames])
        nt = np.zeros(B, np.int64)
        nt[:n] = ns
        ti = np.zeros((B, S, TOK_INTS), np.int64)
        tf = np.zeros((B, S, TOK_FEATS), np.float32)
        tp = np.zeros((B, S, 2), np.float32)
        ci = np.zeros((B, C, CAND_INTS), np.int64)
        cf = np.zeros((B, C, CAND_FEATS), np.float32)
        for i, f in enumerate(frames):
            s, c = ns[i], nc[i]
            ti[i, :s] = f[1]
            tf[i, :s] = f[2]
            if f[3] is not None:
                tp[i, :s] = f[3]
            ci[i, :c] = f[4]
            cf[i, :c] = f[5]
        host = [torch.from_numpy(x) for x in (hd, ti, tf, tp, nt, ci, cf)]
        with torch.inference_mode():
            if use_graph:
                graph, static, res = self._graph(B, S, C)
                for d_, h_ in zip(static, host):
                    d_.copy_(h_, non_blocking=True)
                graph.replay()
                out = res.cpu().numpy()
            else:
                out = self._packed(*[h.to(self.device, non_blocking=True) for h in host]).cpu().numpy()
        lg = out[:B * C].reshape(B, C)
        o = B * C
        val = out[o:o + B]
        o += B
        ax = out[o:o + 2 * B].reshape(B, 2)
        o += 2 * B
        fh = out[o:].reshape(B, C, 5)
        return [(lg[i, :nc[i]], float(val[i]), ax[i], fh[i, :nc[i]]) for i in range(n)]

    def _run_ref(self, frames: list[tuple]) -> list[tuple]:
        torch = self.torch
        n = len(frames)
        tl = np.zeros(n + 1, np.int64)
        cl = np.zeros(n + 1, np.int64)
        tl[1:] = np.cumsum([f[1].shape[0] for f in frames])
        cl[1:] = np.cumsum([f[4].shape[0] for f in frames])
        S, C = int(tl[-1]), int(cl[-1])
        tf = np.zeros((S, self.tf_cols), np.float32)
        tf[:, :TOK_FEATS] = np.concatenate([f[2] for f in frames])
        cf = np.zeros((C, self.cf_cols), np.float32)
        cf[:, :CAND_FEATS] = np.concatenate([f[5] for f in frames])
        tp = np.concatenate([f[3] if f[3] is not None else np.zeros((f[1].shape[0], 2), np.float32) for f in frames])
        r = self.Ragged(np.stack([f[0] for f in frames]).astype(np.int32), np.concatenate([f[1] for f in frames]), tf, tp, tl,
                        np.concatenate([f[4] for f in frames]), cf, cl)
        r.mode = np.ones(n, np.int64)      # run mode, as the reference check (`check_framenet.reference`)
        b = self.collate(r).to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
            lg, v, _, extra = self.net.forward_all(b)
            out = torch.cat([lg.float().reshape(-1), v.float().reshape(-1), extra["aux"].float().reshape(-1),
                             extra["fh"].float().reshape(-1)]).cpu().numpy()
        W = lg.shape[1]
        lg = out[:n * W].reshape(n, W)
        o = n * W
        val = out[o:o + n]
        o += n
        aux = out[o:o + 2 * n].reshape(n, 2)
        o += 2 * n
        fh = out[o:].reshape(C, -1)
        return [(lg[i, :cl[i + 1] - cl[i]], float(val[i]), aux[i], fh[cl[i]:cl[i + 1]]) for i in range(n)]


def parse_request(buf: bytes | memoryview, S: int, C: int) -> tuple:
    o = 0

    def take(dt, count, shape):
        nonlocal o
        a = np.frombuffer(buf, dt, count, o).reshape(shape)
        o += 4 * count
        return a
    h = take("<i4", HEADER_INTS, (HEADER_INTS,))
    ti = take("<i4", S * TOK_INTS, (S, TOK_INTS))
    tf = take("<f4", S * TOK_FEATS, (S, TOK_FEATS))
    ci = take("<i4", C * CAND_INTS, (C, CAND_INTS))
    cf = take("<f4", C * CAND_FEATS, (C, CAND_FEATS))
    return h, ti, tf, None, ci, cf


def encode_response(lg, v, aux, fh) -> bytes:
    C = lg.shape[0]
    return struct.pack("<Ifff", C, v, float(aux[0]), float(aux[1])) + lg.astype("<f4").tobytes() + fh.astype("<f4").tobytes()


def encode_error(msg: str) -> bytes:
    m = msg.encode()[:4000]
    return struct.pack("<II", ERR, len(m)) + m


class Conn:
    __slots__ = ("sock", "buf", "need", "hdr", "waiting", "out")

    def __init__(self, sock):
        self.sock, self.buf, self.need, self.hdr, self.waiting, self.out = sock, bytearray(), 8, None, False, b""


def serve(a, net: Net) -> None:
    path = a.socket
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ls.bind(path)
    ls.listen(1024)
    ls.setblocking(False)
    sel = selectors.DefaultSelector()
    sel.register(ls, selectors.EVENT_READ, None)
    conns: dict[int, Conn] = {}
    pending: list[tuple[Conn, tuple]] = []
    oldest = 0.0
    deadline = a.deadline_ms / 1000.0
    stats = {"batches": 0, "frames": 0, "gpu_s": 0.0, "t0": time.time(), "hist": np.zeros(12, np.int64), "max": 0}
    last_log = time.time()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f"infer_server: listening on {path} ({a.device}, {a.dtype}, max batch {a.max_batch}, deadline {a.deadline_ms} ms)",
          flush=True)

    def drop(c: Conn):
        try:
            sel.unregister(c.sock)
        except (KeyError, ValueError):
            pass
        c.sock.close()
        conns.pop(id(c), None)

    def read(c: Conn):
        nonlocal oldest
        try:
            d = c.sock.recv(1 << 20)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            drop(c)
            return
        if not d:
            drop(c)
            return
        c.buf += d
        while len(c.buf) >= c.need:
            if c.hdr is None:
                S, C = struct.unpack_from("<II", c.buf)
                c.hdr = (S, C)
                del c.buf[:8]
                c.need = 4 * (HEADER_INTS + S * (TOK_INTS + TOK_FEATS) + C * (CAND_INTS + CAND_FEATS))
            else:
                S, C = c.hdr
                body = bytes(c.buf[:c.need])
                del c.buf[:c.need]
                c.hdr, c.need = None, 8
                if not pending:
                    oldest = time.perf_counter()
                c.waiting = True
                pending.append((c, parse_request(body, S, C)))

    def send(c: Conn, data: bytes):
        try:
            c.sock.setblocking(True)
            c.sock.sendall(data)
            c.sock.setblocking(False)
        except OSError:
            drop(c)

    def flush():
        nonlocal pending
        batch, pending = pending[:a.max_batch], pending[a.max_batch:]
        t = time.perf_counter()
        frames = [f for _, f in batch]
        try:
            outs = net.run(frames)
            msgs = [encode_response(*o) for o in outs]
        except Exception as e:  # a bad frame fails its batch, loudly; the clients exit with the message
            print(f"infer_server: batch of {len(batch)} failed: {e!r}", flush=True)
            msgs = [encode_error(f"inference failed: {e!r}")] * len(batch)
        stats["gpu_s"] += time.perf_counter() - t
        stats["batches"] += 1
        stats["frames"] += len(batch)
        stats["hist"][min(11, len(batch).bit_length())] += 1
        stats["max"] = max(stats["max"], len(batch))
        for (c, _), m in zip(batch, msgs):
            c.waiting = False
            if id(c) in conns:
                send(c, m)

    while not stop:
        now = time.perf_counter()
        timeout = None
        if pending:
            timeout = max(0.0, deadline - (now - oldest))
        elif a.log_every:
            timeout = a.log_every
        for key, _ in sel.select(timeout):
            if key.data is None:
                try:
                    s, _ = ls.accept()
                except BlockingIOError:
                    continue
                s.setblocking(True)
                s.sendall(HELLO)
                s.setblocking(False)
                c = Conn(s)
                conns[id(c)] = c
                sel.register(s, selectors.EVENT_READ, c)
            else:
                read(key.data)
        if pending:
            waiting = sum(1 for c in conns.values() if c.waiting)
            if (len(pending) >= a.max_batch or waiting >= len(conns)
                    or time.perf_counter() - oldest >= deadline):
                flush()
                if pending:
                    oldest = time.perf_counter()
        if a.log_every and time.time() - last_log >= a.log_every:
            last_log = time.time()
            el = last_log - stats["t0"]
            nb = max(1, stats["batches"])
            print(f"infer_server: {len(conns)} clients, {stats['frames']} frames in {stats['batches']} batches "
                  f"(mean {stats['frames'] / nb:.1f}, max {stats['max']}), {stats['frames'] / el:.0f} frames/s, "
                  f"busy {100 * stats['gpu_s'] / el:.0f}%, batch-size log2 hist {stats['hist'].tolist()}", flush=True)
            stats.update(batches=0, frames=0, gpu_s=0.0, t0=last_log, max=0)
            stats["hist"][:] = 0
    print("infer_server: stopping", flush=True)
    os.unlink(path)


def selftest(a, net: Net) -> None:
    """Against the frames `check_framenet.py` saved (FrameNet's outputs, with the frames' own privileged features)."""
    fr = list(np.load(a.selftest, allow_pickle=True))
    frames = [(f["header"].astype(np.int32), f["tok_ints"].astype(np.int32), f["tok_feats"].astype(np.float32),
               f["tok_priv"].astype(np.float32), f["cand_ints"].astype(np.int32), f["cand_feats"].astype(np.float32)) for f in fr]
    worst = {"logits": 0.0, "value": 0.0, "aux": 0.0, "fh": 0.0}
    agree = 0
    for i in range(0, len(frames), 64):
        for f, (lg, v, ax, fh) in zip(fr[i:i + 64], net.run(frames[i:i + 64])):
            worst["logits"] = max(worst["logits"], float(np.abs(lg - f["logits"]).max()))
            worst["value"] = max(worst["value"], abs(v - float(f["value"])))
            worst["aux"] = max(worst["aux"], float(np.abs(ax - f["aux"]).max()))
            worst["fh"] = max(worst["fh"], float(np.abs(fh - f["fh"]).max()))
            agree += int(np.argmax(lg) == np.argmax(f["logits"]))
    print(f"selftest: {len(frames)} frames, argmax agree {agree}/{len(frames)}, max abs diff {worst}")
    for bs in (1, 16, 64, 128, 256, 512):
        reps = [frames[j % len(frames)] for j in range(bs)]
        net.run(reps)
        t = time.perf_counter()
        k = max(3, 200 // bs)
        for _ in range(k):
            net.run(reps)
        dt = (time.perf_counter() - t) / k
        print(f"batch {bs:4d}: {dt * 1000:7.2f} ms/batch, {bs / dt:8.0f} frames/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--socket")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--impl", choices=("batch", "ref"), default="batch")
    ap.add_argument("--no-graphs", action="store_true", help="run every batch eagerly (no CUDA graphs)")
    ap.add_argument("--dtype", choices=("fp32", "tf32", "bf16"), default="fp32")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--deadline-ms", type=float, default=2.0)
    ap.add_argument("--log-every", type=float, default=30.0, help="seconds between stats lines (0: none)")
    ap.add_argument("--alphadefect", type=Path, default=Path(os.environ.get("ALPHADEFECT_PY", default_alphadefect())))
    ap.add_argument("--selftest", help="frames.npy from check_framenet.py: check and time, then exit")
    a = ap.parse_args()
    net = Net(a.ckpt, a.device, a.dtype, a.alphadefect, a.impl, not a.no_graphs)
    if a.selftest:
        selftest(a, net)
    elif a.socket:
        serve(a, net)
    else:
        ap.error("--socket or --selftest")


if __name__ == "__main__":
    main()
