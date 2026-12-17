"""Batched GPU inference for `run_eval --infer remote:SOCKET`: a Fool PolicyValueNet on one GPU behind a Unix socket.

Many run_eval processes (each one run at a time, one synchronous model call at a time) connect to one server. The server
gathers their frames and runs them as one padded batch through batchnet.BatchFrameNet (FrameNet's graph, as the ONNX export
and tract run it; one CUDA graph per padded shape bucket), then answers each client. A batch is submitted when every
connected client is waiting (pending or in flight), when it reaches --max-batch frames, or when its oldest frame has waited
--deadline-ms; up to --inflight batches are queued on the GPU at once. `--impl ref` runs the training stack's
PolicyValueNet.forward_all over features.Ragged / collate_ragged instead (the reference; slower). See README.md.

Checkpoints with layers BatchFrameNet does not have (POLICY_ONLY, e.g. tactical_calc, domain_calc, xmem_attn) run through
the training stack's own server instead (`--impl policy`, which `--impl auto` picks for them): sts2eval.policy_batch's
BatchPolicy, with this file's socket loop. `python -m sts2eval serve` is the same path from the other end.

usage: python infer_server.py --ckpt v32260_ema.pt --socket /tmp/ad0.sock [--device cuda:0] [--max-batch N]
                              [--deadline-ms 2] [--inflight 2] [--dtype fp32|tf32|bf16] [--impl auto|batch|ref|policy]
                              [--no-graphs] [--alphadefect PATH/AlphaDefect-Public/python]
       python infer_server.py --ckpt v32260_ema.pt --selftest frames.npy [--device cuda:0]

Wire format (little-endian; `src/remote.rs` is the other end):
  hello (server -> client, on connect): b"ADINFER1", u32 HEADER_INTS=34, u32 TOK_FEATS=22, u32 CAND_FEATS=14
  request:  u32 S, u32 C, i32[34] header, i32[S*5] tok_ints, f32[S*22] tok_feats, i32[C*5] cand_ints, f32[C*14] cand_feats
            (tok_priv is not sent: it is zero, as in the tract model)
  A checkpoint with tactical_calc speaks ADINFER2 instead (sts2eval/adinfer.py):
  hello:    b"ADINFER2", u32 34, 22, 14, TAC_GLOB=24, TAC_CAND=16; then b"TACV", u32 ver if tactical_calc is not 1 (the
            block's schema version, in the same send: a client that finds nothing after the hello takes version 1).
            Version 3 has TAC_CAND=19 and adds u32 cap (the node cap of its turn search) after the version.
  request:  the ADINFER1 request, then f32[24] tac_glob, f32[C*TAC_CAND] tac_cand (the frame's tactical extension block)
  response: u32 C (0xFFFFFFFF = error, then u32 len + utf-8 message), f32 value, f32 aux[2], f32 logits[C], f32 fh[C*5]
"""
from __future__ import annotations

import argparse
import collections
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
TAC_GLOB, TAC_CAND = 24, 16
TAC_CAND_TURN = 19       # version 3: the turn search's three columns after version 2's
TURN_CAP = 1024          # the adapter's default node cap (obs::tac::TURN_CAP)
HELLO = b"ADINFER1" + struct.pack("<III", HEADER_INTS, TOK_FEATS, CAND_FEATS)
HELLO_TAC = b"ADINFER2" + struct.pack("<IIIII", HEADER_INTS, TOK_FEATS, CAND_FEATS, TAC_GLOB, TAC_CAND)
HELLO_VER = b"TACV"
# ModelConfig flags whose layers BatchFrameNet does not run: such a checkpoint would be served as another model.
POLICY_ONLY = ("cand_attn", "unified_cand", "xmem_attn", "typed_stem", "shared_id_emb", "domain_calc", "tactical_calc")
ERR = 0xFFFFFFFF
# CUDA-graph buckets: a batch is padded up to the next (frames, tokens, candidates) size; larger shapes run eagerly.
B_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
S_BUCKETS = (32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384)
C_BUCKETS = (16, 32, 64, 128)
GROUP_COST = 1024       # a graph replay's fixed cost, in padded tokens (batches split by token count above this)


def default_alphadefect() -> Path:
    # gpu/ -> sts2-alphadefect -> crates -> sts2-rs -> <checkout> -> <parent>: the layout the crate's path deps assume.
    # A copy of this file in a shallow directory (no such parent) still starts: pass --alphadefect or ALPHADEFECT_PY.
    up = Path(__file__).resolve().parents
    return (up[5] if len(up) > 5 else up[0]) / "AlphaDefect-Public" / "python"


class Job:
    """A submitted batch: per group, its frame indices and output buffer; the event that marks them filled."""
    __slots__ = ("parts", "event", "results", "n")

    def __init__(self, parts, event, results, n=0):
        self.parts, self.event, self.results, self.n = parts, event, results, n


class Stage:
    __slots__ = ("key", "inputs", "views", "out")

    def __init__(self, key, inputs, out):
        self.key, self.inputs, self.out = key, inputs, out
        self.views = [t.numpy() for t in inputs]


class Net:
    """The checkpoint's PolicyValueNet on one device, answering lists of raw frames.

    impl "batch" (default): batchnet.BatchFrameNet over the frames padded to a common size (FrameNet's graph, as the ONNX/tract
    model, with no host syncs). impl "ref": the training stack's PolicyValueNet.forward_all over features.Ragged /
    collate_ragged (the reference; slower, it syncs on data-dependent shapes)."""

    def __init__(self, ckpt: str, device: str, dtype: str, alphadefect: Path, impl: str = "batch", graphs: bool = True, stage_b=None, *, bf16=False, length_batching=False):
        sys.path.insert(0, str(alphadefect))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import torch
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        from sts2rl.features import Ragged, collate_ragged
        from sts2env import protocol as P

        self.torch, self.Ragged, self.collate = torch, Ragged, collate_ragged
        self.tf_cols, self.cf_cols = P.TOK_FEATS, P.CAND_FEATS        # the parser pads frames to these widths
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        tower = None
        if "layers.4.in_proj.weight" in blob:
            if stage_b is not None:
                raise ValueError("supply the Stage B tower only once")
            tower = blob
            base = Path(ckpt).with_name("v36500_ema.pt")
            if not base.is_file():
                raise ValueError("use --ckpt BASE --stage-b TOWER or place v36500_ema.pt beside the tower")
            blob = torch.load(base, map_location="cpu", weights_only=False)
        elif stage_b is not None:
            tower = torch.load(stage_b, map_location="cpu", weights_only=True)
        if tower is not None and impl != "batch":
            raise ValueError("Stage B requires --impl batch")
        net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
        unsupported = [k for k in (POLICY_ONLY if impl == "batch" else ("tactical_calc",)) if blob["config"]["model"].get(k)]
        if unsupported:
            raise ValueError(f"--impl {impl} does not run {unsupported}: use --impl policy (or auto)")
        load_state(net, blob["state"], blob.get("content_names"))
        if device.startswith("cuda"):
            torch.cuda.set_device(device)       # graph capture and its side stream run on the current device
        self.net = net.to(device)
        if bf16 and (impl != "batch" or dtype != "fp32"):
            raise ValueError("--bf16 requires --impl batch and --dtype fp32")
        self.length_batching = length_batching
        self.impl = impl
        if impl == "batch":
            from batchnet import BatchFrameNet
            self.bnet = BatchFrameNet(self.net, tower, bf16=bf16).to(device).eval()
        self.graphs = {} if (impl == "batch" and graphs and device.startswith("cuda")) else None
        self.pool = torch.cuda.graph_pool_handle() if self.graphs is not None else None
        self.stages: dict = {}
        self.capture_s = 0.0
        self.device = device
        self.autocast = dtype == "bf16"
        torch.backends.cuda.matmul.allow_tf32 = dtype == "tf32"
        torch.backends.cudnn.allow_tf32 = dtype == "tf32"

    def run(self, frames: list[tuple]) -> list[tuple]:
        """frames: (header [34] i32, tok_ints [S,5] i32, tok_feats [S,22] f32, tok_priv [S,2] f32 | None, cand_ints [C,5] i32,
        cand_feats [C,14] f32). Returns per frame (logits [C], value, aux [2], fh [C,5]) as float32 numpy."""
        return self.collect(self.submit(frames))

    def submit(self, frames: list[tuple]) -> "Job":
        """Start a batch on the device and return at once (the graph path: the inputs go up from pinned buffers, the outputs
        come back into pinned buffers, all queued on the device's stream); `collect` waits for it."""
        if self.impl != "batch":
            return Job([], None, self._run_ref(frames))
        parts = [(idx, self._launch([frames[i] for i in idx])) for idx in self._split(frames)]
        ev = None
        if self.device.startswith("cuda"):
            ev = self.torch.cuda.Event()
            ev.record()
        return Job(parts, ev, None, len(frames))

    @staticmethod
    def ready(job: "Job") -> bool:
        return job.results is not None or job.event is None or job.event.query()

    def collect(self, job: "Job") -> list[tuple]:
        if job.results is not None:
            return job.results
        if job.event is not None:
            job.event.synchronize()
        out: list = [None] * job.n
        for idx, (n, nc, B, C, stage) in job.parts:
            flat = stage.out.numpy().copy()
            self.stages[stage.key].append(stage)
            lg = flat[:B * C].reshape(B, C)
            o = B * C
            val = flat[o:o + B]
            o += B
            ax = flat[o:o + 2 * B].reshape(B, 2)
            o += 2 * B
            fh = flat[o:].reshape(B, C, 5)
            for j, i in enumerate(idx):
                out[i] = (lg[j, :nc[j]], float(val[j]), ax[j], fh[j, :nc[j]])
        job.results = out
        return out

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
        t0 = time.perf_counter()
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
        self.capture_s += time.perf_counter() - t0
        return g

    def _split(self, frames: list[tuple]) -> list[list[int]]:
        """The batch's groups: frames sorted by token count and split where padding everything to the largest would waste
        more than a replay costs (a CUDA graph's work is its padded B x S; GROUP_COST is one replay's fixed cost in padded
        tokens). Groups hold at most the largest frame bucket."""
        cap = B_BUCKETS[-1]
        if (self.graphs is None and not self.length_batching) or len(frames) < 2:
            return [list(range(i, min(i + cap, len(frames)))) for i in range(0, len(frames), cap)]
        ns = [f[1].shape[0] for f in frames]
        order = sorted(range(len(frames)), key=ns.__getitem__)
        sb = [next((x for x in S_BUCKETS if x >= ns[i]), ns[i]) for i in order]
        # Approximate quadratic attention work in units of a 64-token row.
        work = [s * s / 64 if self.length_batching else s for s in sb]
        # cuts only where the token bucket changes; best[j]: the cheapest split of order[:j]
        cuts = [0] + [j for j in range(1, len(order)) if sb[j] != sb[j - 1]] + [len(order)]
        best = {0: (0.0, [])}
        for jb in cuts[1:]:
            opts = []
            for ia in cuts:
                if ia >= jb:
                    break
                n = jb - ia
                cost = sum(GROUP_COST + next((x for x in B_BUCKETS if x >= m), m) * work[jb - 1]
                           for m in [cap] * (n // cap) + ([n % cap] if n % cap else []))
                opts.append((best[ia][0] + cost, best[ia][1] + [(ia, jb)]))
            best[jb] = min(opts, key=lambda t: t[0])
        return [order[i:min(i + cap, jb)] for ia, jb in best[len(order)][1] for i in range(ia, jb, cap)]

    def _stage(self, B: int, S: int, C: int, pinned: bool) -> "Stage":
        """A staging set for one padded shape: host input buffers and the output buffer (pinned for the graph path, so the
        copies queue without blocking). Sets are reused once their batch is collected; allocating pinned memory is slow."""
        free = self.stages.setdefault((B, S, C, pinned), [])
        if free:
            return free.pop()
        torch = self.torch
        L, F32 = torch.long, torch.float32
        shapes = (((B, HEADER_INTS), L), ((B, S, TOK_INTS), L), ((B, S, TOK_FEATS), F32), ((B, S, 2), F32),
                  ((B,), L), ((B, C, CAND_INTS), L), ((B, C, CAND_FEATS), F32))
        inputs = [torch.zeros(sh, dtype=dt, pin_memory=pinned) for sh, dt in shapes]
        out = torch.zeros(B * C * 6 + 3 * B, dtype=F32, pin_memory=pinned)
        return Stage((B, S, C, pinned), inputs, out)

    def _launch(self, frames: list[tuple]):
        """Queue one group (at most B_BUCKETS[-1] frames): padded, through its graph (or eagerly when no bucket holds it).
        Returns (n, candidate counts, B, C, the pinned host tensor its flat outputs land in)."""
        torch = self.torch
        n = len(frames)
        ns = np.array([f[1].shape[0] for f in frames], np.int64)
        nc = np.array([f[4].shape[0] for f in frames], np.int64)
        S, C = int(ns.max()), int(nc.max())
        cuda = self.device.startswith("cuda")
        use_graph = self.graphs is not None and S <= S_BUCKETS[-1] and C <= C_BUCKETS[-1]
        if use_graph:       # padded to a bucket: a captured graph per (B, S, C) bucket
            B = next(x for x in B_BUCKETS if x >= n)
            S = next(x for x in S_BUCKETS if x >= S)
            C = next(x for x in C_BUCKETS if x >= C)
        else:
            B, S, C = n, max(16, -(-S // 16) * 16), max(8, -(-C // 8) * 8)
        stage = self._stage(B, S, C, use_graph and cuda)
        hd, ti, tf, tp, nt, ci, cf = stage.views
        for a in stage.views:
            a.fill(0)
        nt[:n] = ns
        for i, f in enumerate(frames):
            s, c = ns[i], nc[i]
            hd[i] = f[0]
            ti[i, :s] = f[1]
            tf[i, :s] = f[2]
            if f[3] is not None:
                tp[i, :s] = f[3]
            ci[i, :c] = f[4]
            cf[i, :c] = f[5]
        with torch.inference_mode():
            if use_graph:
                graph, static, res = self._graph(B, S, C)
                for d_, h_ in zip(static, stage.inputs):
                    d_.copy_(h_, non_blocking=cuda)
                graph.replay()
                stage.out.copy_(res, non_blocking=cuda)
            else:
                stage.out = self._packed(*[h.to(self.device) for h in stage.inputs]).cpu()
        return n, nc, B, C, stage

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


def tac_cand(ver: int) -> int:
    """Columns of a candidate's tactical row in schema version `ver`."""
    return TAC_CAND_TURN if ver >= 3 else TAC_CAND


def parse_request(buf: bytes | memoryview, S: int, C: int, tactical_calc: int = 0) -> tuple:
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
    if not tactical_calc:
        return h, ti, tf, None, ci, cf
    tg = take("<f4", TAC_GLOB, (TAC_GLOB,))
    w = tac_cand(tactical_calc)
    tc = take("<f4", C * w, (C, w))
    return h, ti, tf, None, ci, cf, tg, tc


def request_len(S: int, C: int, tactical_calc: int = 0) -> int:
    """The bytes of a request after its (S, C) words."""
    ext = TAC_GLOB + C * tac_cand(tactical_calc) if tactical_calc else 0
    return 4 * (HEADER_INTS + S * (TOK_INTS + TOK_FEATS) + C * (CAND_INTS + CAND_FEATS) + ext)


def encode_response(lg, v, aux, fh) -> bytes:
    C = lg.shape[0]
    return struct.pack("<Ifff", C, v, float(aux[0]), float(aux[1])) + lg.astype("<f4").tobytes() + fh.astype("<f4").tobytes()


def encode_error(msg: str) -> bytes:
    m = msg.encode()[:4000]
    return struct.pack("<II", ERR, len(m)) + m


class Conn:
    __slots__ = ("sock", "buf", "need", "hdr")

    def __init__(self, sock):
        self.sock, self.buf, self.need, self.hdr = sock, bytearray(), 8, None


def server_tactical_calc(net) -> int:
    """The schema version of the tactical block the net takes, 0 for none: BatchPolicy's contract, read from the checkpoint
    (config.model.tactical_calc). Net refuses such checkpoints, so it is 0 there."""
    contract = getattr(getattr(net, "policy", None), "contract", None)
    return int(getattr(contract, "tactical_calc", 0))


def server_turn_cap(net) -> int:
    """The node cap version 3's turn search was trained with (the contract's `tactical_calc_cap`)."""
    contract = getattr(getattr(net, "policy", None), "contract", None)
    return int(getattr(contract, "tactical_calc_cap", 0) or TURN_CAP)


def hello_bytes(tactical_calc: int, cap: int = TURN_CAP) -> bytes:
    if not tactical_calc:
        return HELLO
    if tactical_calc >= 3:
        dims = struct.pack("<IIIII", HEADER_INTS, TOK_FEATS, CAND_FEATS, TAC_GLOB, tac_cand(tactical_calc))
        return b"ADINFER2" + dims + HELLO_VER + struct.pack("<II", tactical_calc, cap)
    return HELLO_TAC if tactical_calc == 1 else HELLO_TAC + HELLO_VER + struct.pack("<I", tactical_calc)


def serve(a, net: Net) -> None:
    """The event loop: read requests from every client, submit a batch when every client is waiting (pending or in flight)
    or the batch is full or its oldest frame is --deadline-ms old, and answer a batch when the device is done with it.
    Up to --inflight batches are queued on the device at once, so the next batch is gathered while one runs."""
    path = a.socket
    tac = server_tactical_calc(net)
    hello = hello_bytes(tac, server_turn_cap(net))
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
    inflight: collections.deque = collections.deque()      # (job, batch)
    n_inflight = 0
    oldest = 0.0
    deadline = a.deadline_ms / 1000.0
    stats = {"batches": 0, "frames": 0, "t0": time.time(), "hist": np.zeros(12, np.int64), "max": 0, "busy": 0.0}
    busy_since = None
    last_log = time.time()
    prof = collections.Counter()        # seconds per phase of the loop (logged)
    cpu = collections.Counter()         # the loop thread's CPU seconds per phase (wall >> cpu: the thread was waiting for a core)
    sub = collections.Counter()         # wall seconds inside answer/read/submit (collect, encode, send / recv, parse / split+stage, launch)

    def stop(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"infer_server: listening on {path} ({a.device}, {a.dtype}, max batch {a.max_batch}, deadline {a.deadline_ms} ms, "
          f"{a.inflight} in flight, {hello[:8].decode()}{f', tactical block version {tac}' if tac else ''})", flush=True)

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
        t_p = time.perf_counter()
        while len(c.buf) >= c.need:
            if c.hdr is None:
                S, C = struct.unpack_from("<II", c.buf)
                c.hdr = (S, C)
                del c.buf[:8]
                c.need = request_len(S, C, tac)
            else:
                S, C = c.hdr
                body = bytes(c.buf[:c.need])
                del c.buf[:c.need]
                c.hdr, c.need = None, 8
                if not pending:
                    oldest = time.perf_counter()
                pending.append((c, parse_request(body, S, C, tac)))
        sub["read.parse"] += time.perf_counter() - t_p

    def send(c: Conn, data: bytes):
        try:
            k = c.sock.send(data)           # a reply fits the socket buffer: one non-blocking send
            if k < len(data):
                c.sock.setblocking(True)
                c.sock.sendall(data[k:])
                c.sock.setblocking(False)
        except BlockingIOError:
            c.sock.setblocking(True)
            c.sock.sendall(data)
            c.sock.setblocking(False)
        except OSError:
            drop(c)

    def submit():
        nonlocal pending, n_inflight, busy_since
        batch, pending = pending[:a.max_batch], pending[a.max_batch:]
        try:
            job = net.submit([f for _, f in batch])
        except Exception as e:  # a bad frame fails its batch, loudly; the clients exit with the message
            job = e
        inflight.append((job, batch))
        n_inflight += len(batch)
        if busy_since is None:
            busy_since = time.perf_counter()
        stats["batches"] += 1
        stats["frames"] += len(batch)
        stats["hist"][min(11, len(batch).bit_length())] += 1
        stats["max"] = max(stats["max"], len(batch))

    def answer():
        nonlocal n_inflight, busy_since
        job, batch = inflight.popleft()
        n_inflight -= len(batch)
        try:
            if isinstance(job, Exception):
                raise job
            t_0 = time.perf_counter()
            res = net.collect(job)
            t_1 = time.perf_counter()
            msgs = [encode_response(*o) for o in res]
            sub["answer.collect"] += t_1 - t_0
            sub["answer.encode"] += time.perf_counter() - t_1
        except Exception as e:
            print(f"infer_server: batch of {len(batch)} failed: {e!r}", flush=True)
            msgs = [encode_error(f"inference failed: {e!r}")] * len(batch)
        if not inflight and busy_since is not None:
            stats["busy"] += time.perf_counter() - busy_since
            busy_since = None
        t_s = time.perf_counter()
        for (c, _), m in zip(batch, msgs):
            if id(c) in conns:
                send(c, m)
        sub["answer.send"] += time.perf_counter() - t_s

    try:
        while True:
            if inflight:
                timeout = 0.0002            # poll the device
            elif pending:
                timeout = max(0.0, deadline - (time.perf_counter() - oldest))
            else:
                timeout = a.log_every or None
            t_a = time.perf_counter()
            u_a = time.thread_time()
            events = sel.select(timeout)
            t_b = time.perf_counter()
            u_b = time.thread_time()
            prof["select"] += t_b - t_a
            cpu["select"] += u_b - u_a
            for key, _ in events:
                if key.data is None:
                    try:
                        s, _ = ls.accept()
                    except BlockingIOError:
                        continue
                    s.setblocking(True)
                    s.sendall(hello)
                    s.setblocking(False)
                    c = Conn(s)
                    conns[id(c)] = c
                    sel.register(s, selectors.EVENT_READ, c)
                else:
                    read(key.data)
            t_c = time.perf_counter()
            u_c = time.thread_time()
            prof["read"] += t_c - t_b
            cpu["read"] += u_c - u_b
            while inflight and (isinstance(inflight[0][0], Exception) or net.ready(inflight[0][0])):
                answer()
            t_d = time.perf_counter()
            u_d = time.thread_time()
            prof["answer"] += t_d - t_c
            cpu["answer"] += u_d - u_c
            if pending and len(inflight) < a.inflight:
                if (len(pending) >= a.max_batch or len(pending) + n_inflight >= len(conns)
                        or time.perf_counter() - oldest >= deadline):
                    submit()
                    prof["submit"] += time.perf_counter() - t_d
                    cpu["submit"] += time.thread_time() - u_d
                    if pending:
                        oldest = time.perf_counter()
            if a.log_every and time.time() - last_log >= a.log_every:
                now = time.time()
                el = now - stats["t0"]
                nb = max(1, stats["batches"])
                busy = stats["busy"] + (time.perf_counter() - busy_since if busy_since is not None else 0.0)
                if busy_since is not None:
                    busy_since = time.perf_counter()
                print(f"infer_server: {len(conns)} clients, {stats['frames']} frames in {stats['batches']} batches "
                      f"(mean {stats['frames'] / nb:.1f}, max {stats['max']}), {stats['frames'] / el:.0f} frames/s, "
                      f"device queue busy {100 * busy / el:.0f}%, batch-size log2 hist {stats['hist'].tolist()}, "
                      f"{len(net.graphs or ())} graphs ({net.capture_s:.1f} s capturing); loop s: "
                      + " ".join(f"{k} {v:.1f}" for k, v in sorted(prof.items()))
                      + "; cpu s: " + " ".join(f"{k} {v:.1f}" for k, v in sorted(cpu.items()))
                      + "; inside s: " + " ".join(f"{k} {v:.2f}" for k, v in sorted(sub.items())), flush=True)
                prof.clear()
                cpu.clear()
                sub.clear()
                stats.update(batches=0, frames=0, t0=now, max=0, busy=0.0)
                stats["hist"][:] = 0
                last_log = now
    finally:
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


def policy_only(ckpt: str) -> list[str]:
    """The checkpoint's POLICY_ONLY flags. A file with no model config (a Stage B tower) or one that does not load has none:
    the batch path reads or refuses it."""
    try:
        import torch
        cfg = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)["config"]["model"]
    except Exception:
        return []
    return [k for k in POLICY_ONLY if cfg.get(k)]


def serve_policy(a) -> None:
    """sts2eval.policy_batch.serve with this file's socket loop: PolicyRunner + BucketNet answer, so every layer of the
    checkpoint runs, and a tactical_calc checkpoint speaks ADINFER2."""
    if a.stage_b or a.selftest or a.no_graphs or a.length_batching or a.dtype == "tf32":
        raise SystemExit("--impl policy takes no --stage-b, --selftest, --no-graphs, --length-batching or --dtype tf32")
    sys.path.insert(0, str(a.alphadefect))
    os.environ["STS2_ADINFER_SERVER"] = str(Path(__file__).resolve())
    from sts2eval.policy_batch import serve as policy_serve
    precision = "bf16_trunk" if a.bf16 or a.dtype == "bf16" else "fp32_strict"
    policy_serve(["--ckpt", a.ckpt, "--socket", a.socket, "--device", a.device, "--precision", precision,
                  "--value-mode", a.value_mode, "--weights", a.weights, "--max-batch", str(a.max_batch or 128),
                  "--deadline-ms", str(a.deadline_ms), "--inflight", str(a.inflight), "--log-every", str(a.log_every)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage-b", help="Stage B tower weights to apply to --ckpt")
    ap.add_argument("--socket")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--impl", choices=("auto", "batch", "ref", "policy"), default="auto",
                    help="auto: batch, or policy for a checkpoint with POLICY_ONLY layers")
    ap.add_argument("--value-mode", default="contract", help="--impl policy: sts2eval's value mode")
    ap.add_argument("--weights", default="auto", help="--impl policy: the checkpoint's weight set")
    ap.add_argument("--no-graphs", action="store_true", help="run every batch eagerly (no CUDA graphs)")
    ap.add_argument("--dtype", choices=("fp32", "tf32", "bf16"), default="fp32")
    ap.add_argument("--bf16", action="store_true", help="autocast only the batch transformer encoder to BF16")
    ap.add_argument("--length-batching", action="store_true", help="group graph and eager batches by estimated attention cost")
    ap.add_argument("--max-batch", type=int, help="frames per batch at most (default: 256; 128 with --impl policy)")
    ap.add_argument("--deadline-ms", type=float, default=2.0)
    ap.add_argument("--inflight", type=int, default=2, help="batches queued on the device at once")
    ap.add_argument("--log-every", type=float, default=30.0, help="seconds between stats lines (0: none)")
    ap.add_argument("--alphadefect", type=Path, default=Path(os.environ.get("ALPHADEFECT_PY", default_alphadefect())))
    ap.add_argument("--selftest", help="frames.npy from check_framenet.py: check and time, then exit")
    a = ap.parse_args()
    if a.impl == "auto":
        needs = policy_only(a.ckpt)
        a.impl = "policy" if needs else "batch"
        if needs:
            print(f"infer_server: {needs}: serving through sts2eval's BatchPolicy (--impl policy)", flush=True)
    if a.impl == "policy":
        if not a.socket:
            ap.error("--impl policy needs --socket")
        return serve_policy(a)
    a.max_batch = a.max_batch or 256
    net = Net(a.ckpt, a.device, a.dtype, a.alphadefect, a.impl, not a.no_graphs, a.stage_b,
              bf16=a.bf16, length_batching=a.length_batching)
    if a.selftest:
        selftest(a, net)
    elif a.socket:
        serve(a, net)
    else:
        ap.error("--socket or --selftest")


if __name__ == "__main__":
    main()
