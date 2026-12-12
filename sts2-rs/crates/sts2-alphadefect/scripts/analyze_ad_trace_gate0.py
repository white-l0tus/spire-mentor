#!/usr/bin/env python3
"""Gate 0 for Phase 2 search items #1 and #2, from `run_eval --dump-ad-trace`.

usage: analyze_ad_trace_gate0.py [--json] [--f48-floor 48] TRACE.jsonl[.gz] ...

A pair is a candidate c and the greedy move g on the world seeds both were
simulated in: d = mean(v_c - v_g), SE = sd(v_c - v_g) / sqrt(n), t = d / SE.

Gate 0 #1 (paired-difference 2SE final choice). Among roots whose choice
changed, the share with t < 1 (Go: >= 30%), and the realized gain held out:
the worlds are split by the parity of their index, the search's final rule
(log prior + Q / lam) picks again on one half, t comes from that half, and d
of the picked move is measured on the other half (both directions). Go also
needs the gain at t < 1 to be within 2 SE of 0 (SE clustered by run).
Which candidates reached the second round was decided by first-round worlds
of both halves, so held-out gains lean slightly upward.

Gate 0 #2 (Floor-48 paired amplification). Among Floor-48 roots, the share
with a candidate that has abs(d) < 0.06 and yet t >= 3 (Go: >= 5%). The
other counts of that section (either sign, t scaled to 64 worlds) are for
reading only.
"""

import argparse
import gzip
import json
import math
import sys

SMALL_D = 0.06
ZERO = 1e-6


def load(paths):
    """Roots by (seed, step), the last line of each; and the unreadable lines."""
    roots, bad = {}, 0
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    roots[(r["seed"], r["step"])] = r
                except (ValueError, KeyError, TypeError):
                    bad += 1
    return list(roots.values()), bad


def worlds(cand):
    return dict(zip(cand["seeds"], cand["values"]))


def paired(vc, vg, keep=lambda w: True):
    """(n, d, t) of c - g on their shared worlds; t is None under 2 worlds."""
    diffs = [vc[w] - vg[w] for w in vc if w in vg and keep(w)]
    n = len(diffs)
    if n == 0:
        return 0, None, None
    d = sum(diffs) / n
    if n < 2:
        return n, d, None
    se = math.sqrt(sum((x - d) ** 2 for x in diffs) / (n - 1) / n)
    if abs(d) < ZERO:
        return n, d, 0.0
    return n, d, d / se if se >= ZERO else math.copysign(math.inf, d)


def pick(cands, greedy, lam):
    """The final rule over {index: (prior, mean)}: ties to the greedy move,
    then to the earlier candidate."""
    best = None
    for i, (prior, mean) in cands.items():
        score = (math.log(max(prior, 1e-6)) + mean / lam, i == greedy)
        if best is None or score > best[0]:
            best = (score, i)
    return best[1]


def held_out(root):
    """(t on the selection half, gain on the other half) per direction in
    which the rule leaves the greedy move."""
    g = root["greedy_idx"]
    all_worlds = {c["action_idx"]: worlds(c) for c in root["candidates"]}
    priors = {c["action_idx"]: c["prior"] for c in root["candidates"]}
    if g not in all_worlds:
        return
    for half in (0, 1):
        sel = {}
        for i, v in all_worlds.items():
            a = [x for w, x in v.items() if w % 2 == half]
            if len(v) >= root["min_visits"] and a:
                sel[i] = (priors[i], sum(a) / len(a))
        if g not in sel:
            continue
        c = pick(sel, g, root["lam"])
        if c == g:
            continue
        _, _, t = paired(all_worlds[c], all_worlds[g], lambda w: w % 2 == half)
        _, gain, _ = paired(all_worlds[c], all_worlds[g], lambda w: w % 2 != half)
        if t is not None and gain is not None:
            yield t, gain


def clustered(rows):
    """Mean of (cluster, x) rows, its cluster-robust SE, and the counts."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "clusters": 0, "mean": None, "se": None}
    mean = sum(x for _, x in rows) / n
    sums = {}
    for c, x in rows:
        sums[c] = sums.get(c, 0.0) + (x - mean)
    g = len(sums)
    se = math.sqrt(g / (g - 1) * sum(s * s for s in sums.values())) / n if g > 1 else None
    return {"n": n, "clusters": g, "mean": mean, "se": se}


def share(k, n):
    return k / n if n else None


BUCKETS = (("t<1", -math.inf, 1.0), ("1<=t<2", 1.0, 2.0), ("t>=2", 2.0, math.inf))


def bucket(t):
    return next((name for name, lo, hi in BUCKETS if lo <= t < hi), "t>=2")


def gate1(roots):
    changed = [r for r in roots if r["changed"]]
    ts = []
    for r in changed:
        v = {c["action_idx"]: worlds(c) for c in r["candidates"]}
        g, c = r["greedy_idx"], r["chosen_idx"]
        if g in v and c in v:
            t = paired(v[c], v[g])[2]
            if t is not None:
                ts.append(t)
    gains = {name: [] for name, _, _ in BUCKETS}
    for r in roots:
        for t, gain in held_out(r):
            gains[bucket(t)].append((r["seed"], gain))
    buckets = {}
    for name, _, _ in BUCKETS:
        buckets[name] = clustered(gains[name])
        buckets[name]["changed_share"] = share(sum(bucket(t) == name for t in ts), len(ts))
    low = buckets["t<1"]
    low_share = low["changed_share"]
    null = None
    if low["se"] is not None:
        null = abs(low["mean"]) <= 2 * low["se"] + ZERO
    return {
        "changed_roots": len(changed),
        "changed_with_t": len(ts),
        "changed_share_of_roots": share(len(changed), len(roots)),
        "share_t_lt_1": low_share,
        "share_t_le_0": share(sum(t <= 0 for t in ts), len(ts)),
        "buckets": buckets,
        "low_t_gain_indistinct_from_0": null,
        "go": None if low_share is None or null is None else low_share >= 0.30 and null,
    }


def gate2(roots, floor):
    f48 = [r for r in roots if r["floor"] == floor]
    signed = either = scaled = 0
    for r in f48:
        v = {c["action_idx"]: worlds(c) for c in r["candidates"]}
        g = r["greedy_idx"]
        pairs = [paired(v[c], v[g]) for c in v if c != g and g in v]
        small = [(n, d, t) for n, d, t in pairs if t is not None and abs(d) < SMALL_D]
        signed += any(t >= 3.0 for _, _, t in small)
        either += any(abs(t) >= 3.0 for _, _, t in small)
        scaled += any(t * math.sqrt(64 / n) >= 3.0 for n, _, t in small)
    s = share(signed, len(f48))
    return {
        "floor": floor,
        "f48_roots": len(f48),
        "f48_boss3_first_roots": sum(bool(r.get("boss3_first")) for r in f48),
        "f48_runs": len({r["seed"] for r in f48}),
        "small_d_t_ge_3_roots": signed,
        "small_d_t_ge_3_share": s,
        "small_d_abs_t_ge_3_share": share(either, len(f48)),
        "small_d_t_at_64_worlds_ge_3_share": share(scaled, len(f48)),
        "go": None if s is None else s >= 0.05,
    }


def fmt(x, pct=False):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "GO" if x else "NO-GO"
    return f"{100 * x:.1f}%" if pct else f"{x:+.5f}"


def render(rep):
    a, b = rep["gate0_1"], rep["gate0_2"]
    out = [
        f"roots {rep['roots']} (runs {rep['runs']}, unreadable lines {rep['bad_lines']})",
        "",
        "Gate 0 #1: paired-difference 2SE",
        f"  changed roots {a['changed_roots']} ({fmt(a['changed_share_of_roots'], True)} of roots),"
        f" with t {a['changed_with_t']}",
        f"  t < 1: {fmt(a['share_t_lt_1'], True)} (t <= 0: {fmt(a['share_t_le_0'], True)}); need >= 30%",
        "  held-out split-half gain (share = of the changed roots, by their full t):",
    ]
    for name, row in a["buckets"].items():
        se = "n/a" if row["se"] is None else f"{row['se']:.5f}"
        out.append(
            f"    {name:7} share {fmt(row['changed_share'], True):>6}  picks {row['n']:6}"
            f"  gain {fmt(row['mean'])} ± {se} (SE)"
        )
    out += [
        f"  verdict: {fmt(a['go'])}",
        "",
        f"Gate 0 #2: Floor-{b['floor']} paired amplification",
        f"  roots {b['f48_roots']} (first Act 3 boss {b['f48_boss3_first_roots']}, runs {b['f48_runs']})",
        f"  abs(d) < {SMALL_D} and t >= 3: {b['small_d_t_ge_3_roots']}"
        f" ({fmt(b['small_d_t_ge_3_share'], True)}); need >= 5%",
        f"  for reading: abs(t) >= 3: {fmt(b['small_d_abs_t_ge_3_share'], True)};"
        f" t scaled to 64 worlds >= 3: {fmt(b['small_d_t_at_64_worlds_ge_3_share'], True)}",
        f"  verdict: {fmt(b['go'])}",
    ]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--json", action="store_true", help="the report as JSON")
    ap.add_argument("--f48-floor", type=int, default=48)
    args = ap.parse_args(argv)
    roots, bad = load(args.traces)
    rep = {
        "roots": len(roots),
        "runs": len({r["seed"] for r in roots}),
        "bad_lines": bad,
        "gate0_1": gate1(roots),
        "gate0_2": gate2(roots, args.f48_floor),
    }
    print(json.dumps(rep) if args.json else render(rep))


if __name__ == "__main__":
    sys.exit(main())
