#!/usr/bin/env python3
"""Generate the suspend-potential listener sets from the decompilation.

Refactoring plan (experiments/parity/fable_rust_sim_refactoring_plan_20261206.md)
§3.1.3 and §5.4 "중단 유발 집합": a player select can open inside a flow only if
(1) the action body itself selects, or some live listener (2) reshuffles into a
select, (3) auto-plays, or (4) selects / draws in its own body. This script scans
the v0.114.0 decompilation for model classes whose hook overrides call such a
command, and writes `crates/sts2-core/src/suspender_sets_generated.rs`.

Scanned command families (in-combat only; deck selects run out of combat):
  CardPileCmd.Draw / ShuffleIfNecessary / AutoPlayFromDrawPile,
  CardCmd.AutoPlay / DiscardAndDraw, CardSelectCmd.From* except FromDeck* and the
  reward / bundle screens. Overrides named in OUT_OF_COMBAT_HOOKS are skipped.
Monsters are scanned for any in-combat CardSelectCmd call in the whole class
(their move bodies are not hook overrides).

Per-stage view (Phase 1.4): each overriding hook is classified into a stage
(STAGES: turn boundary, in action, draw, shuffle, on hit, on kill, monster
move; an unclassified hook name fails the run), and each (class, hook) entry is
an *opener* when it calls a select or auto-play command, a draw-only listener
otherwise. The file gets one PowerKindSet / RelicKindSet per stage, for all
listeners and for openers (`SUSPENDER_[OPENER_]{POWERS,RELICS}_BY_STAGE`);
`sts2-core/src/suspend_potential.rs` builds the capture gates on them.

Limits: a hook override that reaches a command only through a helper method of
another class is not seen. Potion `OnUse` and card `OnPlay` bodies are action
bodies (category 1), not state listeners, so they are not part of the sets.

  python3 -I scripts/gen_suspender_sets.py [--decompiled DIR] [--check]
--check exits 1 when the checked-in file differs from a fresh generation, and 0
with a notice when the decompilation is absent (game-free checkouts).
"""

import argparse
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RS = os.path.normpath(os.path.join(HERE, "..", "crates", "sts2-core", "src"))
OUT = os.path.join(RS, "suspender_sets_generated.rs")
DEFAULT_DECOMP = os.path.normpath(
    os.path.join(HERE, "..", "..", "sts2-wiki", "decompiled", "v0.114.0")
)

TRIG = re.compile(
    r"\b(CardPileCmd\.(?:Draw|ShuffleIfNecessary|AutoPlayFromDrawPile)"
    r"|CardCmd\.(?:AutoPlay|DiscardAndDraw)"
    r"|CardSelectCmd\.From(?!Deck|SimpleGridForRewards|ChooseABundleScreen)\w+)\b"
)
SELECT = re.compile(
    r"\bCardSelectCmd\.From(?!Deck|SimpleGridForRewards|ChooseABundleScreen)\w+\b"
)
SIG = re.compile(r"^\t(?:public|protected|internal|private)[^\n(]*\boverride\b[^\n(]*?\b(\w+)\s*\(")
OUT_OF_COMBAT_HOOKS = {"AfterObtained", "AfterRemoved", "AfterRoomEntered"}

# Hook stages (refactoring plan §3.1.3, Phase 1.4): the part of a combat flow a
# hook fires in. A gate asks only about the stages the flow it guards can run,
# so a turn-start-only listener (Gambling Chip, Toasty Mittens) never arms a
# capture around a card play. Bit order is the generated `STAGE_*` bits. Every
# hook a scanned override names must be classified here: an unknown hook name
# fails the generation instead of silently landing in no stage.
STAGES = [
    ("TURN_BOUNDARY", "a side's turn start / end, hand draw, the auto pre/post play phases", [
        "AfterPlayerTurnStart", "AfterPlayerTurnStartEarly", "AfterPlayerTurnStartLate",
        "BeforeHandDraw", "BeforeHandDrawLate", "AfterModifyingHandDraw",
        "BeforeSideTurnStart", "AfterSideTurnStart", "AfterSideTurnStartLate",
        "BeforeSideTurnEndVeryEarly", "BeforeSideTurnEndEarly", "BeforeSideTurnEnd",
        "AfterSideTurnEnd", "AfterSideTurnEndLate", "AfterTakingExtraTurn",
        "AfterAutoPrePlayPhaseEntered", "AfterAutoPrePlayPhaseEnteredEarly",
        "AfterAutoPrePlayPhaseEnteredLate", "AfterAutoPostPlayPhaseEntered",
        "AfterEnergyReset", "AfterEnergyResetLate", "AfterBlockCleared",
        "AfterPreventingBlockClear", "BeforeFlush", "BeforeFlushLate", "AfterFlush",
        "BeforeCombatStart", "BeforeCombatStartLate",
    ]),
    ("IN_ACTION", "inside a card play, a potion or another action's effects", [
        "BeforeCardPlayed", "BeforeCardAutoPlayed", "AfterCardPlayed", "AfterCardPlayedLate",
        "AfterCardExhausted", "AfterCardDiscarded", "AfterCardChangedPiles",
        "AfterCardChangedPilesLate", "AfterCardEnteredCombat", "AfterCardGeneratedForCombat",
        "AfterHandEmptied", "BeforePowerAmountChanged", "AfterPowerAmountChanged",
        "AfterModifyingPowerAmountGiven", "AfterModifyingPowerAmountReceived",
        "BeforePotionUsed", "AfterPotionUsed", "AfterPotionDiscarded", "AfterPotionProcured",
        "BeforeBlockGained", "AfterBlockGained", "AfterModifyingBlockAmount",
        "AfterEnergySpent", "AfterModifyingEnergyGain", "AfterModifyingCardPlayCount",
        "AfterModifyingCardPlayResultLocation", "AfterOrbChanneled", "AfterOrbEvoked",
        "AfterModifyingOrbPassiveTriggerCount", "AfterStarsGained", "AfterStarsSpent",
        "AfterSummon", "AfterOstyRevived", "AfterForge", "AfterArrowShot",
        "AfterArrowImpaled", "AfterArrowDislodged", "BeforeAttack", "AfterAttack",
        "AfterCreatureAddedToCombat", "AfterPreventingDraw", "AfterTargetingBlockedVfx",
    ]),
    ("DRAW", "per drawn card, in any draw (an action's, the hand draw, the enemy side's)", [
        "AfterCardDrawnEarly", "AfterCardDrawn",
    ]),
    ("SHUFFLE", "a draw's reshuffle of the discard pile", [
        "AfterShuffle",
    ]),
    ("ON_HIT", "a hit: damage received or given", [
        "BeforeDamageReceived", "AfterDamageReceived", "AfterDamageReceivedLate",
        "AfterDamageGiven", "AfterModifyingDamageAmount", "AfterBlockBroken",
        "AfterCurrentHpChanged", "AfterModifyingHpLostBeforeOsty",
        "AfterModifyingHpLostAfterOsty",
    ]),
    ("ON_KILL", "a death", [
        "BeforeDeath", "AfterDeath", "AfterDiedToDoom", "AfterPreventingDeath",
    ]),
    ("MONSTER_MOVE", "a monster's move body (the enemy side)", [
        "(move bodies)",
    ]),
]
STAGE_OF = {h: i for i, (_, _, hooks) in enumerate(STAGES) for h in hooks}
assert len(STAGE_OF) == sum(len(h) for _, _, h in STAGES), "a hook is in two stages"
# Commands that open a select themselves or auto-play a card (which may
# select); the rest (Draw, ShuffleIfNecessary, DiscardAndDraw) only draw, and a
# draw opens a select only through a DRAW- or SHUFFLE-stage opener.
OPENER = re.compile(r"^(CardSelectCmd\.|CardCmd\.AutoPlay$|CardPileCmd\.AutoPlayFromDrawPile$)")


def overrides(src):
    lines = src.split("\n")
    i = 0
    while i < len(lines):
        m = SIG.match(lines[i])
        if not m:
            i += 1
            continue
        depth, started, body, j = 0, False, [], i
        while j < len(lines):
            line = lines[j]
            body.append(line)
            depth += line.count("{") - line.count("}")
            started = started or "{" in line
            if (started and depth <= 0) or (not started and line.rstrip().endswith(";")):
                break
            j += 1
        yield m.group(1), "\n".join(body)
        i = j + 1


def scan(decomp, family, strip_suffix=""):
    rows = []
    for path in sorted(glob.glob(os.path.join(decomp, f"MegaCrit.Sts2.Core.Models.{family}", "*.cs"))):
        cls = os.path.basename(path)[:-3]
        src = open(path, encoding="utf-8", errors="replace").read()
        hooks = {}
        for name, body in overrides(src):
            if name in OUT_OF_COMBAT_HOOKS:
                continue
            calls = sorted({m.group(0) for m in TRIG.finditer(body)})
            if calls:
                hooks[name] = calls
        if hooks:
            kind = cls[: -len(strip_suffix)] if strip_suffix and cls.endswith(strip_suffix) else cls
            rows.append((kind, cls, hooks))
    return rows


def scan_monsters(decomp):
    rows = []
    for path in sorted(glob.glob(os.path.join(decomp, "MegaCrit.Sts2.Core.Models.Monsters", "*.cs"))):
        cls = os.path.basename(path)[:-3]
        calls = sorted(set(SELECT.findall(open(path, encoding="utf-8", errors="replace").read())))
        if calls:
            rows.append((cls, cls, {"(move bodies)": calls}))
    return rows


def render(sets):
    out = [
        "// GENERATED by sts2-rs/scripts/gen_suspender_sets.py from the v0.114.0",
        "// decompilation. DO NOT EDIT: rerun the script (`--check` verifies).",
        "//",
        "// Model classes whose in-combat hook overrides can open a player select",
        "// inside a flow (refactoring plan §3.1.3). Each entry names the C# class,",
        "// the overriding hooks and the commands found in them.",
        "",
        "use crate::cards::{CardId, EnchantmentId};",
        "use crate::{MonsterKind, PowerKind, PowerKindSet, RelicKind, RelicKindSet};",
        "",
    ]
    spec = [
        ("SUSPENDER_POWER_LIST", "PowerKind", sets["powers"]),
        ("SUSPENDER_RELIC_LIST", "RelicKind", sets["relics"]),
        ("SUSPENDER_MONSTERS", "MonsterKind", sets["monsters"]),
        ("SUSPENDER_CARDS", "CardId", sets["cards"]),
        ("SUSPENDER_ENCHANTMENTS", "EnchantmentId", sets["enchantments"]),
    ]
    for const, enum, rows in spec:
        out.append(f"/// {len(rows)} {enum} listener(s).")
        out.append(f"pub const {const}: &[{enum}] = &[")
        for kind, cls, hooks in rows:
            desc = "; ".join(f"{h}: {', '.join(c)}" for h, c in sorted(hooks.items()))
            out.append(f"    // {cls}: {desc}")
            out.append(f"    {enum}::{kind},")
        out.append("];")
        out.append("")
    out.append("/// [`SUSPENDER_POWER_LIST`] as a presence mask.")
    out.append("pub const SUSPENDER_POWERS: PowerKindSet = PowerKindSet::from_kinds(SUSPENDER_POWER_LIST);")
    out.append("/// [`SUSPENDER_RELIC_LIST`] as an owned-kind mask.")
    out.append("pub const SUSPENDER_RELICS: RelicKindSet = RelicKindSet::from_kinds(SUSPENDER_RELIC_LIST);")
    out.append("")
    out += render_stages(sets)
    out.append("/// C# class names of every entry above, for reports.")
    out.append("pub const SUSPENDER_CLASSES: &[&str] = &[")
    for key in ("powers", "relics", "monsters", "cards", "enchantments"):
        for _, cls, _ in sets[key]:
            out.append(f'    "{cls}",')
    out.append("];")
    return "\n".join(out) + "\n"


def stage_of(cls, hook):
    if hook not in STAGE_OF:
        sys.exit(f"suspender sets: {cls}.{hook} names a hook with no stage; classify it in STAGES")
    return STAGE_OF[hook]


def render_stages(sets):
    """The per-stage view of the sets (Phase 1.4): stage bits, and for powers
    and relics one kind list and mask per stage, all listeners and openers."""
    n = len(STAGES)
    out = [
        "// ---- Per-stage view (plan §3.1.3, Phase 1.4) ----",
        "//",
        "// A listener is in stage S's set when one of its hooks of stage S calls a",
        "// scanned command; an *opener* there when that hook opens a select itself",
        "// (`CardSelectCmd`) or auto-plays a card (`CardCmd.AutoPlay`,",
        "// `CardPileCmd.AutoPlayFromDrawPile`). A listener that only draws opens a",
        "// select only through a DRAW- or SHUFFLE-stage opener (a reshuffle grid,",
        "// a drawn card auto-played).",
        "",
        "/// Number of hook stages.",
        f"pub const SUSPEND_STAGE_COUNT: usize = {n};",
    ]
    for i, (name, doc, hooks) in enumerate(STAGES):
        out.append(f"/// Stage bit {i}: {doc}.")
        out.append(f"/// Hooks: {', '.join(hooks)}.")
        out.append(f"pub const STAGE_{name}: u8 = 1 << {i};")
    out.append("/// Stage names, by bit index.")
    out.append("pub const SUSPEND_STAGE_NAMES: [&str; SUSPEND_STAGE_COUNT] = [")
    out.extend(f'    "{name.lower()}",' for name, _, _ in STAGES)
    out.append("];")
    out.append("")

    def per_stage(rows):
        allk = [[] for _ in range(n)]
        opk = [[] for _ in range(n)]
        for kind, cls, hooks in rows:
            seen, seen_op = set(), set()
            for hook, calls in sorted(hooks.items()):
                st = stage_of(cls, hook)
                seen.add(st)
                if any(OPENER.match(c) for c in calls):
                    seen_op.add(st)
            for st in sorted(seen):
                allk[st].append(kind)
            for st in sorted(seen_op):
                opk[st].append(kind)
        return allk, opk

    for fam, enum, setty, rows in (
        ("POWER", "PowerKind", "PowerKindSet", sets["powers"]),
        ("RELIC", "RelicKind", "RelicKindSet", sets["relics"]),
    ):
        allk, opk = per_stage(rows)
        for label, lists, doc in (
            ("", allk, "listeners"),
            ("OPENER_", opk, "openers (select / auto-play commands)"),
        ):
            out.append(f"/// {enum} {doc} by stage bit index.")
            out.append(f"pub const SUSPENDER_{label}{fam}_LISTS_BY_STAGE: [&[{enum}]; SUSPEND_STAGE_COUNT] = [")
            for i, kinds in enumerate(lists):
                body = ", ".join(f"{enum}::{k}" for k in kinds)
                out.append(f"    &[{body}], // {STAGES[i][0].lower()}")
            out.append("];")
            out.append(f"/// [`SUSPENDER_{label}{fam}_LISTS_BY_STAGE`] as masks.")
            out.append(f"pub const SUSPENDER_{label}{fam}S_BY_STAGE: [{setty}; SUSPEND_STAGE_COUNT] = [")
            for i in range(n):
                out.append(f"    {setty}::from_kinds(SUSPENDER_{label}{fam}_LISTS_BY_STAGE[{i}]),")
            out.append("];")
            out.append("")

    def union_bits(keys):
        bits = 0
        for key in keys:
            for _, cls, hooks in sets[key]:
                for hook in hooks:
                    bits |= 1 << stage_of(cls, hook)
        return bits

    out.append("/// Stages of the [`SUSPENDER_MONSTERS`] listeners.")
    out.append(f"pub const SUSPENDER_MONSTER_STAGES: u8 = {union_bits(['monsters']):#04x};")
    out.append("/// Stages of the [`SUSPENDER_CARDS`] and [`SUSPENDER_ENCHANTMENTS`] listeners.")
    out.append(f"pub const SUSPENDER_CARD_STAGES: u8 = {union_bits(['cards', 'enchantments']):#04x};")
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decompiled", default=DEFAULT_DECOMP)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(a.decompiled):
        if a.check:
            print(f"suspender sets: decompilation absent ({a.decompiled}); check skipped")
            return 0
        ap.error(f"no decompilation at {a.decompiled}")
    sets = {
        "powers": scan(a.decompiled, "Powers", "Power"),
        "relics": scan(a.decompiled, "Relics"),
        "monsters": scan_monsters(a.decompiled),
        "cards": scan(a.decompiled, "Cards"),
        "enchantments": scan(a.decompiled, "Enchantments"),
    }
    # A card's (or its enchantment's) own OnPlay runs inside the action body
    # (category 1): a listener only when it overrides some other hook.
    for key in ("cards", "enchantments"):
        sets[key] = [
            (k, c, hooks)
            for k, c, hooks in ((k, c, {h: v for h, v in hs.items() if h != "OnPlay"}) for k, c, hs in sets[key])
            if hooks
        ]
    text = render(sets)
    if a.check:
        old = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if old != text:
            print(f"suspender sets: {OUT} is stale; rerun scripts/gen_suspender_sets.py", file=sys.stderr)
            return 1
        print(f"suspender sets: up to date ({sum(len(v) for v in sets.values())} classes)")
        return 0
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {OUT}: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
