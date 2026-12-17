//! Taxonomy audit of the dominance overrides of `--reorder --swap`.
//!
//! Greedy runs as `run_eval` plays them, with rule 2 alone on
//! (`rules::Cfg { reorder, swap }`, no lethal, draw-first or next-turn rule).
//! Every decision where the rule fired and its first move is not the model's
//! argmax is written as one JSON line: the board, both lines replayed move by
//! move, the margin, a counter-relic ablation of the proof, the tactical block
//! the model saw, and the 1-turn features a `tc=3` block could compute.
//! One JSON line per run goes to `--runs`.
//!
//! ```text
//! reorder_swap_audit --seeds RV1.json --start 0 --count 30 --character defect \
//!     --game-mode dread --infer remote:/path/srv.sock --tag defect_v3700 \
//!     --out records.jsonl --runs runs.jsonl
//! ```
#![allow(clippy::all, clippy::pedantic)]
#![recursion_limit = "512"]

use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::obs::ObsState;
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::dominance::{self, BContinuation, Continuation, Ctx, Opts, Verdict};
use sts2_alphadefect::model::Model;
use sts2_alphadefect::replay::{self, Taken};
use sts2_alphadefect::rules::{self, ReorderRec, RulesOut};
use sts2_core::potions::CharacterId;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::{Action, CardUid, CombatState, GameMode, GameVersion, PowerKind, RelicKind};

/// Relics that count plays or react to the order of plays.
const COUNTER_RELICS: &[&str] = &[
    "PenNib",
    "Shuriken",
    "Kunai",
    "OrnamentalFan",
    "Nunchaku",
    "InkBottle",
    "LetterOpener",
    "Kusarigama",
    "IronClub",
    "JossPaper",
    "TuningFork",
    "GalacticDust",
    "RainbowRing",
    "GamePiece",
    "LostWisp",
    "DaughterOfTheWind",
    "Permafrost",
    "Pocketwatch",
    "ArtOfWar",
    "BrilliantScarf",
    "MummifiedHand",
    "Metronome",
    "EmotionChip",
    "VelvetChoker",
    "Sundial",
    "HappyFlower",
    "FakeHappyFlower",
];

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    character: CharacterId,
    game_mode: GameMode,
    infer: String,
    tag: String,
    out: PathBuf,
    runs: PathBuf,
    budget_ms: f64,
    max_run_secs: f64,
}

fn usage() -> ! {
    eprintln!(
        "usage: reorder_swap_audit --seeds F --start N --count N --character fool|defect|regent|silent|ironclad|necrobinder \
         --game-mode standard|dread --infer remote:SOCK --tag NAME --out F --runs F [--budget-ms 60000] [--max-run-secs 7200]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        seeds: PathBuf::new(),
        start: 0,
        count: 1,
        character: CharacterId::Fool,
        game_mode: GameMode::Standard,
        infer: String::new(),
        tag: String::new(),
        out: PathBuf::new(),
        runs: PathBuf::new(),
        budget_ms: 60_000.0,
        max_run_secs: 7200.0,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut it = v.into_iter();
    while let Some(k) = it.next() {
        let val = it.next().unwrap_or_else(|| usage());
        match k.as_str() {
            "--seeds" => a.seeds = val.into(),
            "--start" => a.start = val.parse().unwrap_or_else(|_| usage()),
            "--count" => a.count = val.parse().unwrap_or_else(|_| usage()),
            "--character" => {
                a.character = match val.to_ascii_lowercase().as_str() {
                    "fool" => CharacterId::Fool,
                    "defect" => CharacterId::Defect,
                    "regent" => CharacterId::Regent,
                    "silent" => CharacterId::Silent,
                    "ironclad" => CharacterId::Ironclad,
                    "necrobinder" => CharacterId::Necrobinder,
                    _ => usage(),
                }
            }
            "--game-mode" => a.game_mode = GameMode::parse(&val).unwrap_or_else(|| usage()),
            "--infer" => a.infer = val,
            "--tag" => a.tag = val,
            "--out" => a.out = val.into(),
            "--runs" => a.runs = val.into(),
            "--budget-ms" => a.budget_ms = val.parse().unwrap_or_else(|_| usage()),
            "--max-run-secs" => a.max_run_secs = val.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    if a.seeds.as_os_str().is_empty() || a.infer.is_empty() || a.out.as_os_str().is_empty() {
        usage();
    }
    a
}

/// What host candidate `a` does, as an engine move (`backend::taken_of`).
fn taken_of(rm: &RunManager, a: RunAction) -> Option<Taken> {
    let st = rm.combat.as_ref()?;
    match a {
        RunAction::PlayCard { hand_idx, target } => {
            let uid = *st.player.hand.get(hand_idx)?;
            let target = match target {
                Some(t) => Some(u8::try_from(t).ok()?),
                None => {
                    let card = sts2_core::card_by_uid(&st.cards, uid)?;
                    if card.target_type == sts2_core::cards::TargetType::Enemy {
                        let i = st.enemy_uids.iter().position(|u| {
                            st.creatures
                                .iter()
                                .find(|c| c.id == u.0)
                                .is_some_and(|c| c.current_hp > 0)
                        })?;
                        Some(u8::try_from(i).ok()?)
                    } else {
                        None
                    }
                }
            };
            Some(Taken::Play { uid, target })
        }
        RunAction::DrinkPotion {
            potion_slot,
            target,
        } => {
            let belt = st
                .player
                .potion_slot_indices
                .get(potion_slot)
                .copied()
                .filter(|_| st.player.potion_slot_indices.len() == st.player.potions.len())
                .or_else(|| u8::try_from(potion_slot).ok())?;
            Some(Taken::Potion {
                belt,
                target: target.map(u8::try_from).transpose().ok()?,
            })
        }
        _ => None,
    }
}

fn r2(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn creature_of(st: &CombatState, i: usize) -> Option<&sts2_core::Creature> {
    let u = st.enemy_uids.get(i)?;
    st.creatures.iter().find(|c| c.id == u.0)
}

fn powers_of(st: &CombatState, c: &sts2_core::Creature) -> BTreeMap<String, i32> {
    let mut m = BTreeMap::new();
    for p in &c.powers {
        if let Some(w) = st.powers.get_by_id(p.0) {
            *m.entry(format!("{:?}", w.kind)).or_insert(0) += w.amount;
        }
    }
    m
}

fn player_powers(st: &CombatState) -> BTreeMap<String, i32> {
    let me = st.player.creature_uid;
    me.and_then(|u| st.creatures.iter().find(|c| c.id == u.0))
        .map(|c| powers_of(st, c))
        .unwrap_or_default()
}

fn delta(a: &BTreeMap<String, i32>, b: &BTreeMap<String, i32>) -> BTreeMap<String, i32> {
    let mut m = BTreeMap::new();
    for (k, v) in b {
        let d = v - a.get(k).copied().unwrap_or(0);
        if d != 0 {
            m.insert(k.clone(), d);
        }
    }
    for (k, v) in a {
        if !b.contains_key(k) && *v != 0 {
            m.insert(k.clone(), -v);
        }
    }
    m
}

fn orbs_of(st: &CombatState) -> Vec<String> {
    st.player
        .orbs
        .slots
        .iter()
        .map(|o| {
            let s = format!("{o:?}");
            s.split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or("")
                .to_string()
        })
        .collect()
}

fn card_json(st: &CombatState, uid: CardUid) -> Value {
    match sts2_core::card_by_uid(&st.cards, uid) {
        Some(c) => json!({
            "name": c.card_id.to_python_name(),
            "type": format!("{:?}", c.card_type),
            "cost": if c.is_x_cost() { -1 } else { sts2_core::hooks::effective_card_cost(st, uid) },
            "upgraded": c.upgraded,
            "uid": uid.0.get(),
        }),
        None => json!({"name": "?", "uid": uid.0.get()}),
    }
}

fn move_json(st: &CombatState, t: Taken) -> Value {
    match t {
        Taken::Play { uid, target } => {
            let mut v = card_json(st, uid);
            v["kind"] = json!("card");
            v["target"] = json!(target);
            v["target_name"] = json!(target
                .and_then(|t| creature_of(st, usize::from(t)))
                .map(|c| c.monster_id.0));
            v
        }
        Taken::Potion { belt, target } => {
            let name = replay::belt_index(st, belt)
                .and_then(|j| st.player.potions.get(usize::from(j)))
                .map(|k| format!("{k:?}"));
            json!({"kind": "potion", "name": name, "target": target})
        }
        other => {
            let name = match other {
                Taken::Pick(Some(u)) => sts2_core::card_by_uid(&st.cards, u)
                    .map(|c| c.card_id.to_python_name().to_string()),
                _ => None,
            };
            json!({"kind": "choice", "name": name, "raw": format!("{other:?}")})
        }
    }
}

/// What ending the turn at `st` comes to, on the rebuild's own RNG.
#[derive(Clone, Copy, Debug)]
struct End {
    dead: bool,
    won: bool,
    hp: i32,
}

fn end_turn(st: &CombatState) -> (End, CombatState) {
    let mut s = st.clone();
    if !s.is_over {
        for phase in 0..sts2_core::combat_loop::END_TURN_PHASE_COUNT - 1 {
            match sts2_core::combat_loop::end_turn_phase(&mut s, phase) {
                sts2_core::StepResult::Advanced => {}
                _ => break,
            }
            if s.is_over {
                break;
            }
        }
    }
    let dead = (s.is_over && !s.player_won) || s.player.current_hp <= 0;
    (
        End {
            dead,
            won: s.is_over && s.player_won && !dead,
            hp: s.player.current_hp.max(0),
        },
        s,
    )
}

fn enemy_hp_sum(st: &CombatState) -> i32 {
    (0..st.enemy_uids.len())
        .filter_map(|i| creature_of(st, i))
        .map(|c| c.current_hp.max(0))
        .sum()
}

fn alive_count(st: &CombatState) -> i32 {
    (0..st.enemy_uids.len())
        .filter_map(|i| creature_of(st, i))
        .filter(|c| c.current_hp > 0)
        .count() as i32
}

/// A line replayed move by move: what each move did, and how the turn ends
/// when it is ended right after the line.
fn line_json(start: &CombatState, moves: &[Taken]) -> Value {
    let mut st = start.clone();
    let mut steps = Vec::new();
    let mut failed = Value::Null;
    for &t in moves {
        if st.is_over {
            break;
        }
        let before = st.clone();
        let mut v = move_json(&before, t);
        if let Err(e) = replay::exec(&mut st, t) {
            failed = json!(e);
            break;
        }
        let mut dmg = Vec::new();
        let mut blk_dmg = 0;
        let mut kills = 0;
        let mut enemy_powers = BTreeMap::new();
        for i in 0..before.enemy_uids.len() {
            let (Some(a), Some(b)) = (creature_of(&before, i), creature_of(&st, i)) else {
                dmg.push(0);
                continue;
            };
            dmg.push(a.current_hp.max(0) - b.current_hp.max(0));
            if a.current_hp > 0 {
                blk_dmg += (a.block - b.block).max(0);
            }
            if a.current_hp > 0 && b.current_hp <= 0 {
                kills += 1;
            } else if b.current_hp > 0 {
                for (k, d) in delta(&powers_of(&before, a), &powers_of(&st, b)) {
                    *enemy_powers.entry(k).or_insert(0) += d;
                }
            }
        }
        v["dmg"] = json!(dmg);
        v["blk_dmg"] = json!(blk_dmg);
        v["kills"] = json!(kills);
        v["block"] = json!(st.player.block - before.player.block);
        v["hp"] = json!(st.player.current_hp - before.player.current_hp);
        v["energy"] = json!(st.player.energy - before.player.energy);
        v["drew"] = json!(replay::took_from_top(&before, &st));
        v["rng"] = json!(dominance::touches_rng(&before, &st));
        v["player_powers"] = json!(delta(&player_powers(&before), &player_powers(&st)));
        v["enemy_powers"] = json!(enemy_powers);
        let (ob, oa) = (orbs_of(&before), orbs_of(&st));
        if ob != oa {
            v["orbs"] = json!([ob, oa]);
        }
        steps.push(v);
    }
    let (end, after) = end_turn(&st);
    json!({
        "steps": steps,
        "failed": failed,
        "turn_end": {
            "enemy_hp": enemy_hp_sum(&st),
            "enemies_alive": alive_count(&st),
            "block": st.player.block,
            "energy": st.player.energy,
            "hp": st.player.current_hp,
            "won_in_turn": st.is_over && st.player_won,
        },
        "after_enemy": {
            "enemy_hp": enemy_hp_sum(&after),
            "enemies_alive": alive_count(&after),
            "hp": end.hp,
            "dead": end.dead,
            "won": end.won,
        },
    })
}

fn verdict_json(v: &Verdict) -> Value {
    match v {
        Verdict::Dominant { margin } => json!({"v": "dominant", "why": margin}),
        Verdict::NotDominant { reason } => json!({"v": "not_dominant", "why": reason}),
        Verdict::NotProven { reason } => json!({"v": "not_proven", "why": reason}),
    }
}

/// The rule's screen (both lines, turn ended right after, no model) on `st`.
fn screen(st: &CombatState, a: &[Taken], b: &[Taken]) -> Value {
    let opts = Opts {
        a_continuation: Continuation::Moves(Vec::new()),
        b_continuation: BContinuation::CopyA,
        ..Opts::default()
    };
    let c = dominance::dominates(
        &Ctx {
            start: st,
            model: None,
        },
        a,
        b,
        &opts,
    );
    verdict_json(&c.verdict)
}

// ───────────────────────────── tc=3 candidates ─────────────────────────────

/// One reachable end of the turn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pt {
    dead: bool,
    won: bool,
    loss: i32,
    kills: i32,
    dmg: i32,
}

fn ge(a: &Pt, b: &Pt) -> bool {
    (!a.dead || b.dead)
        && (a.won || !b.won)
        && a.loss <= b.loss
        && a.kills >= b.kills
        && a.dmg >= b.dmg
}

fn insert(front: &mut Vec<Pt>, p: Pt) {
    if front.iter().any(|q| ge(q, &p)) {
        return;
    }
    front.retain(|q| !ge(&p, q));
    front.push(p);
}

/// The Pareto frontier of `(win, HP loss, kills, damage)` over the ways to
/// finish the turn with cards in hand at the root (no potions).
struct Search<'a> {
    hand: &'a [CardUid],
    hp0: i32,
    enemy0: i32,
    alive0: i32,
    memo: HashMap<u64, Vec<Pt>>,
    nodes: usize,
    cap: usize,
    truncated: bool,
}

impl Search<'_> {
    fn leaf(&self, st: &CombatState) -> Pt {
        let (end, after) = end_turn(st);
        Pt {
            dead: end.dead,
            won: end.won,
            loss: self.hp0 - end.hp,
            kills: self.alive0 - alive_count(&after),
            dmg: self.enemy0 - enemy_hp_sum(&after),
        }
    }

    fn moves(&self, st: &CombatState) -> Vec<Taken> {
        let mut out = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for a in sts2_core::legal_actions(st) {
            match a {
                Action::PlayCard { hand_index, target } => {
                    let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
                        continue;
                    };
                    if !self.hand.contains(&uid) {
                        continue;
                    }
                    let key = format!("{}|{target:?}", replay::card_key(st, uid));
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    out.push(Taken::Play { uid, target });
                }
                Action::ResolveChoice { selection } => match selection.as_slice() {
                    [] => out.push(Taken::Pick(None)),
                    [i] => {
                        let o = st
                            .pending_choice
                            .as_ref()
                            .and_then(|pc| pc.options.get(usize::from(*i)));
                        out.push(match o.and_then(|o| o.card_uid) {
                            Some(u) => Taken::Pick(Some(u)),
                            None => Taken::PickAt(*i),
                        });
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        out
    }

    fn front(&mut self, st: &CombatState, depth: usize) -> Vec<Pt> {
        let key = sts2_core::state_hash(st);
        if let Some(f) = self.memo.get(&key) {
            return f.clone();
        }
        self.nodes += 1;
        let mut f = Vec::new();
        if st.pending_choice.is_none() || st.is_over {
            insert(&mut f, self.leaf(st));
        }
        if !st.is_over {
            if depth == 0 || self.nodes >= self.cap {
                self.truncated = true;
            } else {
                for t in self.moves(st) {
                    let mut c = st.clone();
                    if replay::exec(&mut c, t).is_err() {
                        continue;
                    }
                    for p in self.front(&c, depth - 1) {
                        insert(&mut f, p);
                    }
                }
            }
        }
        self.memo.insert(key, f.clone());
        f
    }
}

fn front_json(f: &[Pt]) -> Value {
    if f.is_empty() {
        return Value::Null;
    }
    let alive: Vec<&Pt> = if f.iter().any(|p| !p.dead) {
        f.iter().filter(|p| !p.dead).collect()
    } else {
        f.iter().collect()
    };
    json!({
        "n": f.len(),
        "can_win": f.iter().any(|p| p.won),
        "can_survive": f.iter().any(|p| !p.dead),
        "min_loss": alive.iter().map(|p| p.loss).min(),
        "max_kills": alive.iter().map(|p| p.kills).max(),
        "max_dmg": alive.iter().map(|p| p.dmg).max(),
    })
}

fn pareto(st: &CombatState, g: Option<Taken>, p: Option<Taken>) -> Value {
    let hand: Vec<CardUid> = st.player.hand.iter().copied().collect();
    let t0 = Instant::now();
    let mut s = Search {
        hand: &hand,
        hp0: st.player.current_hp,
        enemy0: enemy_hp_sum(st),
        alive0: alive_count(st),
        memo: HashMap::new(),
        nodes: 0,
        cap: 0,
        truncated: false,
    };
    let after = |s: &mut Search<'_>, t: Option<Taken>| -> Option<Vec<Pt>> {
        // Each first move gets its own node budget.
        s.cap = s.nodes + 40_000;
        match t {
            None => Some(vec![s.leaf(st)]),
            Some(t) => {
                let mut c = st.clone();
                replay::exec(&mut c, t).ok()?;
                Some(s.front(&c, 12))
            }
        }
    };
    let fp = after(&mut s, p);
    let tp = s.truncated;
    s.truncated = false;
    let fg = after(&mut s, g);
    let tg = s.truncated;
    let (Some(fp), Some(fg)) = (fp, fg) else {
        return json!({"error": "a first move does not replay"});
    };
    let covers = |x: &[Pt], y: &[Pt]| y.iter().all(|q| x.iter().any(|r| ge(r, q)));
    let rel = match (covers(&fp, &fg), covers(&fg, &fp)) {
        (true, true) => "equal",
        (true, false) => "p_dominates",
        (false, true) => "g_dominates",
        (false, false) => "incomparable",
    };
    json!({
        "g": front_json(&fg), "p": front_json(&fp), "relation": rel,
        "nodes": s.nodes, "truncated": tp || tg, "ms": r2(t0.elapsed().as_secs_f64() * 1000.0),
    })
}

/// Damage (HP and block) plus block gained by each other hand card's best
/// play at `st`.
fn outputs(st: &CombatState, hand: &[CardUid], skip: CardUid) -> BTreeMap<u32, i32> {
    let mut m: BTreeMap<u32, i32> = BTreeMap::new();
    if st.is_over || st.pending_choice.is_some() {
        return m;
    }
    for a in sts2_core::legal_actions(st) {
        let Action::PlayCard { hand_index, target } = a else {
            continue;
        };
        let Some(&uid) = st.player.hand.get(usize::from(hand_index)) else {
            continue;
        };
        if uid == skip || !hand.contains(&uid) {
            continue;
        }
        let mut c = st.clone();
        if replay::exec(&mut c, Taken::Play { uid, target }).is_err() {
            continue;
        }
        let mut out = (c.player.block - st.player.block).max(0);
        for i in 0..st.enemy_uids.len() {
            let (Some(x), Some(y)) = (creature_of(st, i), creature_of(&c, i)) else {
                continue;
            };
            if x.current_hp > 0 {
                out += x.current_hp - y.current_hp.max(0) + (x.block - y.block).max(0);
            }
        }
        let e = m.entry(uid.0.get() as u32).or_insert(i32::MIN);
        *e = (*e).max(out);
    }
    m
}

/// `COrderSynergyGain`: how much more the rest of the hand does (damage plus
/// block, each card alone, best target) once `t` has been played.
fn synergy(st: &CombatState, t: Option<Taken>) -> Value {
    let Some(Taken::Play { uid, .. }) = t else {
        return Value::Null;
    };
    let hand: Vec<CardUid> = st.player.hand.iter().copied().collect();
    let mut after = st.clone();
    if replay::exec(&mut after, t.unwrap()).is_err() {
        return Value::Null;
    }
    let before = outputs(st, &hand, uid);
    let then = outputs(&after, &hand, uid);
    let mut sum = 0;
    let mut best = 0;
    for (k, v) in &then {
        if let Some(b) = before.get(k) {
            sum += v - b;
            best = best.max(v - b);
        }
    }
    json!({"sum": sum, "best": best})
}

/// One card played alone at `st`.
struct Single {
    enemies: Vec<i32>,
    block: i32,
    hp: i32,
    energy: i32,
    plain: bool,
}

fn single(st: &CombatState, t: Taken) -> Option<Single> {
    let mut c = st.clone();
    replay::exec(&mut c, t).ok()?;
    let mut enemies = Vec::new();
    let mut plain = replay::took_from_top(st, &c) == 0
        && !dominance::touches_rng(st, &c)
        && c.pending_choice.is_none()
        && player_powers(st) == player_powers(&c)
        && orbs_of(st) == orbs_of(&c);
    for i in 0..st.enemy_uids.len() {
        let (a, b) = (creature_of(st, i)?, creature_of(&c, i)?);
        enemies.push(if b.current_hp <= 0 {
            0
        } else {
            b.current_hp + b.block
        });
        if b.current_hp > 0 && powers_of(st, a) != powers_of(&c, b) {
            plain = false;
        }
    }
    Some(Single {
        enemies,
        block: c.player.block,
        hp: c.player.current_hp,
        energy: c.player.energy,
        plain,
    })
}

/// `CStrictlyDominated`: the hand cards of the same or lower cost whose play
/// alone is at least `t`'s on every enemy's HP + block, block and HP, and
/// better on one. Only a plain `t` (no powers, orbs, draws or rolls) is judged.
fn dominated_by(st: &CombatState, t: Option<Taken>) -> Value {
    let Some(Taken::Play { uid, target }) = t else {
        return Value::Null;
    };
    let Some(x) = single(st, Taken::Play { uid, target }) else {
        return Value::Null;
    };
    if !x.plain {
        return json!({"plain": false, "by": []});
    }
    let cost = sts2_core::hooks::effective_card_cost(st, uid);
    let mut by: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for a in sts2_core::legal_actions(st) {
        let Action::PlayCard {
            hand_index,
            target: ty,
        } = a
        else {
            continue;
        };
        let Some(&y) = st.player.hand.get(usize::from(hand_index)) else {
            continue;
        };
        if y == uid || replay::card_key(st, y) == replay::card_key(st, uid) {
            continue;
        }
        if sts2_core::hooks::effective_card_cost(st, y) > cost {
            continue;
        }
        let Some(s) = single(st, Taken::Play { uid: y, target: ty }) else {
            continue;
        };
        let weak = s.enemies.iter().zip(&x.enemies).all(|(p, q)| p <= q)
            && s.block >= x.block
            && s.hp >= x.hp
            && s.energy >= x.energy;
        let strict = s.enemies.iter().zip(&x.enemies).any(|(p, q)| p < q)
            || s.block > x.block
            || s.hp > x.hp
            || s.energy > x.energy;
        if weak && strict {
            let k = replay::card_key(st, y);
            if !seen.contains(&k) {
                seen.push(k);
                by.push(card_json(st, y));
            }
        }
    }
    json!({"plain": true, "by": by})
}

/// `COverblockWaste`: `t` gains block that the enemies' turn has no use for.
fn overblock(st: &CombatState, t: Option<Taken>) -> Value {
    let Some(t @ Taken::Play { .. }) = t else {
        return Value::Null;
    };
    let mut c = st.clone();
    if replay::exec(&mut c, t).is_err() {
        return Value::Null;
    }
    let gain = c.player.block - st.player.block;
    let carries = st.player_power_amount(PowerKind::Barricade) > 0
        || st.player_power_amount(PowerKind::Blur) > 0
        || st.relics.owns(RelicKind::SturdyClamp);
    let (now, _) = end_turn(st);
    let mut naked = st.clone();
    let loss_now = st.player.current_hp - now.hp;
    naked.player.block = st.player.block + gain.max(0);
    let (with, _) = end_turn(&naked);
    let saved = with.hp - now.hp;
    json!({"block": gain, "loss_now": loss_now, "hp_saved_by_block": saved, "carries": carries,
           "waste": (gain - saved).max(0),
           "full_waste": gain > 0 && saved <= 0 && !carries})
}

fn tac_row(f: &fool_alphadefect_adapter::obs::Frame, i: usize) -> Value {
    let base = (f.cand_base + i) * 16;
    match f.xc.get(base..base + 16) {
        Some(r) => json!(r.iter().map(|&x| r2(f64::from(x))).collect::<Vec<_>>()),
        None => Value::Null,
    }
}

// ─────────────────────────────── the record ───────────────────────────────

#[allow(clippy::too_many_arguments)]
fn record(
    args: &Args,
    seed: &str,
    header: &[i32],
    room: &str,
    fight: usize,
    step: usize,
    rm: &RunManager,
    host: &Host,
    frame: &fool_alphadefect_adapter::obs::Frame,
    probs: &[f64],
    greedy: usize,
    pick: usize,
    r: &RulesOut,
    rr: &ReorderRec,
    rules_ms: f64,
) -> Value {
    let st = rm.combat.as_ref().expect("a fight");
    let ga = host.actions()[greedy];
    let pa = host.actions()[pick];
    let g = taken_of(rm, ga);
    let p = taken_of(rm, pa);
    let act_json = |a: RunAction, t: Option<Taken>| match t {
        Some(t) => move_json(st, t),
        None => {
            if a == RunAction::EndTurn {
                json!({"kind": "end_turn", "name": "END_TURN"})
            } else {
                json!({"kind": "other", "name": format!("{a:?}")})
            }
        }
    };
    let a_moves = rules::flatten(&r.reorder_units);
    let b_moves = rr.line.clone().unwrap_or_default();
    let relics: Vec<String> = st.relics.iter().map(|x| format!("{:?}", x.kind)).collect();
    let counters: Vec<String> = relics
        .iter()
        .filter(|k| COUNTER_RELICS.contains(&k.as_str()))
        .cloned()
        .collect();
    let ablation = if counters.is_empty() {
        Value::Null
    } else {
        let mut bare = st.clone();
        bare.relics
            .retain(|x| !COUNTER_RELICS.contains(&format!("{:?}", x.kind).as_str()));
        screen(&bare, &a_moves, &b_moves)
    };
    let enemies: Vec<Value> = (0..st.enemy_uids.len())
        .filter_map(|i| creature_of(st, i))
        .map(|c| {
            json!({"name": c.monster_id.0, "hp": c.current_hp, "block": c.block,
                   "powers": powers_of(st, c),
                   "intent": c.intent.as_ref().map(|x| format!("{x:?}"))})
        })
        .collect();
    let hand: Vec<Value> = st
        .player
        .hand
        .iter()
        .map(|&u| card_json(st, u))
        .collect();
    let (now, _) = end_turn(st);
    let mut naked = st.clone();
    naked.player.block = 0;
    let (bare_now, _) = end_turn(&naked);
    let is_swap = rr.swap.is_some();
    let order_changed = rr.order.iter().enumerate().any(|(i, &j)| i != j);
    let line_a = line_json(st, &a_moves);
    let line_b = line_json(st, &b_moves);
    let potions: Vec<String> = st.player.potions.iter().map(|k| format!("{k:?}")).collect();
    json!({
        "tag": args.tag,
        "char": format!("{:?}", args.character),
        "mode": args.game_mode.as_str(),
        "seed": seed,
        "act": header[6], "floor": header[7], "room": room,
        "fight": fight, "step": step, "turn": st.turn_number(),
        "player_hp": st.player.current_hp, "max_hp": st.player.max_hp,
        "player_block": st.player.block,
        "incoming_dmg_before": naked.player.current_hp - bare_now.hp,
        "hp_loss_if_end_now": st.player.current_hp - now.hp,
        "energy": st.player.energy,
        "hand": hand, "enemies": enemies, "relics": relics, "potions": potions,
        "player_powers": player_powers(st), "orbs": orbs_of(st),
        "n_candidates": host.actions().len(),
        "model_prob": probs.get(greedy).map(|&x| r2(x)),
        "override_prob": probs.get(pick).map(|&x| r2(x)),
        "model_first_action": act_json(ga, g),
        "override_first_action": act_json(pa, p),
        "model_line": line_a, "override_line": line_b,
        "is_swap": is_swap,
        "swap_out": rr.swap.map(|s| card_json(st, s.out)),
        "swap_in": rr.swap.map(|s| card_json(st, s.inn)),
        "order": rr.order, "order_changed": order_changed,
        "retargets": rr.retargets, "used_tail": rr.tail > 0, "tail": rr.tail,
        "units_count": rr.units, "exact": r.exact,
        "margin": rr.margin,
        "rules_ms": r2(rules_ms),
        "has_counter_relic": !counters.is_empty(), "counter_relics": counters,
        "screen": screen(st, &a_moves, &b_moves),
        "screen_without_counter_relics": ablation,
        "tc2": {
            "glob": frame.xg.iter().map(|&x| r2(f64::from(x))).collect::<Vec<_>>(),
            "g": tac_row(frame, greedy),
            "p": tac_row(frame, pick),
        },
        "tc3": {
            "pareto": if ga == RunAction::EndTurn || g.is_some() {
                if pa == RunAction::EndTurn || p.is_some() { pareto(st, g, p) } else { Value::Null }
            } else { Value::Null },
            "synergy_g": synergy(st, g), "synergy_p": synergy(st, p),
            "dominated_g": dominated_by(st, g), "dominated_p": dominated_by(st, p),
            "overblock_g": overblock(st, g), "overblock_p": overblock(st, p),
        },
    })
}

fn append(path: &PathBuf, v: &Value) {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("output file");
    let mut s = v.to_string();
    s.push('\n');
    f.write_all(s.as_bytes()).expect("write");
}

fn play_run(seed: &str, idx: usize, args: &Args, model: &Model, carry: &mut ObsState) -> Value {
    let t0 = Instant::now();
    let cfg = RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    };
    let (mut host, mut rm) =
        match Host::new_run_as(carry.clone(), &cfg, args.game_mode, args.character) {
            Ok(x) => x,
            Err(e) => return json!({"seed": seed, "idx": idx, "err": e}),
        };
    let rule_cfg = rules::Cfg {
        lethal: false,
        draw_first: false,
        reorder: true,
        swap: true,
        next_lethal: false,
        budget_ms: args.budget_ms,
        ..rules::Cfg::default()
    };
    let mut header = [0i32; 64];
    let mut stepped = false;
    let mut steps = 0usize;
    let mut in_fight = false;
    let mut fights = 0usize;
    let mut room = String::new();
    let mut err: Option<String> = None;
    let (mut checks, mut combat_turns) = (0usize, 0usize);
    let mut last_turn = (usize::MAX, u16::MAX);
    let (mut fired, mut taken, mut same_first, mut no_pick, mut no_plan) = (0, 0, 0, 0, 0);
    let mut fired_swaps = 0usize;
    let mut stops: BTreeMap<String, usize> = BTreeMap::new();
    let mut rules_ms = 0.0;
    loop {
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe failed: {e}"));
                break;
            }
        };
        let n = f.frame.header.len().min(header.len());
        header[..n].copy_from_slice(&f.frame.header[..n]);
        if f.choices.is_empty() || header[4] != 0 {
            break;
        }
        let combat = f.kind == "Combat" && rm.combat.is_some();
        let fighting =
            rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        if fighting && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            room = if c.is_boss {
                "Boss"
            } else if c.is_elite {
                "Elite"
            } else {
                "Monster"
            }
            .to_string();
            fights += 1;
        }
        in_fight = fighting;
        let nc = f.choices.len();
        let mut probs: Vec<f64> = Vec::new();
        let greedy = if nc > 1 {
            match model.eval(&f.frame) {
                Ok(o) => {
                    probs = o.probs();
                    o.argmax()
                }
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            0
        };
        let mut act = greedy;
        let fight_turn = combat
            && rm
                .combat
                .as_ref()
                .is_some_and(|c| c.pending_choice.is_none())
            && f.choices
                .iter()
                .all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))));
        if fight_turn {
            let t = rm.combat.as_ref().expect("fight").turn_number();
            if (fights, t) != last_turn {
                last_turn = (fights, t);
                combat_turns += 1;
            }
        }
        if fight_turn && nc > 1 {
            checks += 1;
            let ts = Instant::now();
            let got = sts2_alphadefect::backend::rules_pick(model, &host, &rm, greedy, &rule_cfg);
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            rules_ms += ms;
            match got {
                None => no_plan += 1,
                Some((pick, r)) => {
                    if let Some(rr) = &r.reorder {
                        if rr.fired {
                            fired += 1;
                            fired_swaps += usize::from(rr.swap.is_some());
                            match pick {
                                None => no_pick += 1,
                                Some(p) if p == greedy => same_first += 1,
                                Some(p) => {
                                    taken += 1;
                                    let rec = record(
                                        args, seed, &header, &room, fights, steps, &rm, &host,
                                        &f.frame, &probs, greedy, p, &r, rr, ms,
                                    );
                                    append(&args.out, &rec);
                                    act = p;
                                }
                            }
                        } else if let Some(k) = &rr.stop {
                            let k: String = k
                                .split(':')
                                .next()
                                .unwrap_or("")
                                .chars()
                                .take(60)
                                .collect();
                            *stops.entry(k).or_default() += 1;
                        }
                    } else {
                        *stops.entry("no units".into()).or_default() += 1;
                    }
                }
            }
        }
        if let Err(e) = host.step(&mut rm, act) {
            err = Some(format!("step failed: {e}"));
            break;
        }
        stepped = true;
        steps += 1;
        if steps >= 6000 {
            err = Some("step cap".into());
            break;
        }
        if t0.elapsed().as_secs_f64() > args.max_run_secs {
            err = Some("time cap".into());
            break;
        }
    }
    *carry = host.obs_state().clone();
    let stuck = err.is_some() || header[15] != 0;
    let win = err.is_none() && header[5] != 0 && header[15] == 0;
    json!({
        "tag": args.tag,
        "char": format!("{:?}", args.character),
        "mode": args.game_mode.as_str(),
        "seed": seed, "idx": idx,
        "win": i32::from(win), "stuck": i32::from(stuck), "err": err,
        "floor": header[7], "act": header[6], "steps": steps, "fights": fights,
        "combat_turns": combat_turns,
        "rs_checks": checks, "rs_no_plan": no_plan,
        "fired": fired, "fired_swaps": fired_swaps, "taken": taken,
        "fired_same_first": same_first, "fired_no_pick": no_pick,
        "stops": stops,
        "tactical_calc": model.tactical().ver,
        "rules_s": r2(rules_ms / 1000.0),
        "s": r2(t0.elapsed().as_secs_f64()),
    })
}

fn main() {
    let args = parse_args();
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let v: Value = serde_json::from_str(&raw).expect("seed json");
    let seeds: Vec<String> = v
        .get("seeds")
        .unwrap_or(&v)
        .as_array()
        .expect("a seeds array")
        .iter()
        .map(|s| s.as_str().expect("seed string").to_string())
        .collect();
    let model = Model::open(&args.infer, std::path::Path::new("")).unwrap_or_else(|e| {
        eprintln!("model: {e}");
        std::process::exit(2)
    });
    eprintln!(
        "tactical block version {} (stated: {}), obs format {}",
        model.tactical().ver,
        model.tactical().stated,
        model.obs_format().ver
    );
    // A restarted worker resumes: the seeds its runs file already holds are done.
    let done: Vec<String> = std::fs::read_to_string(&args.runs)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["tag"] == json!(args.tag) && v["mode"] == json!(args.game_mode.as_str()))
        .filter_map(|v| v["seed"].as_str().map(str::to_string))
        .collect();
    let mut carry = ObsState::default();
    carry.set_format(model.obs_format().ver);
    carry.set_tactical(model.tactical().ver);
    let end = (args.start + args.count).min(seeds.len());
    for idx in args.start..end {
        let seed = &seeds[idx];
        if done.contains(seed) {
            continue;
        }
        let rec = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            play_run(seed, idx, &args, &model, &mut carry)
        }))
        .unwrap_or_else(|_| json!({"tag": args.tag, "seed": seed, "idx": idx, "err": "panic"}));
        eprintln!(
            "{} {} {idx} {seed}: win {} floor {} {}s checks {} fired {} taken {} err {}",
            args.tag,
            args.game_mode.as_str(),
            rec["win"],
            rec["floor"],
            rec["s"],
            rec["rs_checks"],
            rec["fired"],
            rec["taken"],
            rec["err"]
        );
        append(&args.runs, &rec);
    }
}
