//! How big a fight turn's deterministic search space is: from each player
//! turn's start on greedy runs, every action sequence is walked until the
//! turn ends or something the player cannot foresee happens.
//!
//! The root is the fight state seen through `blindfold::belief_root`, so a
//! draw from the unknown part of the pile (and every other random roll)
//! consumes an RNG stream: a step whose `rng_fingerprint` moves is a chance
//! point, and the walk stops there. Equal states (`tt_hash_v2`: it keys the
//! potion belt and the player's powers as the game holds them, which
//! `state_hash` does not) are merged.
//!
//! Per turn: distinct states, edges, the action sequences they stand for,
//! the leaves by kind (end turn, chance after a draw, other chance, fight
//! won/lost), the deepest deterministic segment, and whether the node cap
//! cut the walk. Once with potions, once without.
//!
//! ```text
//! cargo +1.99.1 run --release --example turn_space -- --seeds W1.json \
//!     --start 0 --count 100 --shard 0/1 --infer remote:SOCK --out ts.jsonl
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::hdr;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::potion_order::{Phase, PotionRules};
use sts2_core::run_manager::Phase as RunPhase;
use sts2_core::{Action, CombatPhase, CombatState, StepResult};

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    out: PathBuf,
    cap: usize,
    stride: usize,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        out: PathBuf::from("turn_space.jsonl"),
        cap: 200_000,
        stride: 1,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let x = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--seeds" => a.seeds = x.into(),
            "--start" => a.start = x.parse().expect("start"),
            "--count" => a.count = x.parse().expect("count"),
            "--shard" => {
                let (k, n) = x.split_once('/').expect("K/N");
                a.shard = (k.parse().expect("K"), n.parse().expect("N"));
            }
            "--model" => a.model = x.into(),
            "--infer" => a.infer = x,
            "--out" => a.out = x.into(),
            "--cap" => a.cap = x.parse().expect("cap"),
            "--stride" => a.stride = x.parse().expect("stride"),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

#[derive(Default)]
struct Walk {
    /// (state, phase) key -> action sequences from it to a leaf
    memo: BTreeMap<u64, f64>,
    /// distinct states that can end the turn, with their outcome features
    end_states: BTreeMap<u64, Vec<i32>>,
    /// the states right after a chance point, with their features (a kept
    /// walk's line may stop there: it still covers what it beats)
    chance_states: BTreeMap<u64, Vec<i32>>,
    /// end state -> its group key for the dominance front (`group_key`)
    end_groups: BTreeMap<u64, u64>,
    /// chance leaves by (state before, what was played): the group key and
    /// features of the state before, for the chance-leaf front
    chance_pre: BTreeMap<(u64, u64), (u64, Vec<i32>)>,
    /// some line wins the fight this turn
    won: bool,
    /// `potion_order` pruning (None: every potion action anywhere)
    rules: Option<PotionRules>,
    free_cap: Option<u8>,
    /// `choice_order`: one pick per outcome on selection screens
    choice: bool,
    edges: usize,
    leaves: BTreeMap<&'static str, usize>,
    max_depth: usize,
    capped: bool,
    cap: usize,
    potions: bool,
}

fn is_potion(a: &Action) -> bool {
    sts2_alphadefect::potion_order::is_potion_action(a)
}

/// The parts of an end state the dominance front does not compare
/// numerically: the cards in each pile (as multisets, uids left out), the
/// orbs, the potions left. Only end states with equal keys are compared.
fn group_key(s: &CombatState) -> u64 {
    use std::hash::{Hash, Hasher};
    let pile = |uids: &[sts2_core::CardUid]| -> Vec<u64> {
        let mut v: Vec<u64> = uids
            .iter()
            .filter_map(|&u| sts2_core::card_by_uid(&s.cards, u).copied())
            .map(|mut c| {
                c.uid = sts2_core::CardUid::new(1).expect("uid");
                let mut h = std::collections::hash_map::DefaultHasher::new();
                c.hash(&mut h);
                h.finish()
            })
            .collect();
        v.sort_unstable();
        v
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    pile(&s.player.hand).hash(&mut h);
    pile(&s.player.draw).hash(&mut h);
    pile(&s.player.discard).hash(&mut h);
    pile(&s.player.exhaust).hash(&mut h);
    s.player.orbs.slots.as_slice().hash(&mut h);
    let mut pots: Vec<String> = s.player.potions.iter().map(|k| format!("{k:?}")).collect();
    pots.sort();
    pots.hash(&mut h);
    h.finish()
}

/// What `a` plays at `s`, uids left out (the same card, potion or pick from
/// two states is the same key).
fn action_key(s: &CombatState, a: &Action) -> u64 {
    use std::hash::{Hash, Hasher};
    let card_fp = |u: Option<&sts2_core::CardUid>| -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        if let Some(mut c) = u.and_then(|&u| sts2_core::card_by_uid(&s.cards, u).copied()) {
            c.uid = sts2_core::CardUid::new(1).expect("uid");
            c.hash(&mut h);
        }
        h.finish()
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match a {
        Action::PlayCard { hand_index, target } => {
            (
                0u8,
                card_fp(s.player.hand.get(usize::from(*hand_index))),
                *target,
            )
                .hash(&mut h);
        }
        Action::ResolveChoice { selection } => {
            let pc = s.pending_choice.as_ref();
            let picks: Vec<u64> = selection
                .iter()
                .map(|&i| {
                    card_fp(
                        pc.and_then(|p| p.options.get(usize::from(i)))
                            .and_then(|o| o.card_uid.as_ref()),
                    )
                })
                .collect();
            (1u8, picks).hash(&mut h);
        }
        _ => match sts2_alphadefect::potion_order::potion_of(s, a) {
            Some(k) => (
                2u8,
                format!("{k:?}"),
                format!("{a:?}").contains("target: Some"),
            )
                .hash(&mut h),
            None => (3u8, format!("{a:?}")).hash(&mut h),
        },
    }
    h.finish()
}

/// Front of `items` (group, features): the items no other item of the same
/// group dominates.
fn front_of<'a>(items: impl Iterator<Item = (u64, &'a Vec<i32>)>) -> usize {
    let mut groups: BTreeMap<u64, Vec<&Vec<i32>>> = BTreeMap::new();
    for (g, f) in items {
        groups.entry(g).or_default().push(f);
    }
    let mut n = 0usize;
    for g in groups.values() {
        if g.len() > 5000 {
            n += g.len();
            continue;
        }
        n += g
            .iter()
            .enumerate()
            .filter(|(i, f)| {
                !g.iter().enumerate().any(|(j, o)| {
                    j != *i && o.iter().zip(f.iter()).all(|(a, b)| a >= b) && (o != *f || j < *i)
                })
            })
            .count();
    }
    n
}

/// The end states no other end state of the same group dominates (at least
/// as good in every feature, better in one), and the leaves left to value:
/// that front plus the distinct chance-point states.
fn front(w: &Walk) -> Value {
    let mut groups: BTreeMap<u64, Vec<&Vec<i32>>> = BTreeMap::new();
    for (h, f) in &w.end_states {
        groups.entry(w.end_groups[h]).or_default().push(f);
    }
    let mut front = 0usize;
    let mut largest = 0usize;
    for g in groups.values() {
        largest = largest.max(g.len());
        if g.len() > 5000 {
            front += g.len();
            continue;
        }
        front += g
            .iter()
            .enumerate()
            .filter(|(i, f)| {
                !g.iter().enumerate().any(|(j, o)| {
                    j != *i && o.iter().zip(f.iter()).all(|(a, b)| a >= b) && (o != *f || j < *i)
                })
            })
            .count();
    }
    // Chance leaves: per (what was played), the states before it that no
    // other state before the same play dominates.
    let chance_front = front_of(w.chance_pre.iter().map(|((_, ak), (g, f))| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (g, ak).hash(&mut h);
        (h.finish(), f)
    }));
    json!({"end": w.end_states.len(), "groups": groups.len(), "largest_group": largest,
           "front": front, "chance": w.chance_states.len(), "chance_leaves": w.chance_pre.len(),
           "chance_front": chance_front, "won": w.won,
           "to_value": front + w.chance_states.len(), "to_value_front": front + chance_front})
}

/// What a turn's end state is worth, each component "higher is better", for
/// the dominance check (an end state the pruning drops is covered when a kept
/// one is at least as good in every component).
fn features(s: &CombatState) -> Vec<i32> {
    use sts2_core::PowerKind as P;
    let enemy = |k: Option<P>| -> i32 {
        s.enemy_uids
            .iter()
            .filter_map(|&u| sts2_core::creature_by_id(&s.creatures, u.0))
            .filter(|c| c.current_hp > 0)
            .map(|c| match k {
                None => c.current_hp,
                Some(k) => c
                    .powers
                    .iter()
                    .filter_map(|&p| {
                        s.powers
                            .get_by_id(p.0)
                            .filter(|p| p.kind == k)
                            .map(|p| p.amount)
                    })
                    .sum(),
            })
            .sum()
    };
    let alive = s
        .enemy_uids
        .iter()
        .filter_map(|&u| sts2_core::creature_by_id(&s.creatures, u.0))
        .filter(|c| c.current_hp > 0)
        .count() as i32;
    let enemy_block: i32 = s
        .enemy_uids
        .iter()
        .filter_map(|&u| sts2_core::creature_by_id(&s.creatures, u.0))
        .filter(|c| c.current_hp > 0)
        .map(|c| c.block)
        .sum();
    let mut v = vec![
        -enemy(None),
        -alive,
        -enemy(Some(P::Strength)),
        -enemy_block,
    ];
    for k in [
        P::Vulnerable,
        P::Weak,
        P::Poison,
        P::Doom,
        P::Demise,
        P::Shrink,
    ] {
        v.push(enemy(Some(k)));
    }
    v.extend([
        s.player.current_hp,
        s.player.block,
        s.player.potions.len() as i32,
        i32::from(s.player.stars),
        i32::from(s.player.orbs.capacity),
    ]);
    for k in [
        P::Strength,
        P::Dexterity,
        P::Focus,
        P::Plating,
        P::Thorns,
        P::Regen,
        P::Intangible,
        P::Buffer,
        P::Ritual,
        P::Metallicize,
    ] {
        v.push(s.player_power_amount(k));
    }
    v
}

impl Walk {
    /// The action sequences from `s` (depth `d`) to a leaf; every distinct
    /// state walked once.
    fn walk(&mut self, s: &CombatState, d: usize, ph: Phase) -> f64 {
        let sh = sts2_core::tt_hash_v2(s);
        let key = if self.rules.is_some() {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (sh, ph).hash(&mut h);
            h.finish()
        } else {
            sh
        };
        if let Some(&n) = self.memo.get(&key) {
            return n;
        }
        if self.memo.len() >= self.cap {
            self.capped = true;
            return 0.0;
        }
        self.memo.insert(key, 0.0);
        self.max_depth = self.max_depth.max(d);
        let fp = sts2_mcts::values::rng_fingerprint(s);
        let draw0 = s.player.draw.len();
        let mut total = 0.0;
        for a in sts2_core::legal_actions(s) {
            if !self.potions && is_potion(&a) {
                continue;
            }
            if self.choice && !sts2_alphadefect::choice_order::allowed(s, &a) {
                continue;
            }
            let next = match &self.rules {
                Some(r) => match ph.step(r, s, &a, self.free_cap) {
                    Some(n) => n,
                    None => continue,
                },
                None => ph,
            };
            self.edges += 1;
            if a == Action::EndTurn {
                self.end_states.entry(sh).or_insert_with(|| features(s));
                self.end_groups.entry(sh).or_insert_with(|| group_key(s));
                *self.leaves.entry("end_turn").or_default() += 1;
                total += 1.0;
                continue;
            }
            let mut c = s.clone();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sts2_core::apply(&mut c, a.clone())
            }));
            let Ok(r) = r else {
                *self.leaves.entry("panic").or_default() += 1;
                continue;
            };
            let kind = match r {
                StepResult::CombatWon => Some("won"),
                StepResult::CombatLost => Some("lost"),
                StepResult::Advanced | StepResult::PendingChoice => None,
                _ => {
                    *self.leaves.entry("rejected").or_default() += 1;
                    self.edges -= 1;
                    continue;
                }
            };
            let kind = kind.or_else(|| {
                (sts2_mcts::values::rng_fingerprint(&c) != fp).then(|| {
                    if c.player.draw.len() < draw0 {
                        "chance_draw"
                    } else {
                        "chance_other"
                    }
                })
            });
            // The enemy's turn started inside the step (an auto end): a leaf too.
            let kind = kind.or_else(|| {
                (c.phase != CombatPhase::PlayerPlayPhase && c.pending_choice.is_none())
                    .then_some("turn_over")
            });
            if let Some(k) = kind {
                if k == "won" {
                    self.won = true;
                } else if k.starts_with("chance") && (self.rules.is_some() || self.choice) {
                    self.chance_states
                        .entry(sts2_core::tt_hash_v2(&c))
                        .or_insert_with(|| features(&c));
                    self.chance_pre
                        .entry((sh, action_key(s, &a)))
                        .or_insert_with(|| (group_key(s), features(s)));
                }
                *self.leaves.entry(k).or_default() += 1;
                total += 1.0;
                continue;
            }
            total += self.walk(&c, d + 1, next);
        }
        self.memo.insert(key, total);
        total
    }
}

/// How to treat potions in a walk.
#[derive(Clone, Copy)]
enum Mode {
    None,
    NoneChoice,
    RulesChoice,
    RulesChoiceCap1,
    All,
    Rules,
    RulesCap1,
}

fn measure(st: &CombatState, mode: Mode, cap: usize, seed: u64) -> (Value, Walk) {
    let mut root = st.clone();
    sts2_core::blindfold::belief_root(&mut root, seed);
    let rules = matches!(
        mode,
        Mode::Rules | Mode::RulesCap1 | Mode::RulesChoice | Mode::RulesChoiceCap1
    )
    .then(|| PotionRules::for_state(&root));
    let mut w = Walk {
        cap,
        potions: !matches!(mode, Mode::None | Mode::NoneChoice),
        free_cap: matches!(mode, Mode::RulesCap1 | Mode::RulesChoiceCap1).then_some(1),
        choice: matches!(
            mode,
            Mode::NoneChoice | Mode::RulesChoice | Mode::RulesChoiceCap1
        ),
        rules,
        ..Walk::default()
    };
    let t = Instant::now();
    let paths = w.walk(&root, 0, Phase::default());
    let v = json!({
        "states": w.memo.len(), "edges": w.edges, "paths": paths, "end_states": w.end_states.len(),
        "leaves": w.leaves, "max_depth": w.max_depth, "capped": w.capped,
        "ms": (t.elapsed().as_secs_f64() * 1e4).round() / 10.0,
        "demoted": w.rules.as_ref().map(|r| r.reasons.clone()),
    });
    (v, w)
}

/// The end states of `full` that `kept` lacks, and how many of a sample of
/// them no kept end state covers (at least as good in every feature).
fn loss(full: &Walk, kept: &Walk, sample: usize) -> Value {
    let lost: Vec<&Vec<i32>> = full
        .end_states
        .iter()
        .filter(|(h, _)| !kept.end_states.contains_key(h))
        .map(|(_, f)| f)
        .collect();
    let step = (lost.len() / sample.max(1)).max(1);
    let checked: Vec<&&Vec<i32>> = lost.iter().step_by(step).take(sample).collect();
    let covers = |f: &Vec<i32>, pool: &BTreeMap<u64, Vec<i32>>| {
        pool.values()
            .any(|k| k.iter().zip(f.iter()).all(|(a, b)| a >= b))
    };
    // A kept line that wins the fight covers every end state.
    let by_end = checked
        .iter()
        .filter(|f| !kept.won && !covers(f, &kept.end_states))
        .count();
    let uncovered = checked
        .iter()
        .filter(|f| !kept.won && !covers(f, &kept.end_states) && !covers(f, &kept.chance_states))
        .count();
    json!({"full_end": full.end_states.len(), "lost": lost.len(), "checked": checked.len(),
           "uncovered_by_end": by_end, "uncovered": uncovered, "kept_won": kept.won})
}

#[allow(clippy::too_many_lines)]
fn play(
    seed: &str,
    idx: usize,
    args: &Args,
    model: &Model,
    out: &mut impl std::io::Write,
) -> Value {
    let (mut host, mut rm) = match Host::new_run(&RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }) {
        Ok(x) => x,
        Err(e) => return json!({"seed": seed, "idx": idx, "err": e}),
    };
    let t0 = Instant::now();
    let mut stepped = false;
    let mut header = [0i32; 64];
    let mut err: Option<String> = None;
    let mut last: Option<(i32, u16)> = None;
    let mut room = String::new();
    let mut in_fight = false;
    let mut turns = 0usize;
    let mut measured = 0usize;
    loop {
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe: {e}"));
                break;
            }
        };
        let n = f.frame.header.len().min(header.len());
        header[..n].copy_from_slice(&f.frame.header[..n]);
        if f.choices.is_empty() || header[hdr::DONE] != 0 {
            break;
        }
        let fighting =
            rm.phase() == RunPhase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        if fighting && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            room = if c.is_boss {
                "Boss"
            } else if c.is_elite {
                "Elite"
            } else {
                "Monster"
            }
            .into();
        }
        in_fight = fighting;
        if let Some(c) = rm.combat.as_ref().filter(|c| {
            fighting && c.pending_choice.is_none() && c.phase == CombatPhase::PlayerPlayPhase
        }) {
            let key = (header[hdr::FLOOR], c.turn_number());
            if last != Some(key) {
                last = Some(key);
                turns += 1;
                if turns.is_multiple_of(args.stride.max(1)) {
                    measured += 1;
                    let s = u64::from(sts2_alphadefect::ad_search::decision_seed(seed, turns));
                    let (without, nw) = measure(c, Mode::None, args.cap, s);
                    let (without_c, nwc) = measure(c, Mode::NoneChoice, args.cap, s);
                    let loss_none_choice =
                        (!nw.capped && !nwc.capped && nw.end_states.len() <= 50_000)
                            .then(|| loss(&nw, &nwc, 200));
                    let has_potion = !c.player.potions.is_empty();
                    let (with, full) = measure(c, Mode::All, args.cap, s);
                    let (rules, rw) = measure(c, Mode::Rules, args.cap, s);
                    let (rules1, rw1) = measure(c, Mode::RulesCap1, args.cap, s);
                    let comparable =
                        has_potion && !full.capped && !rw.capped && full.end_states.len() <= 50_000;
                    let loss_rules = comparable.then(|| loss(&full, &rw, 200));
                    let loss_rules1 = (comparable && !rw1.capped).then(|| loss(&full, &rw1, 200));
                    let (rules_c, rwc) = measure(c, Mode::RulesChoice, args.cap, s);
                    let (rules_c1, rwc1) = measure(c, Mode::RulesChoiceCap1, args.cap, s);
                    let loss_rules_choice =
                        (comparable && !rwc.capped).then(|| loss(&full, &rwc, 200));
                    let loss_rules_choice1 =
                        (comparable && !rwc1.capped).then(|| loss(&full, &rwc1, 200));
                    let rec = json!({
                        "seed": seed, "idx": idx, "room": room, "act": header[hdr::ACT], "floor": header[hdr::FLOOR],
                        "turn": c.turn_number(), "hand": c.player.hand.len(), "energy": c.player.energy,
                        "draw_pile": c.player.draw.len(), "deck": c.player.draw.len() + c.player.hand.len() + c.player.discard.len() + c.player.exhaust.len(),
                        "potions": c.player.potions.len(), "enemies": c.enemy_uids.len(),
                        "with_potions": with, "no_potions": without, "rules": rules, "rules_cap1": rules1,
                        "potion_kinds": c.player.potions.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>(),
                        "loss_rules": loss_rules, "loss_rules_cap1": loss_rules1,
                        "no_potions_choice": without_c, "rules_choice": rules_c, "rules_choice_cap1": rules_c1,
                        "front_none_choice": (!nwc.capped).then(|| front(&nwc)),
                        "front_rules_choice": (has_potion && !rwc.capped).then(|| front(&rwc)),
                        "loss_none_choice": loss_none_choice, "loss_rules_choice": loss_rules_choice,
                        "loss_rules_choice_cap1": loss_rules_choice1,
                    });
                    writeln!(out, "{rec}").expect("write");
                }
            }
        }
        let i = if f.choices.len() > 1 {
            match model.eval(&f.frame) {
                Ok(o) => o.argmax(),
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            0
        };
        if host.step(&mut rm, i).is_err() {
            err = Some("step".into());
            break;
        }
        stepped = true;
    }
    json!({
        "seed": seed, "idx": idx, "run": true, "win": i32::from(header[hdr::VICTORY] != 0),
        "floor": header[hdr::FLOOR], "turns": turns, "measured": measured, "err": err,
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    })
}

fn main() {
    let args = parse();
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let v: Value = serde_json::from_str(&raw).expect("seed json");
    let seeds: Vec<String> = v["seeds"]
        .as_array()
        .expect("seeds")
        .iter()
        .map(|s| s.as_str().expect("seed").to_string())
        .collect();
    let model = Model::open(&args.infer, &args.model).unwrap_or_else(|e| {
        eprintln!("turn_space: model: {e}");
        std::process::exit(2)
    });
    let done: BTreeSet<String> = std::fs::read_to_string(&args.out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["run"] == true)
        .filter_map(|r| r["seed"].as_str().map(str::to_string))
        .collect();
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .expect("out");
    let end = (args.start + args.count).min(seeds.len());
    for (idx, seed) in seeds.iter().enumerate().take(end).skip(args.start) {
        if idx % args.shard.1 != args.shard.0 || done.contains(seed) {
            continue;
        }
        let mut buf: Vec<u8> = Vec::new();
        let rec = play(seed, idx, &args, &model, &mut buf);
        out.write_all(&buf).expect("write");
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {seed}: measured {} turns in {}s err {}",
            rec["measured"], rec["s"], rec["err"]
        );
    }
}
