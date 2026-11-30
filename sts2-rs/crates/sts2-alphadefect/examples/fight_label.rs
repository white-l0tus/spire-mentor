//! Fight-outcome labels for the fight value net (`experiments/advisor/
//! plan_fight_nnue.md`, N1).
//!
//! The policy is the A/B baseline, v36500 greedy + all rules
//! ([`sts2_alphadefect::policy::pick`]). It plays whole runs. At the first
//! decision of every fight:
//!
//! - **real worlds:** the fight is played to its end `--worlds` times, each
//!   in a reseeded world (AD search's [`ad_world::reseed`]: the hidden
//!   streams redrawn, the public state kept);
//! - **swapped fights:** `--swaps` other encounters are built on the same
//!   run state (deck, relics, potions, HP) and each is played `--swap-worlds`
//!   times. The tier is drawn by `--tier-w` (weak, normal, event, elite,
//!   boss), the encounter uniformly within it, from this act's table or, with
//!   probability `--next-act`, the next act's;
//! - the real fight itself, as the run plays it, is one more trajectory.
//!
//! A trajectory's outcome is read after the fight is settled (the run left
//! the combat phase), so the HP includes the end-of-fight heals (불타는 피
//! and the like): `won`, `died`, `hp_end`, `mhp_end`, potions drunk, turns.
//! Its fight decisions with more than one candidate are kept with
//! probability `--keep` (always the first), each with the AD frame (base64),
//! the model's value and combat head, and the potions drunk and turn so far.
//!
//! One JSON line per trajectory (`states` holds the kept decisions), and one
//! per run (`"run": true`).
//!
//! ```text
//! cargo +1.99.1 run --release --example fight_label -- --seeds W1.json \
//!     --start 0 --count 10 --shard 0/1 --infer remote:SOCK --out fl.jsonl
//! ```

use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use fool_alphadefect_adapter::obs::{base64, Globals};
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_alphadefect::ad_search::hdr;
use sts2_alphadefect::ad_world::reseed;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::policy;
use sts2_content::encounters::{EncounterDef, EncounterTier};
use sts2_core::events::{BattlewornDummySetting, EventCombatRequest, EventEncounter, EventId};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::run_rng_set::splitmix64;
use sts2_core::runstate::RoomType;

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    model: PathBuf,
    infer: String,
    out: PathBuf,
    worlds: usize,
    swaps: usize,
    swap_worlds: usize,
    keep: f64,
    cap: usize,
    next_act: f64,
    /// Weak, normal, event, elite, boss.
    tier_w: [f64; 5],
    real: bool,
}

fn parse() -> Args {
    let mut a = Args {
        seeds: PathBuf::from("W1.json"),
        start: 0,
        count: 1,
        shard: (0, 1),
        model: PathBuf::from("fool_v36500.onnx"),
        infer: "tract".into(),
        out: PathBuf::from("fight_label.jsonl"),
        worlds: 3,
        swaps: 1,
        swap_worlds: 4,
        keep: 0.25,
        cap: 600,
        next_act: 0.25,
        tier_w: [2.0, 6.0, 3.0, 32.0, 57.0],
        real: true,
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
            "--worlds" => a.worlds = x.parse().expect("worlds"),
            "--swaps" => a.swaps = x.parse().expect("swaps"),
            "--swap-worlds" => a.swap_worlds = x.parse().expect("swap-worlds"),
            "--keep" => a.keep = x.parse().expect("keep"),
            "--cap" => a.cap = x.parse().expect("cap"),
            "--next-act" => a.next_act = x.parse().expect("next-act"),
            "--tier-w" => {
                let w: Vec<f64> = x.split(',').map(|s| s.parse().expect("tier-w")).collect();
                a.tier_w = w.try_into().expect("tier-w: five weights");
            }
            "--no-real" => {
                a.real = false;
                i += 1;
                continue;
            }
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    a
}

/// A small deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = splitmix64(self.0);
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const TIERS: [&str; 5] = ["weak", "normal", "event", "elite", "boss"];

/// The fight to play: an encounter by id, or an event fight.
#[derive(Clone, Copy)]
enum Swap {
    Enc(&'static EncounterDef),
    Event(EventEncounter),
}

impl Swap {
    fn id(&self) -> String {
        match self {
            Swap::Enc(e) => e.id.to_string(),
            Swap::Event(e) => format!("event:{e:?}"),
        }
    }
}

const EVENTS: [EventEncounter; 7] = [
    EventEncounter::BattlewornDummy(BattlewornDummySetting::Setting1),
    EventEncounter::BattlewornDummy(BattlewornDummySetting::Setting2),
    EventEncounter::BattlewornDummy(BattlewornDummySetting::Setting3),
    EventEncounter::MysteriousKnight,
    EventEncounter::FakeMerchant,
    EventEncounter::DenseVegetation,
    EventEncounter::PunchOff,
];

fn table(rm: &RunManager, act: u8) -> &'static [EncounterDef] {
    use sts2_content::encounters as e;
    match act {
        1 => e::act1_encounters(rm.run_state.act1),
        2 => e::act2_hive::ACT2_ENCOUNTERS,
        _ => e::act3_glory::ACT3_ENCOUNTERS,
    }
}

fn tier_of(t: EncounterTier) -> usize {
    match t {
        EncounterTier::Weak => 0,
        EncounterTier::Normal => 1,
        EncounterTier::Elite => 3,
        EncounterTier::Boss => 4,
        _ => 1,
    }
}

/// Draw a swapped fight: the tier by weight, the encounter uniformly in it.
fn draw_swap(rm: &RunManager, rng: &mut Rng, args: &Args) -> (Swap, usize, u8) {
    let act = rm.run_state.act_index.clamp(1, 3);
    let act = if act < 3 && rng.unit() < args.next_act {
        act + 1
    } else {
        act
    };
    let tot: f64 = args.tier_w.iter().sum();
    let mut x = rng.unit() * tot;
    let mut tier = 4;
    for (i, w) in args.tier_w.iter().enumerate() {
        if x < *w {
            tier = i;
            break;
        }
        x -= w;
    }
    if tier == 2 {
        return (Swap::Event(EVENTS[rng.below(EVENTS.len())]), 2, act);
    }
    let pool: Vec<&'static EncounterDef> = table(rm, act)
        .iter()
        .filter(|e| tier_of(e.tier) == tier)
        .collect();
    if pool.is_empty() {
        let all = table(rm, act);
        let e = &all[rng.below(all.len())];
        return (Swap::Enc(e), tier_of(e.tier), act);
    }
    (Swap::Enc(pool[rng.below(pool.len())]), tier, act)
}

/// The run at the swapped fight's start: `rm`'s run state (the real fight's
/// entry), the combat rebuilt as `sw`.
fn build_swap(rm: &RunManager, sw: Swap) -> Option<RunManager> {
    let mut r = rm.clone();
    r.combat = None;
    let (combat, room) = match sw {
        Swap::Enc(e) => {
            let room = match e.tier {
                EncounterTier::Elite => RoomType::Elite,
                EncounterTier::Boss => RoomType::Boss,
                _ => RoomType::Monster,
            };
            r.run_state.event_combat = None;
            let c = sts2_content::run_callbacks::enter_combat_for_encounter(
                &mut r.run_state,
                e.id,
                room,
            )?;
            (c, room)
        }
        Swap::Event(ev) => {
            let parent = match ev {
                EventEncounter::BattlewornDummy(_) => EventId::BattlewornDummy,
                EventEncounter::MysteriousKnight => EventId::TheLanternKey,
                EventEncounter::FakeMerchant => EventId::FakeMerchant,
                EventEncounter::DenseVegetation => EventId::DenseVegetation,
                EventEncounter::PunchOff => EventId::PunchOff,
            };
            let req = EventCombatRequest::no_resume(ev, parent, Vec::new());
            r.run_state.event_combat = Some(req.clone());
            let c = sts2_content::run_bridge::build_event_combat(&mut r.run_state, &req);
            (c, RoomType::Monster)
        }
    };
    if combat.is_over {
        return None;
    }
    r.debug_set_room_type(room);
    r.debug_enter_combat(combat, room);
    Some(r)
}

fn fighting(rm: &RunManager) -> bool {
    rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over)
}

/// One kept decision.
struct State {
    t: usize,
    hp: i32,
    pots: u32,
    turn: u16,
    v: f32,
    aux: [f32; 2],
    frame: String,
}

impl State {
    fn json(&self) -> Value {
        json!({"t": self.t, "hp": self.hp, "pots": self.pots, "turn": self.turn,
               "v": self.v, "a0": self.aux[0], "a1": self.aux[1], "frame": self.frame})
    }
}

/// Records decisions and counts potions and turns along one trajectory.
struct Rec {
    key: u64,
    keep: f64,
    states: Vec<State>,
    t: usize,
    pots: u32,
    turn: u16,
    mhp0: i32,
    hp0: i32,
    /// The fight's HP at the last decision and when it ended (before settling).
    hp_last: i32,
}

impl Rec {
    fn new(key: u64, keep: f64, rm: &RunManager) -> Self {
        let c = rm.combat.as_ref();
        Self {
            key,
            keep,
            states: Vec::new(),
            t: 0,
            pots: 0,
            turn: 0,
            mhp0: c.map_or(0, |c| c.player.max_hp),
            hp0: c.map_or(0, |c| c.player.current_hp),
            hp_last: c.map_or(0, |c| c.player.current_hp),
        }
    }

    fn note(&mut self, rm: &RunManager, host: &Host, f: &fool_alphadefect_adapter::host::HostFrame, p: &policy::Picked) {
        let c = rm.combat.as_ref().expect("fight");
        self.turn = c.turn_number();
        self.hp_last = c.player.current_hp;
        if f.choices.len() > 1 {
            let u = (splitmix64(self.key ^ (self.t as u64).wrapping_mul(0x9E37_79B9)) >> 11) as f64
                / (1u64 << 53) as f64;
            if self.states.is_empty() || u < self.keep {
                let o = p.out.as_ref();
                self.states.push(State {
                    t: self.t,
                    hp: c.player.current_hp,
                    pots: self.pots,
                    turn: self.turn,
                    v: o.map_or(0.0, |o| o.value),
                    aux: o.map_or([0.0; 2], |o| o.aux),
                    frame: base64(&f.frame.serialize()),
                });
            }
        }
        if matches!(host.actions().get(p.act), Some(RunAction::DrinkPotion { .. })) {
            self.pots += 1;
        }
        self.t += 1;
    }

    /// The outcome once the run left the fight.
    fn finish(self, rm: &RunManager, err: Option<String>, meta: Value) -> Value {
        let rs = &rm.run_state;
        let died = err.is_none() && (rs.current_hp <= 0 || (rs.is_over && !rs.player_won));
        let mut v = meta;
        v["won"] = json!(err.is_none() && !died);
        v["died"] = json!(died);
        v["hp0"] = json!(self.hp0);
        v["mhp0"] = json!(self.mhp0);
        v["hp_end"] = json!(if died { 0 } else { rs.current_hp });
        v["hp_last"] = json!(self.hp_last);
        v["mhp_end"] = json!(rs.max_hp);
        v["pots"] = json!(self.pots);
        v["turns"] = json!(self.turn);
        v["steps"] = json!(self.t);
        v["err"] = json!(err);
        v["states"] = Value::Array(self.states.iter().map(State::json).collect());
        v
    }
}

/// Play one fight to its settlement on copies of `host` and `rm`.
fn playout(
    model: &Model,
    host: &Host,
    rm: RunManager,
    world: Option<u32>,
    stepped0: bool,
    key: u64,
    args: &Args,
    meta: Value,
) -> Value {
    let mut h = host.clone();
    let mut r = rm;
    if let Some(s) = world {
        reseed(&mut r, s);
    }
    let mut rec = Rec::new(key, args.keep, &r);
    let mut stepped = stepped0;
    let mut err = None;
    let mut settle = 0;
    loop {
        let f = match h.observe(&mut r, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe: {e}"));
                break;
            }
        };
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
            break;
        }
        if r.phase() != Phase::Combat {
            break;
        }
        let in_fight = fighting(&r);
        if !in_fight {
            // Over but not settled yet: step through.
            settle += 1;
            if settle > 8 {
                err = Some("settle".into());
                break;
            }
        }
        let p = match policy::pick(model, &h, &r, &f) {
            Ok(p) => p,
            Err(e) => {
                err = Some(format!("model: {e}"));
                break;
            }
        };
        if in_fight {
            rec.note(&r, &h, &f, &p);
        }
        if let Err(e) = h.step(&mut r, p.act) {
            err = Some(format!("step: {e}"));
            break;
        }
        stepped = true;
        if rec.t > args.cap {
            err = Some("cap".into());
            break;
        }
    }
    rec.finish(&r, err, meta)
}

fn tier_real(rm: &RunManager, enc: Option<&str>) -> usize {
    if rm.run_state.event_combat.is_some() {
        return 2;
    }
    let c = rm.combat.as_ref().expect("fight");
    if c.is_boss {
        4
    } else if c.is_elite {
        3
    } else {
        enc.and_then(sts2_content::encounters::find)
            .map_or(1, |e| tier_of(e.tier))
    }
}

#[allow(clippy::too_many_lines)]
fn play(seed: &str, idx: usize, args: &Args, model: &Model, out: &mut impl std::io::Write) -> Value {
    let t0 = Instant::now();
    let (mut host, mut rm) = match Host::new_run(&RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    }) {
        Ok(x) => x,
        Err(e) => return json!({"run": true, "seed": seed, "idx": idx, "err": e}),
    };
    let mut rng = Rng(splitmix64(0xF16E_7000 ^ idx as u64));
    let mut stepped = false;
    let mut in_fight = false;
    let mut fight = 0usize;
    let mut real: Option<(Rec, Value)> = None;
    let mut err = None;
    let (mut trajs, mut states, mut traj_err) = (0usize, 0usize, 0usize);
    let mut emit = |v: Value, out: &mut dyn std::io::Write| {
        trajs += 1;
        states += v["states"].as_array().map_or(0, Vec::len);
        traj_err += usize::from(!v["err"].is_null());
        writeln!(out, "{v}").expect("write");
    };
    let mut steps = 0usize;
    let mut header = [0i32; 34];
    loop {
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe: {e}"));
                break;
            }
        };
        header.copy_from_slice(&f.frame.header[..34]);
        let fight_now = fighting(&rm);
        if real.is_some() && rm.phase() != Phase::Combat {
            if let Some((rec, meta)) = real.take() {
                emit(rec.finish(&rm, None, meta), out);
            }
        }
        if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
            break;
        }
        if fight_now && !in_fight {
            fight += 1;
            let enc = sts2_wire::emit::run_manager::combat_encounter_id(&rm);
            let tier = tier_real(&rm, enc);
            let act = rm.run_state.act_index;
            let floor = f.frame.header[hdr::FLOOR];
            let base = json!({"idx": idx, "seed": seed, "fight": fight, "act": act, "floor": floor});
            let key0 = splitmix64((idx as u64) << 24 ^ (fight as u64) << 12);
            let g = Globals::save();
            for w in 0..args.worlds {
                g.restore();
                let mut meta = base.clone();
                meta["var"] = json!("world");
                meta["w"] = json!(w);
                meta["enc"] = json!(enc);
                meta["tier"] = json!(TIERS[tier]);
                meta["enc_act"] = json!(act);
                let ws = (key0 as u32).wrapping_add(w as u32);
                let v = playout(model, &host, rm.clone(), Some(ws), false, key0 ^ (w as u64 + 1) << 40, args, meta);
                emit(v, out);
            }
            for s in 0..args.swaps {
                let (sw, st, sa) = draw_swap(&rm, &mut rng, args);
                for w in 0..args.swap_worlds {
                    g.restore();
                    let mut meta = base.clone();
                    meta["var"] = json!("swap");
                    meta["s"] = json!(s);
                    meta["w"] = json!(w);
                    meta["enc"] = json!(sw.id());
                    meta["tier"] = json!(TIERS[st]);
                    meta["enc_act"] = json!(sa);
                    let Some(r) = build_swap(&rm, sw) else {
                        meta["err"] = json!("build");
                        meta["states"] = json!([]);
                        emit(meta, out);
                        break;
                    };
                    let ws = (key0 as u32).wrapping_add(1000 + 100 * s as u32 + w as u32);
                    let key = key0 ^ ((s as u64 + 1) << 32) ^ ((w as u64 + 1) << 40);
                    let v = playout(model, &host, r, Some(ws), true, key, args, meta);
                    emit(v, out);
                }
            }
            g.restore();
            if args.real {
                let mut meta = base.clone();
                meta["var"] = json!("real");
                meta["enc"] = json!(enc);
                meta["tier"] = json!(TIERS[tier]);
                meta["enc_act"] = json!(act);
                real = Some((Rec::new(key0 ^ 0xEA1, args.keep, &rm), meta));
            }
        }
        in_fight = fight_now;
        let p = match policy::pick(model, &host, &rm, &f) {
            Ok(p) => p,
            Err(e) => {
                err = Some(format!("model: {e}"));
                break;
            }
        };
        if fight_now {
            if let Some((rec, _)) = real.as_mut() {
                rec.note(&rm, &host, &f, &p);
            }
        }
        if let Err(e) = host.step(&mut rm, p.act) {
            err = Some(format!("step: {e}"));
            break;
        }
        stepped = true;
        steps += 1;
        if steps > 6000 {
            err = Some("step cap".into());
            break;
        }
    }
    if let Some((rec, meta)) = real.take() {
        emit(rec.finish(&rm, None, meta), out);
    }
    json!({"run": true, "seed": seed, "idx": idx, "err": err, "fights": fight, "trajs": trajs,
           "states": states, "traj_err": traj_err, "won": header[hdr::VICTORY] != 0 && err.is_none(),
           "floor": header[hdr::FLOOR], "secs": t0.elapsed().as_secs_f64()})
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
        eprintln!("fight_label: model: {e}");
        std::process::exit(2)
    });
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .expect("out");
    let end = (args.start + args.count).min(seeds.len());
    for (idx, seed) in seeds.iter().enumerate().take(end).skip(args.start) {
        if idx % args.shard.1 != args.shard.0 {
            continue;
        }
        let rec = play(seed, idx, &args, &model, &mut out);
        writeln!(out, "{rec}").expect("write");
        out.flush().expect("flush");
        eprintln!(
            "{idx} {seed}: fights {} trajs {} states {} traj_err {} {:.0}s",
            rec["fights"], rec["trajs"], rec["states"], rec["traj_err"], rec["secs"].as_f64().unwrap_or(0.0)
        );
    }
}
