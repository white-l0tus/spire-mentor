//! Leak tests of the out-of-combat reseed ([`reseed_ooc`]), the audit's
//! T0–T4 (`research_notes/fable_ooc_search_audit_20261208.md` §1.3). T3,
//! the truth-match rate, is a `run_eval` gauge, not a unit test.
//!
//! - T0: the exhaustive destructuring in
//!   `sts2_core::run_manager::RunManager::redeal_hidden_future` (a new field
//!   of `RunManager`, `RunState` or `RunRngSet` does not compile until it is
//!   classified); [`t0_every_hidden_stream_is_redrawn`] checks the
//!   classification's effect.
//! - T1: the reseed keeps what the player sees, at every decision of real
//!   runs.
//! - T2: twin runs (same public state, different hidden truth) get the same
//!   world: frame for frame over every candidate's 4-floor rollout, and the
//!   same run hash at the end.
//! - T4: different world seeds give different futures (the next fight, its
//!   first hand, what a `?` room turns into).
//!
//! The rollouts follow a policy that reads the public frame only (a hash of
//! it), as a model would: no model file is needed.

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::Frame;
use fool_alphadefect_adapter::{Host, RunConfig};
use sts2_core::hashing::run_hash;
use sts2_core::map::MapPointType;
use sts2_core::run_manager::{RunAction, RunManager};
use sts2_core::run_rng_set::{splitmix64, RunRngSet};
use sts2_core::DotNetRng as Rng;

use super::{reseed, reseed_ooc};
use crate::ad_search::hdr;

fn new_run(seed: &str) -> (Host, RunManager) {
    Host::new_run(&RunConfig {
        seed: seed.into(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    })
    .expect("run")
}

/// What the player sees of a frame: every field but the privileged ones.
type Public = (Vec<i32>, Vec<i32>, Vec<u32>, Vec<u32>);

fn public(f: &Frame) -> Public {
    (
        f.header.to_vec(),
        [f.ti.clone(), f.ci.clone()].concat(),
        f.tf.iter().map(|x| x.to_bits()).collect(),
        f.cf.iter().map(|x| x.to_bits()).collect(),
    )
}

/// A frame as the player sees it, with its candidates.
type Look = (Public, Vec<RunAction>);

/// The frame the host shows for `rm`, host and run untouched.
fn look(host: &Host, rm: &RunManager) -> Result<Look, String> {
    let mut h = host.clone();
    let mut r = rm.clone();
    let f = h.observe(&mut r, false)?;
    Ok((public(&f.frame), h.actions().to_vec()))
}

/// A policy of the public frame alone: a hash of it picks the candidate.
/// In a fight it ends the turn only one time in five, so runs get on.
fn pick(f: &HostFrame, actions: &[RunAction], salt: u64) -> usize {
    let n = f.choices.len();
    if n <= 1 {
        return 0;
    }
    let mut h = splitmix64(salt);
    let fr = &f.frame;
    for &x in fr.header.iter().chain(&fr.ti).chain(&fr.ci) {
        h = splitmix64(h ^ u64::from(x as u32));
    }
    for &x in fr.tf.iter().chain(&fr.cf) {
        h = splitmix64(h ^ u64::from(x.to_bits()));
    }
    let end = actions.iter().position(|a| *a == RunAction::EndTurn);
    match end {
        Some(e) if fr.header[hdr::IN_COMBAT] == 1 && h % 5 != 0 => {
            let i = (h >> 8) as usize % (n - 1);
            if i >= e {
                i + 1
            } else {
                i
            }
        }
        _ => (h >> 8) as usize % n,
    }
}

/// Walk a run with [`pick`], `at` called on every frame before its step
/// (`false` stops the walk); stops at game over or after `max` steps. The
/// player gets 999 HP, so the hash policy lives into the later acts.
fn walk(seed: &str, max: usize, mut at: impl FnMut(&Host, &RunManager, &HostFrame) -> bool) {
    let (mut host, mut rm) = new_run(seed);
    rm.run_state.max_hp = 999;
    rm.run_state.current_hp = 999;
    let mut stepped = false;
    for k in 0..max {
        let f = host.observe(&mut rm, stepped).expect("observe");
        if f.frame.header[hdr::DONE] != 0 || f.choices.is_empty() || !at(&host, &rm, &f) {
            return;
        }
        let i = pick(&f, host.actions(), k as u64);
        host.step(&mut rm, i).expect("step");
        stepped = true;
    }
}

/// A rollout: the frames on the way and the run at its end.
struct Rollout {
    frames: Vec<Look>,
    hash: u64,
    rm: RunManager,
}

/// Take candidate `first` from the root, then follow [`pick`] until
/// `floors` floors past the root, game over or `cap` steps.
fn rollout(
    host: &Host,
    rm: &RunManager,
    first: usize,
    floors: i32,
    cap: usize,
    until: impl Fn(&RunManager, &HostFrame) -> bool,
) -> Result<Rollout, String> {
    let mut h = host.clone();
    let mut r = rm.clone();
    let _ = h.observe(&mut r, false)?;
    let floor0 = r.run_state.total_floor;
    h.step(&mut r, first)?;
    let mut frames = Vec::new();
    for k in 0..cap {
        let f = h.observe(&mut r, true)?;
        frames.push((public(&f.frame), h.actions().to_vec()));
        if k + 1 == cap
            || f.frame.header[hdr::DONE] != 0
            || f.choices.is_empty()
            || r.run_state.total_floor >= floor0 + floors
            || until(&r, &f)
        {
            break;
        }
        let i = pick(&f, h.actions(), 0xF00 + k as u64);
        h.step(&mut r, i)?;
    }
    Ok(Rollout {
        frames,
        hash: run_hash(&r),
        rm: r,
    })
}

fn never(_: &RunManager, _: &HostFrame) -> bool {
    false
}

fn in_combat(f: &HostFrame) -> bool {
    f.frame.header[hdr::IN_COMBAT] == 1
}

/// The truth redrawn some other way than [`reseed_ooc`] does it, touching
/// only what the player cannot see: another master seed and fresh streams
/// (cursors on), the unseen rooms re-rolled or shuffled in place (no
/// sorting), the relic bags shuffled as they lie, a Crystal Sphere's
/// streams replaced.
///
/// With an event open, its page is rebuilt from the run on every look (the
/// master seed, the bags, the streams), so only what no event reads is
/// redrawn: the rooms, the map, `UpFront`, `?` rooms, treasure; the redraw
/// `reseed_ooc` defers to the event's end must then match.
fn perturb_truth(rm: &mut RunManager, t: u64) {
    let mut r = Rng::from_search_seed(splitmix64(t ^ 0x7277_7468));
    let event_open = rm.run_state.current_event.is_some();
    let rs = &mut rm.run_state;
    let v = rs.game_version;
    let truth = v.normalize_seed(splitmix64(t));
    #[allow(clippy::cast_possible_truncation)]
    {
        rm.seed = truth as i32;
    }
    rs.rewards_rng_seed = u64::from(rm.seed as u32);
    let other = RunRngSet::new_for(v, truth);
    if event_open {
        rs.rng.up_front = other.up_front.clone();
        rs.rng.unknown_map_point = other.unknown_map_point.clone();
        rs.rng.treasure_room = other.treasure_room.clone();
        rs.rng.run_manager = other.run_manager.clone();
        rs.rng.map_rngs.clear();
        let _ = rs.rng.map_rng(i32::from(rs.act_index));
    } else {
        rs.rng = other;
    }
    // Some cursors on.
    for _ in 0..r.next_int(1, 9) {
        rs.rng.unknown_map_point.next_int(0, 100);
        rs.rng.treasure_room.next_int(0, 100);
        if !event_open {
            rs.rng.shuffle.next_int(0, 100);
            rs.rng.monster_ai.next_int(0, 100);
            rs.rng.niche.next_int(0, 100);
            rs.rng.rewards.next_int(0, 100);
        }
    }
    let cur = usize::from(rs.act_index.max(1)) - 1;
    let mut up = rs.rng.up_front.clone();
    let rolled = sts2_core::run_room_gen::generate_all_rooms_in(
        v,
        rs.game_mode,
        &mut up,
        rs.has_double_boss,
        rs.act1,
    );
    let (m, e) = (
        rs.monster_combats_this_act as usize,
        rs.elite_combats_this_act as usize,
    );
    for (i, g) in rs.generated_rooms.iter_mut().enumerate() {
        let ev = rs.acts.get(i).map_or(0, |a| a.events_visited as usize);
        if i > cur {
            if let Some(f) = rolled.get(i) {
                *g = f.clone();
            }
        } else if i == cur {
            if m < g.normal_encounters.len() {
                r.shuffle(&mut g.normal_encounters[m..]);
            }
            if e < g.elite_encounters.len() {
                r.shuffle(&mut g.elite_encounters[e..]);
            }
            if ev < g.events_shuffled.len() {
                r.shuffle(&mut g.events_shuffled[ev..]);
            }
        }
    }
    for a in rs.acts.iter_mut().skip(cur) {
        let ev = a.events_visited as usize;
        if ev < a.event_ids_shuffled.len() {
            r.shuffle(&mut a.event_ids_shuffled[ev..]);
        }
    }
    if let Some(c) = rs.crystal_sphere_reward_rng.as_mut() {
        *c = Rng::from_search_seed(splitmix64(t ^ 3));
    }
    if event_open {
        return;
    }
    for b in rs.relic_grab_bag_by_rarity.values_mut() {
        r.shuffle(b);
    }
    for b in rs.shared_relic_grab_bag_by_rarity.values_mut() {
        r.shuffle(b);
    }
    r.shuffle(&mut rs.relic_grab_bag_fallback);
    r.shuffle(&mut rs.boss_relic_pool);
    r.shuffle(&mut rs.relic_grab_bag);
    if let Some(e) = rs.event_state.rng.as_mut() {
        *e = Rng::from_search_seed(splitmix64(t ^ 1));
    }
    if let Some(p) = rs.pending_crystal_sphere.as_mut() {
        p.0 = Rng::from_search_seed(splitmix64(t ^ 2));
    }
    if let Some(c) = rm.combat.as_mut() {
        c.run_rng = rm.run_state.rng.clone();
        if !c.is_over {
            sts2_core::blindfold::blindfold_root(c, splitmix64(t ^ 4));
        }
    }
}

/// T0 (the classification's effect): every run stream, in the run and in
/// a fight's copy, the master seed and its views, the later acts' map RNGs
/// are redrawn; the world is a function of the seed.
#[test]
fn t0_every_hidden_stream_is_redrawn() {
    let (mut host, mut rm) = new_run("OOC_T0");
    // Into the first fight, so the fight's copy is checked too.
    for _ in 0..200 {
        let f = host.observe(&mut rm, true).expect("observe");
        if rm.combat.as_ref().is_some_and(|c| !c.is_over) && f.choices.len() > 1 {
            break;
        }
        host.step(&mut rm, 0).expect("step");
    }
    assert!(rm.combat.is_some(), "no fight reached");
    let _ = rm.run_state.rng.map_rng(1);
    let streams = |s: &RunRngSet| {
        [
            &s.up_front,
            &s.shuffle,
            &s.unknown_map_point,
            &s.combat_card_generation,
            &s.combat_potion_generation,
            &s.combat_card_selection,
            &s.combat_energy_costs,
            &s.combat_targets,
            &s.monster_ai,
            &s.niche,
            &s.combat_orbs,
            &s.treasure_room,
            &s.run_manager,
            &s.rewards,
            &s.shops,
            &s.transformations,
            &s.non_combat_generation,
        ]
        .map(|r| r.clone().next_int(0, i32::MAX))
    };
    let mut a = rm.clone();
    reseed_ooc(&mut a, 1);
    let mut b = rm.clone();
    reseed_ooc(&mut b, 2);
    let (t, sa, sb) = (
        streams(&rm.run_state.rng),
        streams(&a.run_state.rng),
        streams(&b.run_state.rng),
    );
    for i in 0..t.len() {
        assert_ne!(t[i], sa[i], "stream {i} kept its true draw");
        assert_ne!(sa[i], sb[i], "stream {i} is the same in two worlds");
    }
    // The fight's copy is the same redraw.
    let c = a.combat.as_ref().expect("fight");
    assert_eq!(streams(&c.run_rng), sa);
    assert_eq!(c.run_rng.seed, a.run_state.rng.seed);
    assert_ne!(a.run_state.rng.seed, rm.run_state.rng.seed);
    assert_ne!(a.run_state.rng.seed, b.run_state.rng.seed);
    assert_eq!(a.seed, a.run_state.rng.seed as i32);
    assert_eq!(a.run_state.rewards_rng_seed, u64::from(a.seed as u32));
    assert!(a.run_state.rng.map_rngs.is_empty());
    // The legacy reseed leaves the master seed: the clairvoyance this fixes.
    let mut l = rm.clone();
    reseed(&mut l, 1);
    assert_eq!(l.run_state.rng.seed, rm.run_state.rng.seed);
    // Same seed, same world.
    let mut a2 = rm.clone();
    reseed_ooc(&mut a2, 1);
    assert_eq!(run_hash(&a), run_hash(&a2));
}

/// T1: at every out-of-combat decision of five walked runs, the reseed
/// keeps the frame and the candidates.
///
/// Fights are out of scope: the encoder lists draw-pile cards of one key
/// (card, upgrade level) in pile order, so a reseed that reshuffles the
/// unknown pile ([`sts2_core::blindfold::blindfold_root`], the legacy
/// `reseed` too) can swap two such cards that differ in another feature.
#[test]
fn t1_the_reseed_keeps_the_public_frame() {
    let mut checked = std::collections::BTreeMap::<String, usize>::new();
    let mut acts = std::collections::BTreeSet::new();
    let mut bad = Vec::new();
    for seed in ["OOC_T1_0", "OOC_T1_1", "OOC_T1_2", "OOC_T1_3", "OOC_T1_4"] {
        let mut k = 0usize;
        walk(seed, 4000, |host, rm, f| {
            k += 1;
            if in_combat(f) {
                return true;
            }
            acts.insert(rm.run_state.act_index);
            let before = look(host, rm).expect("look");
            for w in [1u32, 0xBEEF] {
                let mut r = rm.clone();
                reseed_ooc(&mut r, w);
                if look(host, &r).expect("look") != before {
                    bad.push(format!(
                        "{seed} step {k} {} world {w} event {:?} page {} rng {}",
                        f.kind,
                        rm.run_state.current_event,
                        rm.run_state.event_state.page,
                        rm.run_state.event_state.rng.is_some()
                    ));
                }
            }
            *checked.entry(f.kind.clone()).or_default() += 1;
            true
        });
    }
    eprintln!("T1 decisions checked by kind: {checked:?}, acts {acts:?}");
    let n: usize = checked.values().sum();
    assert!(
        n >= 500 && acts.len() >= 2,
        "too few decisions: {checked:?}, acts {acts:?}"
    );
    assert!(bad.is_empty(), "{} changed frames: {bad:#?}", bad.len());
}

/// T2: twins (one root, its hidden truth redrawn independently) look the
/// same, and after the same `reseed_ooc` every candidate's 4-floor rollout
/// is the same frame for frame and ends in the same run. Without a reseed,
/// or with the legacy one, the twins' futures part: the test sees a leak.
#[test]
fn t2_twins_get_the_same_world() {
    let mut roots = 0usize;
    let mut rollouts = 0usize;
    let mut truth_differs = 0usize;
    let mut legacy_differs = 0usize;
    let mut kinds = std::collections::BTreeMap::<String, usize>::new();
    let mut acts = std::collections::BTreeSet::new();
    let mut bad = Vec::new();
    for seed in ["OOC_T2_0", "OOC_T2_1", "OOC_T2_2"] {
        let mut k = 0usize;
        let (mut taken, mut events) = (0usize, 0usize);
        walk(seed, 4000, |host, rm, f| {
            k += 1;
            // Every event decision (8 per run: an open event defers the
            // redraw), every seventh other out-of-combat one (12 per run).
            let event = f.kind == "Event" && events < 8;
            if in_combat(f) || !(event || k % 7 == 0 && taken < 12) {
                return true;
            }
            if event {
                events += 1;
            } else {
                taken += 1;
            }
            roots += 1;
            *kinds.entry(f.kind.clone()).or_default() += 1;
            acts.insert(rm.run_state.act_index);
            let t = splitmix64(k as u64 ^ 0x7);
            let a = rm.clone();
            let mut b = rm.clone();
            perturb_truth(&mut b, t);
            let (la, lb) = (look(host, &a).expect("look"), look(host, &b).expect("look"));
            if la != lb {
                bad.push(format!(
                    "{seed} step {k} {}: the perturbation shows event {:?} page {} rng {}",
                    f.kind,
                    rm.run_state.current_event,
                    rm.run_state.event_state.page,
                    rm.run_state.event_state.rng.is_some()
                ));
                return true;
            }
            let n = f.choices.len().min(4);
            for i in 0..n {
                let go = |r: &RunManager, w: Option<u32>, legacy: bool| {
                    let mut r = r.clone();
                    match (w, legacy) {
                        (Some(w), false) => reseed_ooc(&mut r, w),
                        (Some(w), true) => reseed(&mut r, w),
                        (None, _) => {}
                    }
                    rollout(host, &r, i, 4, 1500, never)
                };
                for w in [3u32, 0x5EED] {
                    rollouts += 1;
                    match (go(&a, Some(w), false), go(&b, Some(w), false)) {
                        (Ok(x), Ok(y)) => {
                            if let Some(j) = (0..x.frames.len().max(y.frames.len()))
                                .find(|&j| x.frames.get(j) != y.frames.get(j))
                            {
                                bad.push(format!(
                                    "{seed} step {k} {} cand {i} world {w}: frame {j} of {}/{} differs",
                                    f.kind,
                                    x.frames.len(),
                                    y.frames.len()
                                ));
                            } else if x.hash != y.hash {
                                bad.push(format!(
                                    "{seed} step {k} {} cand {i} world {w}: run hash differs",
                                    f.kind
                                ));
                            }
                        }
                        (x, y) => {
                            if x.as_ref().err() != y.as_ref().err() {
                                bad.push(format!(
                                    "{seed} step {k} cand {i}: {:?} vs {:?}",
                                    x.err(),
                                    y.err()
                                ));
                            }
                        }
                    }
                }
                if i == 0 {
                    let part = |x: Result<Rollout, String>, y: Result<Rollout, String>| match (x, y)
                    {
                        (Ok(x), Ok(y)) => x.frames != y.frames,
                        _ => false,
                    };
                    truth_differs += usize::from(part(go(&a, None, false), go(&b, None, false)));
                    legacy_differs +=
                        usize::from(part(go(&a, Some(3), true), go(&b, Some(3), true)));
                }
            }
            true
        });
    }
    eprintln!(
        "T2 roots {roots} {kinds:?} in acts {acts:?}, rollout pairs {rollouts}; futures parted \
         without a reseed {truth_differs}, with the legacy reseed {legacy_differs}"
    );
    assert!(
        roots >= 30 && kinds.get("Event").copied().unwrap_or(0) >= 8 && acts.len() >= 2,
        "too few roots: {roots} {kinds:?}, acts {acts:?}"
    );
    assert!(bad.is_empty(), "{} twin mismatches: {bad:#?}", bad.len());
    // The twins differ where it matters, and the test sees the legacy leak.
    assert!(truth_differs > 0, "the perturbation never changed a future");
    assert!(legacy_differs > 0, "the legacy reseed never leaked");
}

/// Overwrite everything hidden with values unrelated to the truth (not a
/// permutation or re-roll of it): the seed and streams, the queue tails, the
/// later acts' rooms, the order of events and relic bags.
fn destroy_truth(rm: &mut RunManager) {
    let rs = &mut rm.run_state;
    let v = rs.game_version;
    rm.seed = -1;
    rs.rewards_rng_seed = 1;
    rs.rng = RunRngSet::new_for(v, 1);
    let cur = usize::from(rs.act_index.max(1)) - 1;
    let (m, e) = (
        rs.monster_combats_this_act as usize,
        rs.elite_combats_this_act as usize,
    );
    for (i, g) in rs.generated_rooms.iter_mut().enumerate() {
        if i > cur {
            *g = Default::default();
        } else if i == cur {
            for x in g.normal_encounters.iter_mut().skip(m) {
                *x = "DESTROYED";
            }
            for x in g.elite_encounters.iter_mut().skip(e) {
                *x = "DESTROYED";
            }
        }
    }
    // The upcoming events and the bags keep their contents (public: what is
    // left), in sorted-reversed order.
    for (i, g) in rs.generated_rooms.iter_mut().enumerate().skip(cur) {
        let ev = rs.acts.get(i).map_or(0, |a| a.events_visited as usize);
        if i == cur && ev < g.events_shuffled.len() {
            g.events_shuffled[ev..].sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    for a in rs.acts.iter_mut().skip(cur) {
        let ev = a.events_visited as usize;
        if ev < a.event_ids_shuffled.len() {
            a.event_ids_shuffled[ev..].sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    for b in rs
        .relic_grab_bag_by_rarity
        .values_mut()
        .chain(rs.shared_relic_grab_bag_by_rarity.values_mut())
    {
        b.sort_unstable_by(|a, b| b.cmp(a));
    }
    rs.relic_grab_bag_fallback.sort_unstable_by(|a, b| b.cmp(a));
    rs.boss_relic_pool.sort_unstable_by(|a, b| b.cmp(a));
    rs.relic_grab_bag.sort_unstable_by(|a, b| b.cmp(a));
}

/// Destroying the hidden state and then reseeding gives, to the bit, the run
/// that reseeding the truth gives (every field of it, the remaining acts
/// included), and another seed gives another one. Every out-of-combat
/// decision outside events of three runs.
#[test]
fn t2_reseed_after_destruction_is_bit_identical() {
    let mut checked = 0usize;
    let mut acts = std::collections::BTreeSet::new();
    for seed in ["OOC_T2_0", "OOC_T2_1", "OOC_T2_2"] {
        walk(seed, 4000, |_, rm, f| {
            if in_combat(f) || rm.run_state.current_event.is_some() {
                return true;
            }
            acts.insert(rm.run_state.act_index);
            let mut broken = rm.clone();
            destroy_truth(&mut broken);
            assert_ne!(broken.run_state, rm.run_state);
            let after = |r: &RunManager, w: u32| {
                let mut r = r.clone();
                reseed_ooc(&mut r, w);
                r
            };
            let (a, b, other) = (after(rm, 9), after(&broken, 9), after(rm, 10));
            assert_eq!(a.run_state, b.run_state, "{seed} {}", f.kind);
            assert_eq!(a.seed, b.seed);
            assert_eq!(run_hash(&a), run_hash(&b));
            assert_ne!(a.run_state, other.run_state);
            checked += 1;
            true
        });
    }
    eprintln!("destroyed and reseeded {checked} decisions in acts {acts:?}");
    assert!(checked >= 300 && acts.len() >= 2, "{checked} {acts:?}");
}

/// The first fight decision after the root's first candidate: its frame
/// (the encounter and the first hand) and the encounter's index.
fn next_fight(host: &Host, rm: &RunManager, w: u32, legacy: bool) -> (Option<usize>, Public) {
    let mut r = rm.clone();
    if legacy {
        reseed(&mut r, w);
    } else {
        reseed_ooc(&mut r, w);
    }
    let out = rollout(host, &r, 0, 99, 400, |_, f| {
        in_combat(f) && f.choices.len() > 1
    })
    .expect("rollout");
    assert!(out.rm.combat.is_some(), "no fight reached");
    (
        out.rm.run_state.current_encounter_idx,
        out.frames.last().expect("frame").0.clone(),
    )
}

/// T4: different world seeds give different futures: the next fight's
/// encounter and first hand; what a `?` room turns into. The legacy reseed
/// keeps the true next encounter (the clairvoyance `reseed_ooc` removes).
#[test]
fn t4_world_seeds_give_different_futures() {
    let (mut host, mut rm) = new_run("OOC_T4");
    // The first map decision (after Neow).
    let mut stepped = false;
    for _ in 0..100 {
        let f = host.observe(&mut rm, stepped).expect("observe");
        if f.kind == "Map" {
            break;
        }
        let i = pick(&f, host.actions(), 1);
        host.step(&mut rm, i).expect("step");
        stepped = true;
    }
    assert_eq!(rm.run_state.total_floor, 0, "no map decision on floor 0");
    let worlds: Vec<_> = (0..8u32)
        .map(|w| next_fight(&host, &rm, w, false))
        .collect();
    let encounters: std::collections::BTreeSet<_> = worlds.iter().map(|x| x.0).collect();
    let hands: std::collections::BTreeSet<_> = worlds.iter().map(|x| &x.1).collect();
    eprintln!(
        "T4 next fight: {} encounters, {} first frames in 8 worlds",
        encounters.len(),
        hands.len()
    );
    assert!(encounters.len() > 1, "every world met the same encounter");
    assert!(hands.len() > 1, "every world drew the same first hand");
    let legacy: std::collections::BTreeSet<_> = (0..8u32)
        .map(|w| next_fight(&host, &rm, w, true).0)
        .collect();
    assert_eq!(legacy.len(), 1, "the legacy reseed redrew the encounter");

    // A `?` room: walk on to a map decision with an unknown room on offer.
    let mut unknown = None;
    walk("OOC_T4", 1500, |host, rm, f| {
        if in_combat(f) || f.choices.len() < 2 {
            return true;
        }
        for i in 0..f.choices.len() {
            let Ok(out) = rollout(host, rm, i, 99, 1, never) else {
                continue;
            };
            let room = out.rm.run_state.current_room;
            if room.is_some_and(|r| r.map_point_type == Some(MapPointType::Unknown))
                && out.rm.run_state.total_floor == rm.run_state.total_floor + 1
            {
                unknown = Some((host.clone(), rm.clone(), i));
                return false;
            }
        }
        true
    });
    let (host, rm, i) = unknown.expect("no `?` room on offer");
    let outcomes: std::collections::BTreeSet<_> = (0..32u32)
        .map(|w| {
            let mut r = rm.clone();
            reseed_ooc(&mut r, w);
            let out = rollout(&host, &r, i, 99, 1, never).expect("rollout");
            let rs = &out.rm.run_state;
            (
                rs.current_room.map(|r| format!("{:?}", r.room_type)),
                rs.current_event,
                rs.current_encounter_idx,
            )
        })
        .collect();
    eprintln!("T4 `?` room outcomes in 32 worlds: {outcomes:?}");
    assert!(outcomes.len() > 1, "every world's `?` room was the same");
}
