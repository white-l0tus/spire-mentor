//! AD search's worlds on the engine: a reseed keeps what the player sees
//! and redraws what they do not.

use fool_alphadefect_adapter::obs::{Frame, Globals};
use fool_alphadefect_adapter::{Host, RunConfig};
use sts2_alphadefect::ad_search::{hdr, Worlds};
use sts2_alphadefect::ad_world::{reseed, EngineWorlds};
use sts2_core::run_manager::{RunAction, RunManager};

// 각 테스트가 독점적으로 호스트의 프로세스 전역 관측 상태를 사용한다.
static HOST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A fresh run walked (first candidate each time) to its first fight turn
/// with a draw pile to shuffle.
fn first_fight(seed: &str) -> (Host, RunManager) {
    let (mut host, mut rm) = Host::new_run(&RunConfig {
        seed: seed.into(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    })
    .expect("run");
    let mut stepped = false;
    for _ in 0..400 {
        let f = host.observe(&mut rm, stepped).expect("observe");
        if let Some(c) = rm.combat.as_ref() {
            if c.pending_choice.is_none() && c.player.draw.len() >= 4 && f.choices.len() > 1 {
                return (host, rm);
            }
        }
        host.step(&mut rm, 0).expect("step");
        stepped = true;
    }
    panic!("no fight reached");
}

fn observe(host: &Host, rm: &RunManager) -> Frame {
    let g = Globals::save();
    let mut h = host.clone();
    let mut r = rm.clone();
    let f = h.observe(&mut r, false).expect("observe").frame;
    g.restore();
    f
}

/// What the player sees: every field but the privileged ones.
fn public(f: &Frame) -> (Vec<i32>, Vec<i32>, Vec<u32>, Vec<u32>) {
    (
        f.header.to_vec(),
        [f.ti.clone(), f.ci.clone()].concat(),
        f.tf.iter().map(|x| x.to_bits()).collect(),
        f.cf.iter().map(|x| x.to_bits()).collect(),
    )
}

fn end_turn(host: &Host) -> usize {
    host.actions()
        .iter()
        .position(|a| *a == RunAction::EndTurn)
        .expect("end turn")
}

#[test]
fn a_reseed_keeps_the_public_frame() {
    let _host_lock = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for seed in ["W1_0", "W1_1", "W1_2"] {
        let (host, rm) = first_fight(seed);
        let f0 = observe(&host, &rm);
        for s in [1u32, 2, 77] {
            let mut r = rm.clone();
            reseed(&mut r, s);
            assert_eq!(
                public(&f0),
                public(&observe(&host, &r)),
                "{seed} reseed {s}"
            );
        }
    }
}

#[test]
fn worlds_differ_by_seed_and_repeat_by_seed() {
    let _host_lock = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (host, rm) = first_fight("W1_3");
    let _ = observe(&host, &rm);
    let mut probe = host.clone();
    let mut prm = rm.clone();
    let _ = probe.observe(&mut prm, false).expect("observe");
    let et = end_turn(&probe);
    let mut ws = EngineWorlds::new(&rm, &probe);
    let hands: Vec<_> = (0..8u32)
        .map(|s| {
            let w = ws.start(s, et).expect("world");
            public(ws.frame(&w))
        })
        .collect();
    let distinct = hands
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    assert!(distinct > 1, "every world drew the same");
    let again = ws.start(5, et).expect("world");
    assert_eq!(public(ws.frame(&again)), hands[5]);
}

#[test]
fn the_true_future_does_not_leak() {
    let _host_lock = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Two roots that differ only in what the player cannot see: the same
    // world seed gives the same world.
    let (host, rm) = first_fight("W1_4");
    let mut probe = host.clone();
    let mut prm = rm.clone();
    let _ = probe.observe(&mut prm, false).expect("observe");
    let et = end_turn(&probe);
    let mut a = rm.clone();
    let mut b = rm.clone();
    reseed(&mut a, 1001);
    reseed(&mut b, 2002);
    let fa = {
        let mut ws = EngineWorlds::new(&a, &probe);
        let w = ws.start(9, et).expect("world");
        public(ws.frame(&w))
    };
    let fb = {
        let mut ws = EngineWorlds::new(&b, &probe);
        let w = ws.start(9, et).expect("world");
        public(ws.frame(&w))
    };
    assert_eq!(fa, fb);
}

#[test]
fn worlds_step_on_and_count_their_frames() {
    let _host_lock = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (host, rm) = first_fight("W1_5");
    let mut probe = host.clone();
    let mut prm = rm.clone();
    let _ = probe.observe(&mut prm, false).expect("observe");
    let et = end_turn(&probe);
    let mut ws = EngineWorlds::new(&rm, &probe);
    let mut w = ws.start(3, et).expect("world");
    let mut n = ws.steps(&w);
    assert!(n >= 1);
    for _ in 0..30 {
        let f = ws.frame(&w);
        if f.header[hdr::DONE] != 0 || f.header[hdr::IN_COMBAT] == 0 {
            break;
        }
        ws.step(&mut w, 0).expect("step");
        assert!(ws.steps(&w) > n);
        n = ws.steps(&w);
    }
}

#[test]
fn the_reward_streams_are_redrawn_in_the_fight_and_the_run() {
    let _host_lock = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_host, rm) = first_fight("W1_6");
    let draw = |s: u32| {
        let mut r = rm.clone();
        reseed(&mut r, s);
        let c = r.combat.as_mut().expect("fight");
        (
            c.run_rng.rewards.next_int(0, 1_000_000),
            r.run_state.rng.rewards.next_int(0, 1_000_000),
            r.run_state.rng.unknown_map_point.counter(),
        )
    };
    let (a, b) = (draw(1), draw(2));
    assert_ne!(a.0, b.0);
    assert_ne!(a.1, b.1);
    assert_eq!(draw(1), a);
    // Left as C# leaves it.
    assert_eq!(a.2, rm.run_state.rng.unknown_map_point.counter());
}
