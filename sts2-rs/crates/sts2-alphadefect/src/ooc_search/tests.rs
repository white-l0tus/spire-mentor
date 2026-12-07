//! T5 of the audit (`fable_ooc_search_audit_20261208.md` §1.3, §2): the
//! search's determinism, that it leaves the run alone, and the B1–B3, B6,
//! `min_z` and `no_event` behaviour. No model file: [`FakeEval`] answers
//! from a hash of the frame.

use std::cell::Cell;
use std::collections::BTreeMap;

use fool_alphadefect_adapter::RunConfig;
use sts2_core::hashing::run_hash;
use sts2_core::run_manager::RunAction;
use sts2_core::run_rng_set::splitmix64;
use sts2_core::DotNetRng as Rng;

use super::*;

fn frame_hash(f: &Frame, salt: u64) -> u64 {
    let mut h = splitmix64(salt);
    for &x in f.header.iter().chain(&f.ti).chain(&f.ci) {
        h = splitmix64(h ^ u64::from(x as u32));
    }
    for &x in f.tf.iter().chain(&f.cf) {
        h = splitmix64(h ^ u64::from(x.to_bits()));
    }
    h
}

/// Logits and value from the frame alone, with switches for faults.
#[derive(Default)]
struct FakeEval {
    /// A constant value in place of the frame's.
    value: Option<f32>,
    /// The first frame of two candidates or more at this batch position is
    /// answered with a move outside the frame.
    fail_once: Option<usize>,
    /// Every frame is.
    fail_all: bool,
    failed: Cell<bool>,
    /// Frames of one candidate asked about.
    singles: Cell<usize>,
}

impl Evaluator for FakeEval {
    fn eval_many(&self, frames: &[&Frame]) -> Result<Vec<Output>, String> {
        Ok(frames
            .iter()
            .enumerate()
            .map(|(pos, f)| {
                let n = f.num_cands();
                self.singles.set(self.singles.get() + usize::from(n == 1));
                let h = frame_hash(f, 1);
                let mut logits: Vec<f32> = (0..n)
                    .map(|i| (splitmix64(h ^ i as u64) % 1000) as f32 / 100.0)
                    .collect();
                let once = self.fail_once == Some(pos) && n > 1 && !self.failed.get();
                if self.fail_all || once {
                    self.failed.set(true);
                    logits = vec![0.0; n];
                    logits.push(10.0);
                }
                Output {
                    logits,
                    value: self.value.unwrap_or((h % 1000) as f32 / 1000.0),
                    aux: [0.0; 2],
                    fh: Vec::new(),
                    surv: None,
                }
            })
            .collect())
    }
}

/// A policy with the model's move first and two more candidates over `pmin`.
fn policy(n: usize) -> Vec<f64> {
    let mut p = vec![0.1 / (n.max(4) - 3) as f64; n];
    for (x, v) in p.iter_mut().zip([0.4, 0.3, 0.2]) {
        *x = v;
    }
    p
}

/// Walk a run by a hash of its frames (ending a fight turn one time in
/// five), 999 HP so it gets to the later acts; `at` sees every frame before
/// its step and stops the walk with `false`.
fn walk(seed: &str, max: usize, mut at: impl FnMut(&Host, &RunManager, &HostFrame) -> bool) {
    let (mut host, mut rm) = Host::new_run(&RunConfig {
        seed: seed.into(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    })
    .expect("run");
    rm.run_state.max_hp = 999;
    rm.run_state.current_hp = 999;
    let mut stepped = false;
    for k in 0..max {
        let f = host.observe(&mut rm, stepped).expect("observe");
        let n = f.choices.len();
        if f.frame.header[hdr::DONE] != 0 || n == 0 || !at(&host, &rm, &f) {
            return;
        }
        let h = frame_hash(&f.frame, k as u64);
        let mut i = (h >> 8) as usize % n;
        let end = host.actions().iter().position(|a| *a == RunAction::EndTurn);
        if f.frame.header[hdr::IN_COMBAT] == 1 && n > 1 && Some(i) == end && h % 5 != 0 {
            i = (i + 1) % n;
        }
        host.step(&mut rm, i).expect("step");
        stepped = true;
    }
}

fn run(
    eval: &FakeEval,
    host: &Host,
    rm: &RunManager,
    root: &HostFrame,
    cfg: &Cfg,
) -> Result<Outcome, Abort> {
    let probs = policy(root.choices.len());
    search(eval, host, rm, root, &probs, 0, 0x0BAD_5EED, cfg)
}

/// Call `f` on the first root of `seed` that is searched and matches `want`.
fn at_root(
    seeds: &[&str],
    cfg: &Cfg,
    want: impl Fn(&RunManager, &HostFrame) -> bool,
    mut f: impl FnMut(&Host, &RunManager, &HostFrame),
) {
    let mut found = false;
    for seed in seeds {
        walk(seed, 6000, |host, rm, root| {
            let p = policy(root.choices.len());
            if !gated(host, rm, root, &p, 0, cfg) || !want(rm, root) {
                return true;
            }
            f(host, rm, root);
            found = true;
            false
        });
        if found {
            return;
        }
    }
    panic!("no root found in {seeds:?}");
}

const SEEDS: [&str; 5] = ["OOC_T1_0", "OOC_T1_1", "OOC_T1_2", "OOC_T1_3", "OOC_T1_4"];

fn card_reward(_: &RunManager, f: &HostFrame) -> bool {
    f.kind == "CardReward"
}

/// Searching twice gives the same outcome to the bit, in every mode, and
/// searching every decision leaves the run exactly as it was without.
#[test]
fn t5_deterministic_and_the_run_is_left_alone() {
    let modes = [
        (Reseed::Public, false),
        (Reseed::Legacy, false),
        (Reseed::Legacy, true),
    ];
    let mut plain = Vec::new();
    walk("OOC_T5", 150, |_, rm, f| {
        plain.push((frame_hash(&f.frame, 0), run_hash(rm)));
        true
    });
    let mut kinds = BTreeMap::<String, usize>::new();
    let mut searched = Vec::new();
    let (mut changed, mut errors, mut worlds) = (0, 0, 0);
    walk("OOC_T5", 150, |host, rm, f| {
        searched.push((frame_hash(&f.frame, 0), run_hash(rm)));
        let p = policy(f.choices.len());
        if !gated(host, rm, f, &p, 0, &Cfg::default()) || kinds.get(&f.kind) >= Some(&2) {
            return true;
        }
        *kinds.entry(f.kind.clone()).or_default() += 1;
        for (reseed, compat) in modes {
            let cfg = Cfg {
                reseed,
                compat,
                ..Cfg::default()
            };
            let a = run(&FakeEval::default(), host, rm, f, &cfg);
            let b = run(&FakeEval::default(), host, rm, f, &cfg);
            assert_eq!(a, b, "{} {reseed:?} compat {compat}", f.kind);
            let o = a.expect("search");
            changed += usize::from(o.changed());
            errors += o.stats.errors;
            worlds += o.stats.worlds;
        }
        true
    });
    eprintln!("T5 roots {kinds:?}, changed {changed}, errors {errors}/{worlds} worlds");
    assert!(kinds.len() >= 3, "too few kinds: {kinds:?}");
    assert!(changed > 0);
    assert!(errors * 100 < worlds, "errors {errors}/{worlds}");
    assert_eq!(plain, searched, "searching changed the run");
}

/// B1: in Act 3 the rollouts go `floors` floors past the root and no floor
/// reward is paid for standing still. Under `compat` the horizon is where
/// the root stands, so the value is read at once.
#[test]
fn t5_b1_the_act_3_horizon() {
    let want = |rm: &RunManager, f: &HostFrame| rm.run_state.act_index == 3 && card_reward(rm, f);
    at_root(&SEEDS, &Cfg::default(), want, |host, rm, root| {
        let half = || FakeEval {
            value: Some(0.5),
            ..FakeEval::default()
        };
        let one = |compat| Cfg {
            one_step: true,
            compat,
            ..Cfg::default()
        };
        let fixed = run(&half(), host, rm, root, &one(false)).expect("search");
        let orig = run(&half(), host, rm, root, &one(true)).expect("search");
        for c in &fixed.cands {
            assert_eq!((c.floors, c.q_mean), (Some(0), 0.5), "{c:?}");
        }
        // 0.02 × the act number, never walked.
        for c in &orig.cands {
            assert_eq!(c.floors, Some(0), "{c:?}");
            assert!((c.q_mean - 0.56).abs() < 1e-9, "{c:?}");
        }
        // No step cap in the way: the horizon is what is measured.
        let full = |compat| Cfg {
            compat,
            max_steps: 4000,
            ..Cfg::default()
        };
        let fixed = run(&half(), host, rm, root, &full(false)).expect("search");
        let orig = run(&half(), host, rm, root, &full(true)).expect("search");
        eprintln!(
            "B1 act 3 floor {}: fixed {:?}, compat {:?}",
            root.frame.header[hdr::FLOOR],
            fixed.cands.iter().map(|c| c.floors).collect::<Vec<_>>(),
            orig.cands.iter().map(|c| c.floors).collect::<Vec<_>>()
        );
        // Rollouts that die first have no horizon to speak of.
        assert!(fixed
            .cands
            .iter()
            .all(|c| c.floors.is_none_or(|n| n >= 3) && c.truncated == 0));
        assert!(fixed.cands.iter().any(|c| c.floors.is_some()));
        assert!(orig.cands.iter().all(|c| c.floors == Some(0)));
    });
}

/// B2: Act 3's first boss pays once, when its fight is over.
#[test]
fn t5_b2_the_first_boss_is_paid_on_the_win() {
    let rw = Rewards::default();
    let header = |floor: i32, combat: i32, done: i32| {
        let mut h = vec![0i32; 64];
        h[hdr::ACT] = 2;
        h[hdr::FLOOR] = floor;
        h[hdr::IN_COMBAT] = combat;
        h[hdr::DONE] = done;
        h
    };
    let from = || PathAcc {
        acc: 0.0,
        floor: 50,
        act: 2,
        b3: false,
    };
    // (frame, the live fight, the rewards so far in floors and bosses)
    let play = |steps: &[(Vec<i32>, Option<bool>, i32, f64)]| {
        let (mut acc, mut fights) = (from(), Fights::default());
        for (i, (h, live, floors, bosses)) in steps.iter().enumerate() {
            fights.account(&mut acc, &rw, h, *live);
            let want = f64::from(*floors) * rw.floor + bosses;
            assert!(
                (acc.acc - want).abs() < 1e-9,
                "step {i}: {} {want}",
                acc.acc
            );
        }
    };
    let b = rw.act3_boss;
    // Entry, a screen of the fight not encoded as combat, the win, the
    // second boss.
    play(&[
        (header(51, 1, 0), Some(true), 1, 0.0),
        (header(51, 0, 0), Some(true), 1, 0.0),
        (header(51, 1, 0), Some(true), 1, 0.0),
        (header(51, 0, 0), None, 1, b),
        (header(52, 1, 0), Some(false), 2, b),
        (header(52, 0, 0), None, 2, b),
    ]);
    // Lost: nothing.
    play(&[
        (header(51, 1, 0), Some(true), 1, 0.0),
        (header(51, 0, 1), None, 1, 0.0),
    ]);
    // Straight into the second fight: still paid.
    play(&[
        (header(51, 1, 0), Some(true), 1, 0.0),
        (header(52, 1, 0), Some(false), 2, b),
    ]);
}

/// B3: a failed world leaves every candidate's mean; under `compat` it is
/// scored without the value; all worlds failing gives the search up.
#[test]
fn t5_b3_failed_worlds_are_left_out() {
    at_root(&SEEDS, &Cfg::default(), card_reward, |host, rm, root| {
        let cfg = Cfg::default();
        let clean = run(&FakeEval::default(), host, rm, root, &cfg).expect("clean");
        assert_eq!(clean.stats.errors, 0);
        // The second rollout of a batch: world 1 of candidate 0.
        let faulty = || FakeEval {
            fail_once: Some(1),
            ..FakeEval::default()
        };
        let got = run(&faulty(), host, rm, root, &cfg).expect("faulty");
        assert_eq!(got.stats.errors, 1);
        assert_eq!(got.cands.len(), clean.cands.len());
        for (g, c) in got.cands.iter().zip(&clean.cands) {
            let rest: Vec<_> = c.returns.iter().copied().filter(|r| r.0 != 1).collect();
            assert_eq!(g.returns, rest);
        }
        let compat = Cfg {
            compat: true,
            ..Cfg::default()
        };
        let got = run(&faulty(), host, rm, root, &compat).expect("compat");
        assert_eq!(got.stats.errors, 1);
        assert!(got.cands.iter().all(|c| c.returns.len() == 4));
        // The failed world is kept without the value head's part: floor
        // rewards only, the original's unwalked one (B1) among them.
        let unwalked = rm.run_state.act_index;
        let (w, r) = got.cands[0].returns[1];
        let floors = r / 0.02;
        assert!(
            w == 1 && (floors - floors.round()).abs() < 1e-9 && floors >= f64::from(unwalked),
            "{w} {r}"
        );

        let all = FakeEval {
            fail_all: true,
            ..FakeEval::default()
        };
        let gave_up = run(&all, host, rm, root, &cfg).expect_err("every world fails");
        assert!(gave_up.stats.errors > 0, "{gave_up:?}");
        let mut tally = Tally::default();
        tally.note(&root.kind, &Err(gave_up), 1.0);
        tally.note(&root.kind, &Ok(clean), 1.0);
        let v = tally.to_value(&cfg);
        assert_eq!((&v["searches"], &v["aborts"]), (&json!(1), &json!(1)));
        assert_eq!(v["by_kind"]["CardReward"]["aborts"], json!(1));
    });
}

/// B6: one-candidate frames are not sent to the model (the original did).
#[test]
fn t5_b6_single_candidate_frames_are_walked_through() {
    let (mut fixed, mut orig, mut roots) = (0, 0, 0);
    walk("OOC_T5", 400, |host, rm, f| {
        let p = policy(f.choices.len());
        if roots >= 8 || !gated(host, rm, f, &p, 0, &Cfg::default()) {
            return true;
        }
        roots += 1;
        for (compat, seen) in [(false, &mut fixed), (true, &mut orig)] {
            let cfg = Cfg {
                compat,
                ..Cfg::default()
            };
            let eval = FakeEval::default();
            run(&eval, host, rm, f, &cfg).expect("search");
            *seen += eval.singles.get();
        }
        true
    });
    assert_eq!(fixed, 0);
    assert!(orig > 0, "no one-candidate frame on the way");
}

/// A rollout cut at `max_steps` is valued there and counted (B4).
#[test]
fn t5_b4_cut_rollouts_are_counted() {
    at_root(&SEEDS, &Cfg::default(), card_reward, |host, rm, root| {
        let cfg = Cfg {
            max_steps: 3,
            ..Cfg::default()
        };
        let o = run(&FakeEval::default(), host, rm, root, &cfg).expect("search");
        assert_eq!(o.stats.truncated, o.stats.worlds);
        assert!(o.cands.iter().all(|c| c.truncated == 4));
    });
}

/// `min_z` keeps the model's move unless a candidate beats it in the worlds.
#[test]
fn t5_min_z_gates_the_change() {
    let w = |v: [f64; 4]| v.iter().copied().enumerate().collect::<Vec<_>>();
    let base = w([0.0, 0.1, 0.2, 0.3]);
    assert_eq!(
        paired_z(&w([0.5, 0.6, 0.7, 0.8]), &base),
        Some(f64::INFINITY)
    );
    assert_eq!(paired_z(&base, &base), Some(0.0));
    assert!(paired_z(&w([1.0, -0.8, 1.2, -0.6]), &base).is_some_and(|z| z.abs() < 1.0));
    assert_eq!(paired_z(&base[..1], &base), None);
    // One world: nothing is significant.
    let mut roots = 0;
    walk("OOC_T5", 200, |host, rm, f| {
        let p = policy(f.choices.len());
        if roots >= 6 || !gated(host, rm, f, &p, 0, &Cfg::default()) {
            return true;
        }
        roots += 1;
        let cfg = Cfg {
            one_step: true,
            min_z: 0.1,
            ..Cfg::default()
        };
        let o = run(&FakeEval::default(), host, rm, f, &cfg).expect("search");
        assert_eq!(o.pick, o.greedy);
        true
    });
    assert!(roots > 0);
}

/// Under the legacy redraw `no_event` leaves out exactly the roots with an
/// event open, and Crystal Sphere boards; the public redraw leaves them out
/// with or without it.
#[test]
fn t5_no_event_filter() {
    let base = Cfg::default();
    let legacy = |no_event| Cfg {
        reseed: Reseed::Legacy,
        no_event,
        ..Cfg::default()
    };
    let mut excluded = BTreeMap::<String, usize>::new();
    let mut kept = BTreeMap::<String, usize>::new();
    let mut ancient_entries = 0;
    for seed in &SEEDS[..2] {
        walk(seed, 3000, |host, rm, f| {
            let p = policy(f.choices.len());
            let all = gated(host, rm, f, &p, 0, &legacy(false));
            let some = gated(host, rm, f, &p, 0, &legacy(true));
            let public = gated(host, rm, f, &p, 0, &base);
            let open = rm.run_state.current_event.is_some() || host.in_crystal_sphere();
            assert_eq!(
                some,
                all && !open,
                "{} {:?}",
                f.kind,
                rm.run_state.current_event
            );
            // The public redraw also refuses unopened card offers and the
            // step into an Ancient.
            let hidden = rm.has_unopened_card_offer() || rm.awaiting_ancient_entry();
            assert_eq!(public, some && !hidden, "{}", f.kind);
            if rm.awaiting_ancient_entry() && !open {
                ancient_entries += 1;
                assert_eq!(
                    can_fork_at(host, rm, Reseed::Public),
                    Err(Refusal::UnrevealedAncient)
                );
            }
            if all {
                let by = if some { &mut kept } else { &mut excluded };
                *by.entry(f.kind.clone()).or_default() += 1;
            }
            true
        });
    }
    eprintln!("no_event: kept {kept:?}, excluded {excluded:?}");
    assert!(excluded.get("Event").is_some_and(|&n| n > 0));
    assert!(ancient_entries > 0, "no step into an Ancient met");
    assert!(kept.contains_key("Map") && kept.contains_key("CardReward"));

    // A Crystal Sphere board over a map decision.
    at_root(
        &SEEDS,
        &base,
        |_, f| f.kind == "Map",
        |host, rm, _| {
            let (mut host, mut rm) = (host.clone(), rm.clone());
            rm.run_state.pending_crystal_sphere = Some(Box::new((Rng::from_search_seed(1), 3)));
            let f = host.observe(&mut rm, true).expect("observe");
            assert!(host.in_crystal_sphere());
            let p = policy(f.choices.len());
            assert_eq!(
                can_fork_at(&host, &rm, Reseed::Public),
                Err(Refusal::CrystalSphere)
            );
            assert!(!gated(&host, &rm, &f, &p, 0, &base));
            assert!(gated(&host, &rm, &f, &p, 0, &legacy(false)));
            assert!(!gated(&host, &rm, &f, &p, 0, &legacy(true)));
        },
    );
}

/// A card reward with another still on the screen (Prayer Wheel's second) is
/// not forked: that one's cards are rolled and hidden. The screen itself is
/// not either; the last card reward is. The legacy redraw forks all three.
#[test]
fn t5_unopened_sibling_card_reward_is_refused() {
    use sts2_core::runstate::ScreenReward;
    let (mut host, mut rm) = Host::new_run(&RunConfig {
        seed: "OOC_T5_WHEEL".into(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    })
    .expect("run");
    rm.run_state.max_hp = 999;
    rm.run_state.current_hp = 999;
    rm.run_state.relics.push(sts2_core::RelicId::PrayerWheel);
    let cards = |rm: &RunManager| -> Vec<usize> {
        rm.reward_screen()
            .unwrap_or_default()
            .iter()
            .filter(|e| matches!(e.reward, ScreenReward::Card(_)))
            .map(|e| e.index)
            .collect()
    };
    // Walk to the first reward screen with two card rewards.
    let mut stepped = false;
    let mut f = host.observe(&mut rm, stepped).expect("observe");
    for k in 0..3000u64 {
        if rm.phase() == Phase::Rewards && cards(&rm).len() == 2 {
            break;
        }
        let n = f.choices.len();
        let h = frame_hash(&f.frame, k);
        let mut i = (h >> 8) as usize % n;
        let end = host.actions().iter().position(|a| *a == RunAction::EndTurn);
        if f.frame.header[hdr::IN_COMBAT] == 1 && n > 1 && Some(i) == end && h % 5 != 0 {
            i = (i + 1) % n;
        }
        host.step(&mut rm, i).expect("step");
        stepped = true;
        f = host.observe(&mut rm, stepped).expect("observe");
    }
    assert_eq!(rm.phase(), Phase::Rewards, "no second card reward met");
    let take = |host: &mut Host, rm: &mut RunManager, idx: usize| {
        let at = host
            .actions()
            .iter()
            .position(|a| *a == RunAction::TakeReward { idx })
            .expect("take");
        host.step(rm, at).expect("step");
        host.observe(rm, true).expect("observe")
    };
    let legacy = Cfg {
        reseed: Reseed::Legacy,
        ..Cfg::default()
    };
    assert_eq!(
        can_fork_at(&host, &rm, Reseed::Public),
        Err(Refusal::RewardScreen)
    );

    let pair = cards(&rm);
    let f = take(&mut host, &mut rm, pair[0]);
    assert_eq!(rm.phase(), Phase::CardReward);
    assert!(rm.has_unopened_card_offer());
    assert_eq!(
        can_fork_at(&host, &rm, Reseed::Public),
        Err(Refusal::UnopenedCardOffer)
    );
    let p = policy(f.choices.len());
    assert!(!gated(&host, &rm, &f, &p, 0, &Cfg::default()));
    assert_eq!(can_fork_at(&host, &rm, Reseed::Legacy), Ok(()));
    assert!(gated(&host, &rm, &f, &p, 0, &legacy));

    // Pick the first; the second, opened, has no sibling.
    let at = host
        .actions()
        .iter()
        .position(|a| matches!(a, RunAction::PickCardReward { idx: Some(_) }))
        .expect("pick");
    host.step(&mut rm, at).expect("step");
    let _ = host.observe(&mut rm, true).expect("observe");
    assert_eq!(cards(&rm), [pair[1]]);
    let f = take(&mut host, &mut rm, pair[1]);
    assert_eq!(rm.phase(), Phase::CardReward);
    assert!(!rm.has_unopened_card_offer());
    assert_eq!(can_fork_at(&host, &rm, Reseed::Public), Ok(()));
    let p = policy(f.choices.len());
    assert!(gated(&host, &rm, &f, &p, 0, &Cfg::default()));
}

/// The rules of the first stage's end, on made-up returns.
#[test]
fn t6_halving_rules() {
    let c = |idx: usize, prior: f64, returns: &[f64]| {
        let (q, se) = mean_se(returns);
        CandQ {
            idx,
            prior,
            q_mean: q,
            q_eff: q,
            se,
            returns: returns.iter().copied().enumerate().collect(),
            floors: None,
            truncated: 0,
        }
    };
    let cfg = Cfg::default();
    let all = [0, 1, 2];
    let go = |scored: &[CandQ], cfg: &Cfg| halve(scored, &all, 0, cfg);
    // Ahead in every world.
    let clear = [c(0, 0.4, &[0.5, 0.6]), c(1, 0.4, &[0.1, 0.2])];
    assert_eq!(go(&clear, &cfg), None);
    // Not in every world, but z = 1.625.
    let mixed = [c(0, 0.4, &[0.9, 0.1, 0.9]), c(1, 0.4, &[0.2, 0.2, 0.2])];
    assert_eq!(go(&mixed, &cfg), None);
    let strict = Cfg {
        early_z: 2.0,
        ..Cfg::default()
    };
    assert_eq!(go(&mixed, &strict), Some(vec![0, 1]));
    // Ahead by the prior alone, behind in every world.
    let prior = [c(0, 0.6, &[0.50, 0.50]), c(1, 0.2, &[0.51, 0.52])];
    assert_eq!(go(&prior, &cfg), Some(vec![0, 1]));
    // One world compares nothing.
    let one = [c(0, 0.4, &[0.9]), c(1, 0.4, &[0.1])];
    assert_eq!(go(&one, &cfg), Some(vec![0, 1]));
    // The two best by score go on, in that order.
    let three = [
        c(0, 0.4, &[0.10, 0.10]),
        c(1, 0.3, &[0.80, 0.20]),
        c(2, 0.2, &[0.30, 0.60]),
    ];
    assert_eq!(go(&three, &cfg), Some(vec![1, 2]));
    // Under `min_z` the model's move goes on with the leader.
    let min_z = Cfg {
        min_z: 1.0,
        ..Cfg::default()
    };
    assert_eq!(go(&three, &min_z), Some(vec![1, 0]));
    // Nothing to rank: everyone goes on.
    assert_eq!(go(&three[..1], &cfg), Some(all.to_vec()));
}

/// `halving`: the same outcome twice; the first stage ends some searches;
/// the others play the two best only, in the full search's worlds, for fewer
/// evaluations.
#[test]
fn t6_halving_plays_the_two_best() {
    let halving = Cfg {
        halving: true,
        ..Cfg::default()
    };
    assert_eq!(halving.stage1(), 2);
    let (mut early, mut went, mut roots) = (0, 0, 0);
    let mut tally = Tally::default();
    for seed in &SEEDS[..2] {
        let mut mine = 0;
        walk(seed, 1500, |host, rm, f| {
            let p = policy(f.choices.len());
            if mine >= 12 || !gated(host, rm, f, &p, 0, &halving) || f.choices.len() < 3 {
                return true;
            }
            mine += 1;
            let full = run(&FakeEval::default(), host, rm, f, &Cfg::default()).expect("full");
            let a = run(&FakeEval::default(), host, rm, f, &halving).expect("halving");
            let b = run(&FakeEval::default(), host, rm, f, &halving).expect("again");
            assert_eq!(a, b, "{}", f.kind);
            assert_eq!(full.stats.early_stops, 0);
            if full.stats.errors != 0 {
                return true;
            }
            roots += 1;
            tally.note(&f.kind, &Ok(a.clone()), 1.0);
            // A first stage as long as the search is the search.
            let whole = Cfg {
                stage1_worlds: 4,
                ..halving.clone()
            };
            let w = run(&FakeEval::default(), host, rm, f, &whole).expect("whole");
            assert_eq!(w, full);

            let n = full.cands.len();
            assert_eq!(n, 3);
            for (c, d) in a.cands.iter().zip(&full.cands) {
                assert_eq!(c.idx, d.idx);
                assert_eq!(c.returns, d.returns[..c.returns.len()], "{}", f.kind);
            }
            let long: Vec<usize> = a
                .cands
                .iter()
                .filter(|c| c.returns.len() == 4)
                .map(|c| c.idx)
                .collect();
            assert!(
                a.stats.evals < full.stats.evals,
                "{:?} {:?}",
                a.stats,
                full.stats
            );
            if a.stats.early_stops == 1 {
                early += 1;
                assert_eq!(a.stats.worlds, n * 2);
                assert!(long.is_empty());
            } else {
                went += 1;
                assert_eq!(a.stats.worlds, n * 2 + 2 * 2);
                assert_eq!(long.len(), 2);
                assert!(long.contains(&a.pick), "{} {long:?}", a.pick);
            }
            true
        });
    }
    eprintln!("halving: {roots} roots, {early} early stops, {went} second stages");
    assert!(early > 0 && went > 0);
    let v = tally.to_value(&halving);
    assert_eq!(v["early_stops"], json!(early));
    assert_eq!(
        (&v["cfg"]["halving"], &v["cfg"]["stage1_worlds"]),
        (&json!(true), &json!(2))
    );
}

/// The candidates of a frame that are the same card, in sets.
fn same_cards(f: &HostFrame) -> Vec<Vec<usize>> {
    let mut by = BTreeMap::<Vec<u32>, Vec<usize>>::new();
    for i in 0..f.choices.len() {
        if let Some(key) = card_key(&f.frame, i) {
            by.entry(key).or_default().push(i);
        }
    }
    by.into_values().collect()
}

/// What `card_key` calls the same card changes the deck the same way.
#[test]
fn t6_identical_candidates_change_the_deck_alike() {
    let deck = |rm: &RunManager| {
        let mut d: Vec<String> = rm
            .run_state
            .master_deck
            .iter()
            .map(|c| format!("{:?} {} {:?}", c.card_id, c.upgrade_level(), c.enchantments))
            .collect();
        d.sort();
        d
    };
    let (mut sets, mut changed) = (0, 0);
    for seed in SEEDS {
        walk(seed, 3000, |host, rm, f| {
            if f.kind != "CardSelect" || f.frame.header[hdr::IN_COMBAT] != 0 {
                return true;
            }
            for same in same_cards(f).iter().filter(|g| g.len() > 1) {
                let after: Vec<_> = same
                    .iter()
                    .map(|&i| {
                        let (mut host, mut rm) = (host.clone(), rm.clone());
                        host.step(&mut rm, i).expect("step");
                        deck(&rm)
                    })
                    .collect();
                assert!(after.windows(2).all(|w| w[0] == w[1]), "{seed} {same:?}");
                sets += 1;
                changed += usize::from(after[0] != deck(rm));
            }
            true
        });
    }
    eprintln!("card selects: {sets} sets of identical cards, {changed} changed the deck");
    assert!(changed > 0);
}

/// `dedup_cands` sums identical cards' probability on one of them: the sum
/// can end the search at the gate, and only that one is rolled out.
#[test]
fn t6_dedup_sums_identical_cards() {
    let dedup = Cfg {
        dedup_cands: true,
        ..Cfg::default()
    };
    let plain = Cfg::default();
    let mut found = false;
    for seed in SEEDS {
        walk(seed, 3000, |host, rm, f| {
            let n = f.choices.len();
            if f.kind != "CardSelect" || f.frame.header[hdr::IN_COMBAT] != 0 {
                return true;
            }
            let sets = same_cards(f);
            let Some(set) = sets.iter().find(|g| g.len() >= 3) else {
                return true;
            };
            let Some(other) = (0..n).find(|i| !set.contains(i)) else {
                return true;
            };
            let with = |copy: f64, rest: f64| {
                let mut p = vec![0.0; n];
                for &i in &set[..3] {
                    p[i] = copy;
                }
                p[other] = rest;
                p
            };

            // Three copies at 30%: 90% together.
            let split = with(0.3, 0.1);
            let greedy = set[1];
            let merged = priors(f, &split, greedy, &dedup);
            assert!((merged[greedy] - 0.9).abs() < 1e-9, "{merged:?}");
            assert!(set
                .iter()
                .all(|&i| i == greedy || merged[i] == f64::NEG_INFINITY));
            assert_eq!(merged[other], 0.1);
            assert_eq!(*priors(f, &split, greedy, &plain), *split);
            if !gated(host, rm, f, &split, greedy, &plain) {
                return true;
            }
            assert!(!gated(host, rm, f, &split, greedy, &dedup));

            // Three copies at 20% against 30%: one rollout set for the three.
            let open = with(0.2, 0.3);
            assert!(gated(host, rm, f, &open, other, &dedup));
            let go = |cfg: &Cfg| {
                search(&FakeEval::default(), host, rm, f, &open, other, 7, cfg).expect("search")
            };
            let (a, b) = (go(&plain), go(&dedup));
            assert_eq!(b, go(&dedup));
            let ids = |o: &Outcome| o.cands.iter().map(|c| c.idx).collect::<Vec<_>>();
            assert_eq!(ids(&a), [other, set[0], set[1]]);
            assert_eq!(ids(&b), [set[0], other]);
            assert!((b.cands[0].prior - 0.6).abs() < 1e-9);
            assert_eq!((a.stats.worlds, b.stats.worlds), (12, 8));
            assert!(b.stats.evals < a.stats.evals);
            // The one kept is rolled out as before.
            assert_eq!(b.cands[0].returns, a.cands[1].returns);
            found = true;
            false
        });
        if found {
            break;
        }
    }
    assert!(found, "no card select with three identical cards");

    // Other screens are left alone.
    at_root(&SEEDS, &plain, card_reward, |host, rm, root| {
        let a = run(&FakeEval::default(), host, rm, root, &plain).expect("plain");
        let b = run(&FakeEval::default(), host, rm, root, &dedup).expect("dedup");
        assert_eq!(a, b);
    });
}
