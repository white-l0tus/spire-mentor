//! R6 of the ExIt Gate 0 v2 design (§5.5): [`super::reseed`], now the
//! adapter's `reseed_combat` (the single source `fool-envd`'s `restore` also
//! runs), builds the same run as the fight reseed's body before the move
//! (kept here verbatim as [`legacy_reseed`]): the fight's state hash, its
//! stream fingerprint, the relic bags and the whole run, at the fight and
//! out-of-combat decisions of standard and Dread runs.

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::{Host, RunConfig};
use sts2_core::run_manager::RunManager;
use sts2_core::run_rng_set::splitmix64;
use sts2_core::{DotNetRng as Rng, GameMode};

use super::reseed;

/// `ad_world::reseed` as it was before it called the adapter.
fn legacy_reseed(rm: &mut RunManager, seed: u32) {
    let s = splitmix64(u64::from(seed) ^ 0xAD5E_ED00_0000_0000);
    let player = |rng: &mut sts2_core::RunRngSet, s: u64| {
        let streams = [
            &mut rng.rewards,
            &mut rng.shops,
            &mut rng.transformations,
            &mut rng.non_combat_generation,
        ];
        for (i, r) in streams.into_iter().enumerate() {
            *r = Rng::from_search_seed(splitmix64(s ^ (0x5EED_0000 + i as u64)));
        }
    };
    if let Some(c) = rm.combat.as_mut() {
        sts2_core::blindfold::blindfold_root(c, s);
        player(&mut c.run_rng, s);
    }
    player(&mut rm.run_state.rng, s);
    let mut bag = Rng::from_search_seed(splitmix64(s ^ 0xBA6));
    for v in rm.run_state.relic_grab_bag_by_rarity.values_mut() {
        bag.shuffle(v);
    }
}

/// A policy of the frame alone (a hash of it picks the candidate), ending a
/// fight turn only one time in four so runs get on.
fn pick(f: &HostFrame, host: &Host, salt: u64) -> usize {
    use sts2_core::run_manager::RunAction;
    let n = f.choices.len();
    if n <= 1 {
        return 0;
    }
    let mut h = splitmix64(salt);
    for &x in f.frame.header.iter().chain(&f.frame.ti).chain(&f.frame.ci) {
        h = splitmix64(h ^ u64::from(x as u32));
    }
    let i = (h % n as u64) as usize;
    if host.actions().get(i) == Some(&RunAction::EndTurn) && h % 4 != 0 {
        return (i + 1) % n;
    }
    i
}

/// Everything the two reseeds could differ in.
fn fingerprint(rm: &RunManager) -> (Option<u64>, Option<Vec<u32>>, String, String) {
    (
        rm.combat.as_ref().map(sts2_core::hashing::segment_tt_hash),
        rm.combat
            .as_ref()
            .map(|c| sts2_mcts::values::rng_fingerprint(c).to_vec()),
        format!("{:?}", rm.run_state.relic_grab_bag_by_rarity),
        format!("{rm:?}"),
    )
}

#[test]
fn r6_reseed_combat_is_the_fight_reseed() {
    let (mut fights, mut others) = (0, 0);
    for (n, mode) in [GameMode::Standard, GameMode::Dread].into_iter().cycle().take(6).enumerate() {
        let cfg = RunConfig {
            seed: format!("EXITR6{n}"),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let (mut host, mut rm) = Host::new_run_after_mode(Default::default(), &cfg, mode).unwrap();
        for step in 0..400u64 {
            let f = host.observe(&mut rm, step > 0).unwrap();
            if f.frame.header[crate::ad_search::hdr::DONE] != 0 {
                break;
            }
            if step % 3 == 0 {
                if rm.combat.as_ref().is_some_and(|c| !c.is_over) {
                    fights += 1;
                } else {
                    others += 1;
                }
                for seed in [1u32, 2, 0xDEAD_BEEF, u32::MAX] {
                    let mut a = rm.clone();
                    let mut b = rm.clone();
                    reseed(&mut a, seed);
                    legacy_reseed(&mut b, seed);
                    assert_eq!(fingerprint(&a), fingerprint(&b), "{mode:?} run {n} step {step} seed {seed}");
                }
            }
            let i = pick(&f, &host, step ^ (n as u64) << 32);
            host.step(&mut rm, i).unwrap();
        }
    }
    assert!(fights >= 60 && others >= 30, "fights {fights}, others {others}");
}
