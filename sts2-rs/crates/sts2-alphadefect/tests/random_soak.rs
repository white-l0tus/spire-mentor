//! Random Fool runs on game build v0.115.0 with the build's reworked cards
//! in the deck, against enemies at their own HP. The player is kept alive, so
//! that fights last and every act is reached. After every decision the combat
//! must pass the engine's invariants, and no decision may be refused.
//!
//! `SOAK_RUNS=N` (default 12) sets the number of runs, `SOAK_THREADS` (4) the
//! threads.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use fool_alphadefect_adapter::{Host, RunConfig};
use sts2_content::cards::v0111::card_pod_for;
use sts2_core::cards::CardId;
use sts2_core::{GameMode, GameVersion};

const V: GameVersion = GameVersion::V0_115_0;
const MAX_STEPS: usize = 4000;

/// The Fool cards v0.115.0 changed, and the cards that feed them: arrows,
/// melodies and Sadness.
const CARDS: [CardId; 33] = [
    CardId::Anguish,
    CardId::ArrowStab,
    CardId::BlossomShot,
    CardId::ChoChorus,
    CardId::Coda,
    CardId::CompostCard,
    CardId::DislikeYouCard,
    CardId::EpicRetrieval,
    CardId::Growth,
    CardId::HarmonicShield,
    CardId::HobblingShot,
    CardId::KiVerseCard,
    CardId::LockedIn,
    CardId::LostLuteCard,
    CardId::LullabyCard,
    CardId::Nail,
    CardId::Optimism,
    CardId::ShowOffCard,
    CardId::SimpletonCard,
    CardId::SteadyCadence,
    CardId::Timber,
    CardId::TrickShot,
    CardId::TuneCard,
    CardId::TwinShot,
    CardId::ViolentChordCard,
    CardId::YahCard,
    CardId::MotifCard,
    CardId::SongPathCard,
    CardId::QuickShot,
    CardId::WahCho,
    CardId::WahChoKi,
    CardId::WahTouch,
    CardId::KiWhip,
];

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x >> 8
}

struct Done {
    steps: usize,
    floor: i32,
    over: bool,
    /// The player cannot die here, so a lost run was a stalled fight.
    stalled: bool,
    plays: BTreeMap<String, u32>,
}

fn run(n: u64) -> Result<Done, String> {
    let cfg = RunConfig {
        seed: format!("SOAK{n}"),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    };
    let mode = if n % 4 == 3 {
        GameMode::Dread
    } else {
        GameMode::Standard
    };
    let (mut host, mut rm) = Host::new_run_after_mode(Default::default(), &cfg, mode)?;
    if rm.run_state.game_version != V {
        return Err(format!("played on {:?}", rm.run_state.game_version));
    }
    let mut x = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..14 {
        let id = CARDS[next(&mut x) as usize % CARDS.len()];
        let up = next(&mut x) % 3 == 0;
        rm.run_state
            .master_deck
            .push(card_pod_for(id, up, V).expect("a card"));
    }
    let mut done = Done {
        steps: 0,
        floor: 0,
        over: false,
        stalled: false,
        plays: BTreeMap::new(),
    };
    let mut stepped = false;
    for step in 0..MAX_STEPS {
        // Back to full before every decision, so that no hit kills.
        rm.run_state.max_hp = 999;
        rm.run_state.current_hp = 999;
        if let Some(c) = rm.combat.as_mut().filter(|c| !c.is_over) {
            c.player.max_hp = 999;
            c.player.current_hp = 999;
            let me = c.player.creature_uid;
            if let Some(p) = c
                .creatures
                .iter_mut()
                .find(|p| me.is_some_and(|m| m.0 == p.id))
            {
                p.max_hp = 999;
                p.current_hp = 999;
            }
        }
        let f = host
            .observe(&mut rm, stepped)
            .map_err(|e| format!("run {n} step {step}: observe: {e}"))?;
        done.steps = step;
        done.floor = rm.run_state.total_floor;
        // The host ends a fight that stands still for `stall_turns` as a loss
        // (`RunManager::resolve_combat_fast`), which leaves no state to check.
        if let Some(c) = rm.combat.as_ref().filter(|c| !c.is_over) {
            sts2_core::invariants::check_combat_invariants(c, &format!("run {n} step {step}"))?;
        }
        if f.choices.is_empty() || f.frame.header[4] != 0 {
            done.over = true;
            done.stalled = !rm.run_state.player_won;
            break;
        }
        // The host's loop cut leaves End Turn alone of the listed choices.
        let count = f.frame.num_cands();
        // Play on while there is a card to play, more often than chance would.
        let plays: Vec<usize> = (0..count)
            .filter(|&i| {
                matches!(
                    host.actions().get(i),
                    Some(sts2_core::run_manager::RunAction::PlayCard { .. })
                )
            })
            .collect();
        let i = if !plays.is_empty() && next(&mut x) % 10 != 0 {
            plays[next(&mut x) as usize % plays.len()]
        } else {
            next(&mut x) as usize % count
        };
        if let Some(sts2_core::run_manager::RunAction::PlayCard { hand_idx, .. }) =
            host.actions().get(i)
        {
            if let Some(c) = &rm.combat {
                let uid = c.player.hand[*hand_idx];
                let id = c.cards[uid.get() as usize - 1].card_id;
                if CARDS.contains(&id) {
                    *done.plays.entry(format!("{id:?}")).or_default() += 1;
                }
            }
        }
        host.step(&mut rm, i)
            .map_err(|e| format!("run {n} step {step}: {e}"))?;
        stepped = true;
    }
    Ok(done)
}

fn env(name: &str, or: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(or)
}

#[test]
fn random_fool_runs_hold_the_invariants() {
    let runs = env("SOAK_RUNS", 12);
    let next_run = AtomicU64::new(0);
    let done = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..env("SOAK_THREADS", 4).max(1) {
            std::thread::Builder::new()
                .stack_size(16 << 20)
                .spawn_scoped(s, || {
                    // The table build is set per thread.
                    let _scope = sts2_e2e::build::Scope::enter(V);
                    loop {
                        let n = next_run.fetch_add(1, Ordering::Relaxed);
                        if n >= runs {
                            return;
                        }
                        let r = run(n);
                        done.lock().expect("no panic").push(r);
                    }
                })
                .expect("a thread");
        }
    });
    let done = done.into_inner().expect("no panic");
    let errors: Vec<&String> = done.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(errors.is_empty(), "{} failed: {errors:#?}", errors.len());
    let ok: Vec<&Done> = done.iter().filter_map(|r| r.as_ref().ok()).collect();
    let mut plays: BTreeMap<&str, u32> = BTreeMap::new();
    for d in &ok {
        for (k, n) in &d.plays {
            *plays.entry(k).or_default() += n;
        }
    }
    eprintln!(
        "{} runs, {} over ({} by a stalled fight), {} steps, mean floor {:.1}, {plays:?}",
        ok.len(),
        ok.iter().filter(|d| d.over).count(),
        ok.iter().filter(|d| d.stalled).count(),
        ok.iter().map(|d| d.steps).sum::<usize>(),
        ok.iter().map(|d| f64::from(d.floor)).sum::<f64>() / ok.len().max(1) as f64,
    );
    assert_eq!(ok.len() as u64, runs);
}
