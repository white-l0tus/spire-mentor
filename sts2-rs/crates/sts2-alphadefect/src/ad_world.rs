//! The engine's worlds for AD search ([`crate::ad_search::Worlds`]): the
//! root run copied, its hidden future redrawn, the moves taken through the
//! AlphaDefect host.
//!
//! **Reseed** ([`reseed`], C# `RunSession.Reseed` + `ReseedRewards`, the
//! original's `reseed` with `rewards`):
//! - the draw pile reshuffled and every combat stream redrawn
//!   ([`sts2_core::blindfold::blindfold_root`]: Shuffle, MonsterAi,
//!   CombatTargets, CombatCardSelection, CombatEnergyCosts, CombatOrbs,
//!   CombatCardGeneration, CombatPotionGeneration, Niche, and the engine's
//!   legacy combat stream). One difference: a card the player knows the
//!   place of (put on top) keeps it, where C# without `keep_top` shuffled
//!   it too; the frame shows those cards, so the world stays consistent
//!   with what the player sees.
//! - the player's streams redrawn: Rewards (card rarity and potion odds
//!   roll on it), Shops, Transformations, NonCombatGeneration;
//! - every relic grab-bag bucket reshuffled.
//! - left as they are, as in C#: UpFront, UnknownMapPoint,
//!   TreasureRoomRelics, and the engine's own `run_manager` stream (the
//!   encounter picks C# makes up front).
//!
//! In a fight the combat's copy of the run streams (`CombatState.run_rng`)
//! is the live one: the run's is overwritten from it when the fight ends
//! (`sts2-content` `run_bridge`), so both are reseeded.
//!
//! **Host state.** The encoder keeps per-run latches in process globals
//! ([`Globals`]); each world carries its own, put back before it steps and
//! saved after, so worlds in flight together stay apart. The root's are
//! restored when the worlds are dropped.

use std::panic::AssertUnwindSafe;

use fool_alphadefect_adapter::host::HostFrame;
use fool_alphadefect_adapter::obs::{Frame, Globals};
use fool_alphadefect_adapter::Host;
use sts2_core::run_manager::RunManager;
use sts2_core::run_rng_set::splitmix64;
use sts2_core::DotNetRng as Rng;

use crate::ad_search::Worlds;

/// Where the worlds' time goes (`STS2_AD_PROF=1`): nanoseconds and calls
/// per part, summed over the process. Off, every probe is one branch.
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    /// The parts, in [`PARTS`] order.
    pub const PARTS: [&str; 10] = [
        "clone_rm",
        "clone_host",
        "globals",
        "reseed",
        "step_play",
        "step_end_turn",
        "step_other",
        "observe",
        "clone_combat",
        "start_total",
    ];
    pub const CLONE_RM: usize = 0;
    pub const CLONE_HOST: usize = 1;
    pub const GLOBALS: usize = 2;
    pub const RESEED: usize = 3;
    pub const STEP_PLAY: usize = 4;
    pub const STEP_END: usize = 5;
    pub const STEP_OTHER: usize = 6;
    pub const OBSERVE: usize = 7;
    pub const CLONE_COMBAT: usize = 8;
    pub const START: usize = 9;

    static NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static N: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

    #[must_use]
    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("STS2_AD_PROF").is_ok_and(|v| v == "1"))
    }

    /// Run `f`, its time added to `part` when profiling.
    pub fn time<T>(part: usize, f: impl FnOnce() -> T) -> T {
        if !on() {
            return f();
        }
        let t = Instant::now();
        let out = f();
        NS[part].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        N[part].fetch_add(1, Relaxed);
        out
    }

    /// (part, total ns, calls), the counters read and zeroed.
    #[must_use]
    pub fn take() -> Vec<(&'static str, u64, u64)> {
        PARTS
            .iter()
            .enumerate()
            .map(|(i, p)| (*p, NS[i].swap(0, Relaxed), N[i].swap(0, Relaxed)))
            .collect()
    }
}

/// Redraw the hidden future of `rm` from `seed` (see the module docs).
pub fn reseed(rm: &mut RunManager, seed: u32) {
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

/// One world: a copy of the run, its host and encoder latches, the frame
/// it stands on.
pub struct World {
    rm: RunManager,
    host: Host,
    globals: Globals,
    frame: HostFrame,
    steps: usize,
}

/// The worlds of one root.
pub struct EngineWorlds<'a> {
    rm: &'a RunManager,
    host: &'a Host,
    root: Globals,
    /// Leave the hidden future as it is (the original's `--oracle`
    /// diagnostic; never a real search).
    pub oracle: bool,
}

impl<'a> EngineWorlds<'a> {
    /// The worlds of the host's position `rm` (the latches as they are now).
    #[must_use]
    pub fn new(rm: &'a RunManager, host: &'a Host) -> Self {
        Self {
            rm,
            host,
            root: Globals::save(),
            oracle: false,
        }
    }
}

impl Drop for EngineWorlds<'_> {
    fn drop(&mut self) {
        self.root.restore();
    }
}

/// Take candidate `i`, then every single-candidate frame after it, as the
/// original's `auto_single` does: the frames received, counted.
fn advance(host: &mut Host, rm: &mut RunManager, i: usize) -> Result<(HostFrame, usize), String> {
    timed_step(host, rm, i)?;
    let mut n = 1;
    loop {
        let f = prof::time(prof::OBSERVE, || host.observe(rm, true))?;
        if f.choices.len() != 1 || f.frame.header[crate::ad_search::hdr::DONE] != 0 {
            return Ok((f, n));
        }
        timed_step(host, rm, 0)?;
        n += 1;
    }
}

fn timed_step(host: &mut Host, rm: &mut RunManager, i: usize) -> Result<(), String> {
    use sts2_core::run_manager::RunAction as A;
    let part = match host.actions().get(i) {
        Some(A::EndTurn) => prof::STEP_END,
        Some(A::PlayCard { .. }) => prof::STEP_PLAY,
        _ => prof::STEP_OTHER,
    };
    prof::time(part, || host.step(rm, i))
}

fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("engine panicked".into()))
}

impl EngineWorlds<'_> {
    /// A world's host and run (to map a planned move onto its candidates).
    #[must_use]
    pub fn host_rm<'w>(&self, w: &'w World) -> (&'w Host, &'w RunManager) {
        (&w.host, &w.rm)
    }
}

impl Worlds for EngineWorlds<'_> {
    type W = World;

    fn start(&mut self, seed: u32, first: usize) -> Result<World, String> {
        prof::time(prof::START, || {
            if prof::on() {
                // What a fight-only copy would cost (measured, not used).
                let c = prof::time(prof::CLONE_COMBAT, || self.rm.combat.clone());
                drop(c);
            }
            let mut rm = prof::time(prof::CLONE_RM, || self.rm.clone());
            let mut host = prof::time(prof::CLONE_HOST, || self.host.clone());
            prof::time(prof::GLOBALS, || self.root.restore());
            if !self.oracle {
                prof::time(prof::RESEED, || reseed(&mut rm, seed));
            }
            let (frame, steps) = guarded(|| advance(&mut host, &mut rm, first))?;
            Ok(World {
                rm,
                host,
                globals: prof::time(prof::GLOBALS, Globals::save),
                frame,
                steps,
            })
        })
    }

    fn step(&mut self, w: &mut World, i: usize) -> Result<(), String> {
        prof::time(prof::GLOBALS, || w.globals.restore());
        let (frame, n) = guarded(|| advance(&mut w.host, &mut w.rm, i))?;
        w.frame = frame;
        w.steps += n;
        w.globals = prof::time(prof::GLOBALS, Globals::save);
        Ok(())
    }

    fn frame<'w>(&self, w: &'w World) -> &'w Frame {
        &w.frame.frame
    }

    fn tkey(&self, w: &World, seed: u32) -> Option<crate::ad_search::WorldKey> {
        let combat = w.rm.combat.as_ref()?;
        Some(crate::ad_search::WorldKey {
            seed,
            info: (
                sts2_core::hashing::segment_tt_hash(combat),
                crate::turn_context::TurnContext::key_of(combat),
            ),
            rng: sts2_mcts::values::rng_fingerprint(combat),
        })
    }

    fn steps(&self, w: &World) -> usize {
        w.steps
    }

    /// The engine's reduction ([`crate::ad_opt::reduce`]) where the frame is
    /// a fight decision whose candidates are the host's actions.
    fn reduce(&self, w: Option<&World>) -> Option<crate::ad_search::Reduce> {
        let (host, rm, n) = match w {
            Some(w) => (&w.host, &w.rm, Some(w.frame.frame.num_cands())),
            None => (self.host, self.rm, None),
        };
        let c = rm.combat.as_ref().filter(|c| !c.is_over)?;
        let acts = host.actions();
        if n.is_some_and(|n| n != acts.len()) {
            return None;
        }
        guarded(|| Ok(crate::ad_opt::reduce(c, acts, w.is_none()))).ok()
    }
}
