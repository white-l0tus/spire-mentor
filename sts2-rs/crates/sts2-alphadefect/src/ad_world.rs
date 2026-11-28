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
    host.step(rm, i)?;
    let mut n = 1;
    loop {
        let f = host.observe(rm, true)?;
        if f.choices.len() != 1 || f.frame.header[crate::ad_search::hdr::DONE] != 0 {
            return Ok((f, n));
        }
        host.step(rm, 0)?;
        n += 1;
    }
}

fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("engine panicked".into()))
}

impl Worlds for EngineWorlds<'_> {
    type W = World;

    fn start(&mut self, seed: u32, first: usize) -> Result<World, String> {
        let mut rm = self.rm.clone();
        let mut host = self.host.clone();
        self.root.restore();
        if !self.oracle {
            reseed(&mut rm, seed);
        }
        let (frame, steps) = guarded(|| advance(&mut host, &mut rm, first))?;
        Ok(World {
            rm,
            host,
            globals: Globals::save(),
            frame,
            steps,
        })
    }

    fn step(&mut self, w: &mut World, i: usize) -> Result<(), String> {
        w.globals.restore();
        let (frame, n) = guarded(|| advance(&mut w.host, &mut w.rm, i))?;
        w.frame = frame;
        w.steps += n;
        w.globals = Globals::save();
        Ok(())
    }

    fn frame<'w>(&self, w: &'w World) -> &'w Frame {
        &w.frame.frame
    }

    fn steps(&self, w: &World) -> usize {
        w.steps
    }
}
