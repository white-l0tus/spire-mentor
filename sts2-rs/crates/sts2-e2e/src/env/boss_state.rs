//! Same-engine, standalone Fool A10 entry. Store the run immediately before the
//! move into boss one. Normal combat setup recreates its opening hand and intents.
use super::{new_run_for, ApplyKind, Driver, E2eEnv, Step};
use ciborium::Value;
use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io::Read};
use sts2_core::{dotnet_rng::Rng, potions::CharacterId, run_manager::RunManager, GameVersion};

type Result<T> = std::result::Result<T, String>;
type Fields = BTreeMap<String, Value>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    version: u8,
    engine: [String; 3],
    seed: i64,
    col: i32,
    strict: bool,
    steps: u64,
    max_steps: u64,
    rows: usize,
    fights: usize,
    grant_picked: i64,
    fields: Fields,
    visits: Vec<u32>,
    pin_seed: Option<i32>,
    cursors: Vec<(Option<u64>, u32)>,
    maps: Vec<(i32, u64, u32)>,
}

fn stamps() -> [String; 3] {
    [sts2_core::SRC_HASH, sts2_content::SRC_HASH, crate::SRC_HASH].map(str::to_owned)
}
fn template(seed: i64) -> Result<RunManager> {
    if !(0..1_i64 << 31).contains(&seed) {
        return Err("invalid run seed".into());
    }
    let mut rm = new_run_for(seed, CharacterId::Fool, 10);
    rm.debug_park_at_act_entrance(3, 0)?;
    // Resolve the display, encounter, and monster from this run's generated content.
    sts2_content::run_callbacks::pre_roll_act_boss(&mut rm.run_state);
    sts2_content::run_callbacks::repin_act_boss_from_generated(&mut rm.run_state);
    Ok(rm)
}
macro_rules! run_fields {
    ($m:ident) => {
        $m!(
            current_room,
            current_hp,
            max_hp,
            gold,
            max_potion_slots,
            potions,
            potion_slot_indices,
            relics,
            relic_counters,
            wax_relics,
            melted_relics,
            last_obtained_relic,
            wuppy_max_hp,
            master_deck,
            card_shop_removals_used,
            act_floor,
            total_floor,
            visited_map_coords,
            map_point_history,
            monster_combats_this_act,
            elite_combats_this_act,
            rest_site_taken,
            current_encounter_idx,
            current_event,
            visited_event_ids,
            card_rarity_odds,
            potion_reward_odds,
            unknown_map_point_odds,
            pael_state,
            paels_tooth_stored,
            current_act_map,
            spoils_quest_coord,
            fur_coat_act_index,
            winged_boots_off_path_used,
            potions_overflow_dropped,
            relic_grab_bag,
            relic_grab_bag_by_rarity,
            relic_grab_bag_fallback,
            shared_relic_grab_bag_by_rarity,
            boss_relic_pool,
            last_combat_gold_proportion,
            dusty_tome_setup_card,
            combat_gold_bounds_override,
            pending_extra_reward_gold
        );
    };
}
macro_rules! streams {
    ($m:ident) => {
        $m!(
            up_front,
            shuffle,
            unknown_map_point,
            combat_card_generation,
            combat_potion_generation,
            combat_card_selection,
            combat_energy_costs,
            combat_targets,
            monster_ai,
            niche,
            combat_orbs,
            treasure_room,
            run_manager,
            rewards,
            shops,
            transformations,
            non_combat_generation
        );
    };
}
fn rng(seed: u64, count: u32) -> Result<Rng> {
    if count > 10_000_000 {
        return Err("invalid RNG counter".into());
    }
    let mut r = Rng::from_seed(seed);
    r.fast_forward_counter(count);
    Ok(r)
}
impl Checkpoint {
    fn rebuild(&self) -> Result<RunManager> {
        let mut rm = template(self.seed)?;
        let s = &mut rm.run_state;
        macro_rules! read {
            ($($field:ident),*) => {$(
                if let Some(v) = self.fields.get(stringify!($field)) {
                    s.$field = v.deserialized().map_err(err)?;
                }
            )*};
        }
        run_fields!(read);
        if self.visits.len() != s.acts.len() {
            return Err("invalid act count".into());
        }
        for (act, v) in s.acts.iter_mut().zip(&self.visits) {
            act.events_visited = *v;
        }
        match self.pin_seed {
            None => s.pinned_act_boss = None,
            Some(seed) => {
                s.pinned_act_boss
                    .as_mut()
                    .ok_or("missing boss pin")?
                    .per_encounter_seed = seed;
            }
        }
        let mut cursors = self.cursors.iter().copied();
        macro_rules! read_rng {
            ($($field:ident),*) => {$(
                let (seed, count) = cursors.next().ok_or("missing RNG stream")?;
                s.rng.$field = rng(seed.unwrap_or(s.rng.$field.seed()), count)?;
            )*};
        }
        streams!(read_rng);
        if cursors.next().is_some() {
            return Err("unexpected RNG stream".into());
        }
        s.rng.map_rngs.clear();
        for &(act, seed, count) in &self.maps {
            *s.rng.map_rng(act) = rng(seed, count)?;
        }
        Ok(rm)
    }
}

/// Capture after the driver has exposed the map move, before applying it.
/// The source run stays playable. Refuses any state this format cannot reproduce.
pub fn serialize(
    rm: &RunManager,
    driver: &Driver,
    action: &serde_json::Value,
    kind: ApplyKind,
) -> Result<Box<[u8]>> {
    let ApplyKind::Run { strict } = kind else {
        return Err("expected a map move".into());
    };
    let s = &rm.run_state;
    if !rm.is_boss_checkpoint_boundary()
        || s.act_index != 3
        || s.character_id != CharacterId::Fool
        || s.ascension_level != 10
        || s.game_version != GameVersion::V0_113_0
        || action["action"] != "move"
        || driver.terminal.is_some()
    {
        return Err(format!(
            "expected Fool A10 at a map move, got {:?} act={} {:?} A{} {:?} action={action}",
            rm.phase(),
            s.act_index,
            s.character_id,
            s.ascension_level,
            s.game_version
        ));
    }
    let col = action["col"]
        .as_i64()
        .and_then(|x| i32::try_from(x).ok())
        .ok_or("invalid map column")?;
    let _scope = crate::build::Scope::enter(GameVersion::V0_113_0);
    let base = template(driver.seed)?;
    let mut fields = Fields::new();
    macro_rules! save {
        ($($field:ident),*) => {$(
            if !s.$field.eq(&base.run_state.$field) {
                fields.insert(stringify!($field).into(), Value::serialized(&s.$field).map_err(err)?);
            }
        )*};
    }
    run_fields!(save);
    let mut cursors = Vec::new();
    macro_rules! save_rng {
        ($($field:ident),*) => {$(
            let stream = &s.rng.$field;
            let changed_seed = (stream.seed() != base.run_state.rng.$field.seed()).then_some(stream.seed());
            cursors.push((changed_seed, stream.counter()));
        )*};
    }
    streams!(save_rng);
    let ck = Checkpoint {
        version: 1,
        engine: stamps(),
        seed: driver.seed,
        col,
        strict,
        steps: driver.steps,
        max_steps: driver.max_steps,
        rows: driver.rows,
        fights: driver.fights,
        grant_picked: driver.grant_picked,
        fields,
        visits: s.acts.iter().map(|a| a.events_visited).collect(),
        pin_seed: s.pinned_act_boss.as_ref().map(|p| p.per_encounter_seed),
        cursors,
        maps: s
            .rng
            .map_rngs
            .iter()
            .map(|(&a, r)| (a, r.seed(), r.counter()))
            .collect(),
    };
    let rebuilt = ck.rebuild()?;
    if rebuilt.run_state != *s {
        let a = format!("{s:#?}");
        let b = format!("{:#?}", rebuilt.run_state);
        let diff = a
            .lines()
            .zip(b.lines())
            .enumerate()
            .find(|(_, (x, y))| x != y);
        return Err(format!("unrepresented run-state difference: {diff:?}"));
    }
    // A map screen can retain the completed previous combat. The boss move
    // replaces it. Verify that doing so recreates every live combat field.
    let mut original = rm.clone();
    let mut check = rebuilt;
    let mut d = driver.clone();
    d.apply(&mut original, action, kind)?;
    let mut fresh = Driver::new(driver.seed);
    fresh.apply(&mut check, action, kind)?;
    if !original.run_state.awaiting_second_boss()
        || check.run_state != original.run_state
        || check.combat != original.combat
    {
        return Err("boss transition differs after reconstruction".into());
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
    ciborium::into_writer(&ck, &mut enc).map_err(err)?;
    enc.finish().map(Vec::into_boxed_slice).map_err(err)
}

/// Construct the playable boss entry from a compact blob with no pre-boss action replay.
pub fn restore(bytes: &[u8]) -> Result<(E2eEnv, Step)> {
    let mut env = restore_entry(bytes)?;
    let _scope = crate::build::Scope::enter(GameVersion::V0_113_0);
    let step = env.run_to_decision();
    Ok((env, step))
}

/// Restore the room before the policy driver consumes forced combat actions.
pub fn restore_entry(bytes: &[u8]) -> Result<E2eEnv> {
    let mut raw = Vec::new();
    ZlibDecoder::new(bytes)
        .take(1_048_577)
        .read_to_end(&mut raw)
        .map_err(err)?;
    if raw.len() > 1_048_576 {
        return Err("oversized boss checkpoint".into());
    }
    let ck: Checkpoint = ciborium::from_reader(&raw[..]).map_err(err)?;
    if ck.version != 1 || ck.engine != stamps() {
        return Err("incompatible boss checkpoint".into());
    }
    let _scope = crate::build::Scope::enter(GameVersion::V0_113_0);
    let rm = ck.rebuild()?;
    let mut env = E2eEnv::over_run(rm, ck.seed);
    env.drv.steps = ck.steps;
    env.drv.max_steps = ck.max_steps;
    env.drv.rows = ck.rows;
    env.drv.fights = ck.fights;
    env.drv.grant_picked = ck.grant_picked;
    env.drv.apply(
        &mut env.rm,
        &serde_json::json!({"action":"move","col":ck.col}),
        ApplyKind::Run { strict: ck.strict },
    )?;
    if !env.rm.run_state.awaiting_second_boss() {
        return Err("move did not enter the first boss".into());
    }
    Ok(env)
}
