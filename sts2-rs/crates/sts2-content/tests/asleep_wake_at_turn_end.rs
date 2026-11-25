//! A sleeper woken by damage at the enemy turn end keeps its stunned turn.
//!
//! C# `AsleepPower.AfterDamageReceived` stuns through `CreatureCmd.Stun`, whose
//! state has `MustPerformOnceBeforeTransitioning` (`Creature.StunInternal`,
//! v0.113.1), so the next roll cannot leave it before it runs. Powdered Demise
//! (`DemisePower.AfterSideTurnEnd`) deals that damage after the enemy acted,
//! before the next intents are rolled. Parity ledger B16 (AlphaDefect RV1-style
//! seed LS00089, Lagavulin Matriarch).

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_content::monster_dispatch::MonsterSpawnArgs;
use sts2_content::run_bridge::spawn_roster;
use sts2_core::cards::CardId;
use sts2_core::combat_loop::{start_combat, start_player_turn};
use sts2_core::potions::CharacterId;
use sts2_core::{apply, Action, CombatState, GameVersion, MonsterKind, PowerKind, StepResult};

const V113: GameVersion = GameVersion::V0_113_0;

fn lagavulin() -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut state = CombatState {
        game_version: V113,
        run_rng: sts2_core::run_rng_set::RunRngSet::new(4242_i32),
        ..CombatState::default()
    };
    state.player.current_hp = 80;
    state.player.max_hp = 80;
    state.player.max_energy = 3;
    state.player.character = Some(CharacterId::Ironclad);
    let _ = state.init_player_creature();
    for _ in 0..12 {
        let card = card_pod_for(CardId::DefendIronclad, false, V113).expect("spec");
        let _ = state.add_card_to_draw_pile(card);
    }
    let _ = spawn_roster(
        &mut state,
        &[(MonsterKind::LagavulinMatriarch, MonsterSpawnArgs::None, 200)],
    );
    assert_eq!(start_combat(&mut state), StepResult::Advanced);
    assert_eq!(start_player_turn(&mut state), StepResult::Advanced);
    state
}

fn current_move(state: &CombatState) -> &'static str {
    let uid = state.enemy_uids[0];
    state
        .creatures
        .iter()
        .find(|c| c.id == uid.0)
        .and_then(|c| c.ai.as_ref())
        .map(|ai| ai.current_move().id)
        .expect("enemy AI")
}

#[test]
fn demise_wake_at_enemy_turn_end_keeps_the_stun_turn() {
    let mut state = lagavulin();
    assert_eq!(current_move(&state), "SLEEP");
    let uid = state.enemy_uids[0];
    sts2_core::card_effects::apply_power_to_creature(&mut state, uid, PowerKind::Demise, 6);
    let _ = apply(&mut state, Action::EndTurn);
    assert_eq!(current_move(&state), "WAKE_UP_MOVE");
    let _ = apply(&mut state, Action::EndTurn);
    assert_eq!(current_move(&state), "SLASH");
}
