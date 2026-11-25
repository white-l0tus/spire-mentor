//! A multi-hit attack keeps the damage it started with.
//!
//! C# `DamageCmd.Attack(DynamicVars.Damage.BaseValue).WithHitCount(n)` reads
//! the card's damage once. When an earlier hit kills the Magi Knight, Dampen
//! lifts (`DampenPower.AfterDeath` → `AfterRemoved` re-upgrades the cards) and
//! the resolving card is upgraded mid-attack, but the later hits still deal the
//! value read at the start. Parity ledger B18 (seed LS00105, Wah Blast).

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_content::monster_dispatch::MonsterSpawnArgs;
use sts2_content::run_bridge::spawn_roster;
use sts2_core::cards::{CardId, CardTag};
use sts2_core::combat_loop::{play_card, start_combat, start_player_turn};
use sts2_core::potions::CharacterId;
use sts2_core::{apply, Action, CombatState, GameVersion, MonsterKind, PowerKind, StepResult};

const V113: GameVersion = GameVersion::V0_113_0;

fn card(state: &mut CombatState, id: CardId, upgraded: bool) -> sts2_core::CardUid {
    let mut c = card_pod_for(id, upgraded, V113).expect("spec");
    let raw = u32::try_from(state.cards.len() + 1).expect("u32");
    c.uid = sts2_core::CardUid::new(raw).expect("nz");
    let uid = c.uid;
    state.cards.push(c);
    uid
}

#[test]
fn wah_blast_second_hit_ignores_dampen_lifting_mid_attack() {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut state = CombatState {
        game_version: V113,
        run_rng: sts2_core::run_rng_set::RunRngSet::new(7_i32),
        ..CombatState::default()
    };
    state.player.current_hp = 500;
    state.player.max_hp = 500;
    state.player.max_energy = 3;
    state.player.character = Some(CharacterId::Ironclad);
    let _ = state.init_player_creature();
    for _ in 0..15 {
        let c = card_pod_for(CardId::DefendIronclad, false, V113).expect("spec");
        let _ = state.add_card_to_draw_pile(c);
    }
    // Upgraded before the Magi Knight's Dampen: it is downgraded, then
    // re-upgraded when the knight dies.
    let blast = card(&mut state, CardId::WahBlast, true);
    state.player.exhaust.push(blast);
    let _ = spawn_roster(
        &mut state,
        &[
            (MonsterKind::MagiKnight, MonsterSpawnArgs::None, 200),
            (MonsterKind::Nibbit, MonsterSpawnArgs::None, 200),
        ],
    );
    assert_eq!(start_combat(&mut state), StepResult::Advanced);
    assert_eq!(start_player_turn(&mut state), StepResult::Advanced);
    // Turn 1: Power Shield; turn 2: Dampen.
    for _ in 0..2 {
        let _ = apply(&mut state, Action::EndTurn);
    }
    assert!(state.player_power_amount(PowerKind::Dampen) > 0);
    let upgraded = |s: &CombatState| s.cards[blast.get() as usize - 1].upgraded;
    assert!(!upgraded(&state), "Dampen downgraded the Wah Blast");

    // A Cho card this turn: Wah Blast hits twice.
    let cho = card(&mut state, CardId::ChoFirm, false);
    state.player.hand.push(cho);
    state.player.energy = 9;
    let i = u8::try_from(state.player.hand.len() - 1).expect("u8");
    let _ = play_card(&mut state, i, None);
    assert!(sts2_core::fool::played_this_turn(&state, CardTag::Cho));

    state.player.exhaust.retain(|u| *u != blast);
    state.player.hand.push(blast);
    let (magi, nibbit) = (state.enemy_uids[0], state.enemy_uids[1]);
    let hp = |s: &CombatState, u: sts2_core::CreatureUid| {
        s.creatures
            .iter()
            .find(|c| c.id == u.0)
            .map_or(0, |c| c.current_hp)
    };
    let pos = state
        .creatures
        .iter()
        .position(|c| c.id == magi.0)
        .expect("magi");
    state.creatures[pos].current_hp = 1;
    state.creatures[pos].block = 0;
    let n_pos = state
        .creatures
        .iter()
        .position(|c| c.id == nibbit.0)
        .expect("nibbit");
    state.creatures[n_pos].block = 0;
    let before = hp(&state, nibbit);
    let i = u8::try_from(state.player.hand.len() - 1).expect("u8");
    let _ = play_card(&mut state, i, None);
    assert_eq!(hp(&state, magi), 0);
    assert!(upgraded(&state), "Dampen lifted with its caster");
    assert_eq!(
        before - hp(&state, nibbit),
        2 * 14,
        "both hits deal the starting 14"
    );
}
