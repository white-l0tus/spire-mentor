//! v0.113.0: `PlayerCombatState::fool` (arrows, impaled lists, melody
//! tallies, the Aim/Stretch/Quietus latches, Encore/Lullaby bookkeeping)
//! survives a `state_to_dict` -> `state_from_dict` round trip.

use smallvec::smallvec;
use sts2_core::fool::{ArrowSlot, ArrowStatus, FoolState, MelodyTurn};
use sts2_wire::emit::combat_state_to_value;
use sts2_wire::state_from_json;

fn fixture() -> serde_json::Value {
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/combat_action_ironclad.json"),
    )
    .expect("fixture");
    serde_json::from_str(&text).expect("fixture parses")
}

fn arrow(status: ArrowStatus, destroy_after_impaled: bool) -> ArrowSlot {
    ArrowSlot {
        status,
        destroy_after_impaled,
    }
}

#[test]
fn fool_state_round_trips() {
    let mut st = state_from_json(&fixture()).expect("builds");
    let card = st.player.hand[0];
    let enemy = st.enemy_uids[0];
    let round = st.round;
    let f = FoolState {
        arrows: smallvec![
            arrow(ArrowStatus::Retrieved, false),
            arrow(ArrowStatus::Away, true),
            arrow(ArrowStatus::Destroyed, false),
        ],
        impaled: smallvec![(enemy, smallvec![1, 0])],
        melody: MelodyTurn {
            stamp: Some((sts2_core::TurnStamp::new(round), true)),
            finished: [1, 2, 0],
            melody_cards_finished: 2,
            started: [1, 2, 1],
            first_started_seq: [3, 4, 0],
            lost: smallvec![],
        },
        play_seq: 7,
        open_plays: smallvec![(7, card)],
        aim_spent: None,
        stretch_latch: Some((card, 6, true)),
        stretch_last_start: 0,
        encore_plays: 2,
        last_finished_seq: 6,
        lullaby_turn: Some(sts2_core::TurnStamp::new(round)),
        lullaby_paid: 0,
        show_off: smallvec![],
        attacked_card: Some(card),
    };
    st.player.fool = Some(Box::new(f.clone()));
    let latches = sts2_core::attack::AttackLatches {
        aim: Some(5),
        aim_source: Some(card),
        quietus: true,
    };
    st.attacks.restore(1, latches, None);
    let back = state_from_json(&combat_state_to_value(&st).expect("emits")).expect("re-parses");
    assert_eq!(back.player.fool.as_deref(), Some(&f));
    assert_eq!((back.attacks.depth(), back.attacks.latches()), (1, latches));

    // v0.115.0's state rides behind those words, which it leaves as they are.
    let words = |st: &sts2_core::CombatState| {
        sts2_wire::fool_state::encode(st, st.player.fool.as_deref().expect("fool"))
    };
    let older = words(&st);
    let mut f = f;
    f.melody.lost = smallvec![sts2_core::fool::LostMelodies {
        first_started_seq: [1, 2, 3],
        end_seq: 5,
    }];
    f.lullaby_paid = 0b11;
    let mut show_off = sts2_core::Power::new(
        std::num::NonZeroU32::new(9_002).expect("nz"),
        sts2_core::PowerKind::ShowOff,
        3,
    );
    show_off.counter = i32::try_from(card.0.get()).expect("small uid");
    st.powers.push(show_off);
    st.player.powers.push(sts2_core::PowerUid(show_off.id));
    let power = show_off.id;
    f.show_off = smallvec![sts2_core::fool::ShowOffShot {
        power,
        source: card,
        command_depth: 1,
    }];
    st.player.fool = Some(Box::new(f.clone()));
    assert_eq!(words(&st)[..older.len()], older[..]);
    let back = state_from_json(&combat_state_to_value(&st).expect("emits")).expect("re-parses");
    // The rebuild gives the power an id of its own.
    let rebuilt = back.player.fool.as_deref().expect("fool");
    assert_eq!(rebuilt.show_off.len(), 1);
    let p = rebuilt.show_off[0].power;
    assert_eq!(
        back.powers.get_by_id(p).map(|p| p.kind),
        Some(sts2_core::PowerKind::ShowOff)
    );
    f.show_off[0].power = p;
    assert_eq!(rebuilt, &f);
}

#[test]
fn no_fool_state_emits_nothing() {
    let st = state_from_json(&fixture()).expect("builds");
    assert!(st.player.fool.is_none());
    let v = combat_state_to_value(&st).expect("emits");
    assert!(v.get("fool_state").is_none());
    assert!(state_from_json(&v)
        .expect("re-parses")
        .player
        .fool
        .is_none());
}

#[test]
fn a_bad_fool_state_is_a_schema_error() {
    for bad in [
        serde_json::json!("x"),
        serde_json::json!([99]),
        serde_json::json!([1, 5]),
    ] {
        let mut v = fixture();
        v["fool_state"] = bad;
        assert!(state_from_json(&v).is_err(), "{v}");
    }
}

/// The workbench draws the quiver and the arrows stuck in each enemy from
/// `arrow_view`, and the Impaled badge from `display_amount`, which must be
/// the C# `ImpaledPower.DisplayAmount` (HitCounter), not the amount (1).
#[test]
fn arrow_view_and_impaled_display_amount() {
    use sts2_core::{Power, PowerKind, PowerUid};
    let mut st = state_from_json(&fixture()).expect("builds");
    let enemy = st.enemy_uids[0];
    st.player.fool = Some(Box::new(FoolState {
        arrows: smallvec![
            arrow(ArrowStatus::Away, false),
            arrow(ArrowStatus::Retrieved, false),
            arrow(ArrowStatus::Away, false),
        ],
        impaled: smallvec![(enemy, smallvec![0, 2])],
        ..FoolState::default()
    }));
    let pid = std::num::NonZeroU32::new(9_001).expect("nz");
    let mut p = Power::new(pid, PowerKind::Impaled, 1);
    p.counter = 2;
    st.powers.push(p);
    let c = st
        .creatures
        .iter_mut()
        .find(|c| c.id == enemy.0)
        .expect("enemy");
    c.powers.push(PowerUid(pid));

    let v = combat_state_to_value(&st).expect("emits");
    let words: Vec<i64> = v["fool_state"]
        .as_array()
        .expect("fool_state")
        .iter()
        .map(|w| w.as_i64().expect("int"))
        .collect();
    let av = sts2_wire::fool_state::arrow_view(&words).expect("arrow view");
    assert_eq!(av.arrows, vec![1, 0, 1]);
    assert_eq!(av.impaled, vec![(0, 2)]);

    let impaled = v["encounter"][0]["powers"]
        .as_array()
        .expect("powers")
        .iter()
        .find(|p| p["name"] == "IMPALED")
        .expect("impaled power");
    assert_eq!(impaled["amount"], 1);
    assert_eq!(impaled["display_amount"], 2);
}
