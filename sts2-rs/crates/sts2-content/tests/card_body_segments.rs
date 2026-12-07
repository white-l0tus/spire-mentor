//! Phase 3 slice 6: the four card tails that wait on a draw run as suspending
//! card-body segments (`sts2_core::exec::BodySeg`, `Frame::CardBody` under the
//! frame drive): Decisions, Decisions' Skill pick, the draw-then-discard
//! select (Prepared, Acrobatics, Dagger Throw), Thunderclap's Vulnerable and
//! Pillage's draw loop. The unsuspended play and the Stratagem-suspended
//! draw's resume run the same segment. Under both drives every select opens
//! the same way, every answer reaches the same state, and the frame stack is
//! idle in between.

use smallvec::SmallVec;
use std::num::NonZeroU32;

use sts2_content::cards::dispatch as content_dispatch;
use sts2_content::cards::v0111::card_pod_for;
use sts2_core::cards::CardId;
use sts2_core::exec::fuzz::set_drive;
use sts2_core::potions::CharacterId;
use sts2_core::{
    Action, ChoiceKind, CombatPhase, CombatState, Creature, CreatureUid, ExecDrive, GameVersion,
    IntentHistory, MonsterId, MonsterKind, Power, PowerKind, PowerUid,
};

const V107: GameVersion = GameVersion::V0_107_1;
const V111: GameVersion = GameVersion::V0_111_0;

fn add_enemy(state: &mut CombatState, raw: u32, hp: i32) -> CreatureUid {
    let id = NonZeroU32::new(raw).expect("nz");
    state.creatures.push(Creature {
        id,
        current_hp: hp,
        max_hp: hp,
        block: 0,
        powers: SmallVec::new(),
        species: Some(MonsterKind::Nibbit),
        intent: None,
        intent_history: IntentHistory::default(),
        monster_id: MonsterId("Nibbit"),
        ai: None,
    });
    state.enemy_uids.push(CreatureUid(id));
    CreatureUid(id)
}

/// One 500-HP Nibbit (arena id 1); the player (id 2) with 5 energy in the
/// play phase.
fn fresh(version: GameVersion, character: CharacterId) -> CombatState {
    content_dispatch::ensure_installed();
    sts2_content::relics::dispatch::ensure_installed();
    let mut state = CombatState {
        game_version: version,
        ..CombatState::default()
    };
    let _ = add_enemy(&mut state, 1, 500);
    state.player.current_hp = 80;
    state.player.max_hp = 80;
    state.player.energy = 5;
    state.player.max_energy = 3;
    state.player.character = Some(character);
    let _ = state.init_player_creature();
    state.phase = CombatPhase::PlayerPlayPhase;
    state
}

fn new_card(state: &mut CombatState, id: CardId) -> sts2_core::CardUid {
    let raw = u32::try_from(state.cards.len() + 1).expect("u32");
    let uid = sts2_core::CardUid::new(raw).expect("nz");
    let mut card = card_pod_for(id, false, state.game_version).expect("spec");
    card.uid = uid;
    state.cards.push(card);
    uid
}

fn push_hand(state: &mut CombatState, id: CardId) -> u8 {
    let uid = new_card(state, id);
    state.player.hand.push(uid);
    u8::try_from(state.player.hand.len() - 1).expect("u8")
}

/// `ids` onto the draw pile (top first) or, with `suspend`, into the discard
/// pile behind Stratagem, so the card's draw reshuffles into its pick.
fn pile(state: &mut CombatState, ids: &[CardId], suspend: bool) {
    for &id in ids {
        let uid = new_card(state, id);
        if suspend {
            state.player.discard.push(uid);
        } else {
            state.player.draw.push(uid);
        }
    }
    if suspend {
        add_player_power(state, 50, PowerKind::Stratagem, 1);
    }
}

fn add_player_power(state: &mut CombatState, raw: u32, kind: PowerKind, amount: i32) {
    let pid = NonZeroU32::new(raw).expect("nz");
    state.powers.push(Power::new(pid, kind, amount));
    state.player.powers.push(PowerUid(pid));
}

fn power_on(state: &CombatState, uid: CreatureUid, kind: PowerKind) -> i32 {
    let c = state
        .creatures
        .iter()
        .find(|c| c.id == uid.0)
        .expect("creature");
    c.powers
        .iter()
        .filter_map(|p| state.powers.get_by_id(p.0))
        .filter(|p| p.kind == kind)
        .map(|p| p.amount)
        .sum()
}

/// `act` under the frame drive and the inline drive on clones of `state`:
/// both stacks idle and the two states equal. Returns the frame-drive state.
fn both(state: &CombatState, act: impl Fn(&mut CombatState)) -> CombatState {
    let mut framed = state.clone();
    set_drive(&mut framed, ExecDrive::Frames);
    let mut inline = state.clone();
    set_drive(&mut inline, ExecDrive::Inline);
    act(&mut framed);
    act(&mut inline);
    assert!(framed.exec.is_idle() && inline.exec.is_idle());
    set_drive(&mut inline, ExecDrive::Frames);
    assert!(framed == inline, "the two drives diverged");
    framed
}

/// Every select a play opens, in order: its kind and the state it is open in.
struct Played {
    selects: Vec<(ChoiceKind, CombatState)>,
    end: CombatState,
}

/// Play hand card `i` and answer every select it opens (the first legal
/// answer, or the first option naming a card in `prefer`), each step under
/// both drives.
fn play_through(state: &CombatState, i: u8, target: Option<u8>, prefer: &[CardId]) -> Played {
    let mut state = both(state, |s| {
        let _ = sts2_core::combat_loop::play_card(s, i, target);
    });
    let mut selects = Vec::new();
    while let Some(pc) = state.pending_choice.as_ref() {
        assert!(selects.len() < 12, "runaway selects");
        selects.push((pc.kind, state.clone()));
        let legal: Vec<_> = sts2_core::legal_actions(&state)
            .into_iter()
            .filter_map(|a| match a {
                Action::ResolveChoice { selection } => Some(selection),
                _ => None,
            })
            .collect();
        let preferred = prefer.iter().find_map(|&id| {
            let pos = pc.options.iter().position(|o| o.card_id == id)?;
            let pos = u8::try_from(pos).ok()?;
            legal.iter().find(|s| s.as_slice() == [pos]).cloned()
        });
        let selection = preferred
            .or_else(|| legal.first().cloned())
            .expect("an answer");
        state = both(&state, |s| {
            let _ = sts2_core::apply(
                s,
                Action::ResolveChoice {
                    selection: selection.clone(),
                },
            );
        });
    }
    Played {
        selects,
        end: state,
    }
}

fn kinds(p: &Played) -> Vec<ChoiceKind> {
    p.selects.iter().map(|(k, _)| *k).collect()
}

/// Decisions, Decisions: two Skills in hand open the pick, a lone one is
/// replayed without a prompt; unsuspended and after Stratagem's pick alike.
#[test]
fn the_decisions_segment_is_the_same_under_both_drives() {
    for version in [V107, V111] {
        for skills in [1, 2] {
            for suspend in [false, true] {
                let mut state = fresh(version, CharacterId::Regent);
                for _ in 0..skills {
                    let _ = push_hand(&mut state, CardId::DefendRegent);
                }
                pile(&mut state, &[CardId::StrikeRegent; 4], suspend);
                let i = push_hand(&mut state, CardId::DecisionsDecisions);
                let played = play_through(&state, i, None, &[]);
                let mut want = Vec::new();
                if suspend {
                    want.push(ChoiceKind::AddFromDrawToHand);
                    let (_, at) = &played.selects[0];
                    assert!(
                        at.pending_draw_resume
                            .is_some_and(|p| p.then_auto_play_skill_from_hand),
                        "{version:?} skills={skills}"
                    );
                }
                if skills > 1 {
                    want.push(ChoiceKind::AutoPlaySkillFromHand);
                }
                assert_eq!(
                    kinds(&played),
                    want,
                    "{version:?} skills={skills} suspend={suspend}"
                );
                assert!(
                    played.end.player.block > 0,
                    "{version:?} skills={skills} suspend={suspend}: the Skill was replayed"
                );
            }
        }
    }
}

/// The draw-then-discard select (Prepared, Acrobatics, Dagger Throw),
/// unsuspended and after Stratagem's pick.
#[test]
fn the_discard_segment_is_the_same_under_both_drives() {
    let cases = [
        (CardId::Prepared, None, 1),
        (CardId::Acrobatics, None, 3),
        (CardId::DaggerThrow, Some(0), 1),
    ];
    for version in [V107, V111] {
        for (card, target, drawn) in cases {
            for suspend in [false, true] {
                let mut state = fresh(version, CharacterId::Silent);
                let _ = push_hand(&mut state, CardId::StrikeSilent);
                let _ = push_hand(&mut state, CardId::DefendSilent);
                pile(
                    &mut state,
                    &[
                        CardId::Footwork,
                        CardId::Accelerant,
                        CardId::Backflip,
                        CardId::DefendSilent,
                    ],
                    suspend,
                );
                let i = push_hand(&mut state, card);
                let played = play_through(&state, i, target, &[]);
                let mut want = Vec::new();
                if suspend {
                    want.push(ChoiceKind::AddFromDrawToHand);
                    let (_, at) = &played.selects[0];
                    assert!(
                        at.pending_draw_resume
                            .is_some_and(|p| p.then_discard_from_hand == 1
                                && p.then_discard_card == Some(card)),
                        "{version:?} {card:?}"
                    );
                }
                want.push(ChoiceKind::DiscardFromHand);
                assert_eq!(
                    kinds(&played),
                    want,
                    "{version:?} {card:?} suspend={suspend}"
                );
                assert_eq!(
                    played.end.player.hand.len(),
                    2 + usize::from(suspend) + drawn - 1,
                    "{version:?} {card:?} suspend={suspend}"
                );
            }
        }
    }
}

/// Thunderclap's Vulnerable: plain (Vicious draws, nothing opens), the first
/// target's apply opening a select inside its suspended draw (the resume
/// applies the rest), and the resume's own apply suspending again (the last
/// target parks on the new draw, `carry_into_resuspended_draw`).
#[test]
fn the_thunderclap_segment_is_the_same_under_both_drives() {
    for version in [V107, V111] {
        for seekers in [0usize, 1, 2] {
            let mut state = fresh(version, CharacterId::Ironclad);
            let enemies: Vec<CreatureUid> =
                std::iter::once(CreatureUid(NonZeroU32::new(1).expect("nz")))
                    .chain(
                        (0..seekers.max(1)).map(|k| {
                            add_enemy(&mut state, 3 + u32::try_from(k).expect("u32"), 500)
                        }),
                    )
                    .collect();
            if seekers > 0 {
                add_player_power(&mut state, 50, PowerKind::Hellraiser, 1);
            }
            add_player_power(&mut state, 51, PowerKind::Vicious, 1);
            let mut ids = vec![CardId::SeekerStrike; seekers];
            ids.extend([
                CardId::Inflame,
                CardId::DefendIronclad,
                CardId::Bash,
                CardId::ShrugItOff,
            ]);
            pile(&mut state, &ids, false);
            let i = push_hand(&mut state, CardId::Thunderclap);
            let played = play_through(&state, i, None, &[CardId::Bash, CardId::ShrugItOff]);
            assert_eq!(
                played.selects.len(),
                seekers,
                "{version:?} seekers={seekers}"
            );
            for (k, (_, at)) in played.selects.iter().enumerate() {
                let owed = at
                    .pending_draw_resume
                    .map_or(0, |p| p.then_thunderclap_vulnerable);
                assert_ne!(owed, 0, "{version:?} seekers={seekers} select {k}");
                let last = enemies.last().copied().expect("an enemy");
                assert_eq!(
                    power_on(at, last, PowerKind::Vulnerable),
                    0,
                    "{version:?} seekers={seekers} select {k}: the last target waits"
                );
            }
            for &e in &enemies {
                assert_eq!(
                    power_on(&played.end, e, PowerKind::Vulnerable),
                    1,
                    "{version:?} seekers={seekers}"
                );
            }
        }
    }
}

/// Pillage's loop: unsuspended, re-entered after Stratagem's pick, and with
/// Hellraiser auto-playing a Seeker Strike the resumed loop drew (its select
/// suspends the loop's draw again).
#[test]
fn the_pillage_segment_is_the_same_under_both_drives() {
    for version in [V107, V111] {
        for (suspend, hellraiser) in [(false, false), (true, false), (true, true)] {
            let mut state = fresh(version, CharacterId::Ironclad);
            let iron_wave = new_card(&mut state, CardId::IronWave);
            state.player.draw.push(iron_wave);
            let mut rest = vec![CardId::Anger, CardId::TwinStrike, CardId::Bash];
            if hellraiser {
                add_player_power(&mut state, 52, PowerKind::Hellraiser, 1);
                rest.extend([
                    CardId::SeekerStrike,
                    CardId::Bludgeon,
                    CardId::Rampage,
                    CardId::BodySlam,
                    CardId::Breakthrough,
                ]);
            }
            pile(&mut state, &rest, suspend);
            let p = push_hand(&mut state, CardId::Pillage);
            let played = play_through(&state, p, Some(0), &[]);
            let ks = kinds(&played);
            if suspend {
                assert_eq!(
                    ks.first(),
                    Some(&ChoiceKind::AddFromDrawToHand),
                    "{version:?} hellraiser={hellraiser}"
                );
                let (_, at) = &played.selects[0];
                assert!(at.pending_draw_resume.is_some_and(|p| p.then_pillage_loop));
            } else {
                assert!(ks.is_empty(), "{version:?}: {ks:?}");
            }
            if hellraiser {
                assert!(
                    played.selects[1..]
                        .iter()
                        .any(|(_, at)| at.pending_draw_resume.is_some_and(|p| p.then_pillage_loop)),
                    "{version:?}: the resumed loop's draw suspends again: {ks:?}"
                );
            }
            assert!(played.end.pending_draw_resume.is_none(), "{version:?}");
        }
    }
}
