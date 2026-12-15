//! The Silent on v0.115.0 through the live advisor's brain: one run's
//! requests as the mod sends them, answered by the policy alone.
//!
//! `tests/fixtures/silent_v0115_requests.jsonl` (`examples/fidelity.rs
//! --character silent --fight board --dump`, seed LS00101): Neow, the map,
//! a fight's first board and the one its Survivor is played from, Survivor's
//! discard, the card reward, a campfire, its upgrade screen, a shop, and a
//! chest added by hand. From the map on the run holds Neow's Sacrifice,
//! which has no combat side and once cost the brain every fight of the run.
//!
//! The model is not in the repository: `STS2_SILENT_MODEL` names the `.onnx`
//! for the test that reads it, and the routing test stands a tiny graph of
//! the same inputs in for it.

#[path = "support/signature_onnx.rs"]
mod signature_onnx;

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::model::Model;

const REQUESTS: &str = include_str!("fixtures/silent_v0115_requests.jsonl");

fn requests() -> Vec<Value> {
    REQUESTS
        .lines()
        .map(|l| serde_json::from_str(l).expect("a request"))
        .collect()
}

/// The brain's answer to each request in order, with its surface.
fn answers(brain: &AlphaDefect) -> Vec<(String, Value, Value)> {
    let names = Names::default();
    requests()
        .into_iter()
        .map(|state| {
            let advice_for = state["advice_for"]
                .as_str()
                .expect("advice_for")
                .to_string();
            assert!(brain.plays(&state), "{advice_for}");
            let ctx = Context {
                names: &names,
                cfg: None,
                mirror: None,
                session: None,
                sims: None,
            };
            let advice = brain
                .advise(&state, &advice_for, ctx, &mut Vec::new())
                .unwrap_or_else(|e| panic!("{advice_for}: {e}"));
            if let Some((pick, read)) = brain.last() {
                assert!(
                    read.out.logits.iter().all(|x| x.is_finite()) && read.out.value.is_finite(),
                    "{advice_for}"
                );
                let top = pick.probs.iter().copied().fold(0.0, f64::max);
                assert_eq!(pick.probs[pick.best], top, "{advice_for}: greedy");
            }
            (advice_for, state, advice)
        })
        .collect()
}

/// Nothing but the policy had a part in `advice`.
fn assert_policy_only(surface: &str, advice: &Value) {
    for k in ["rules", "rule", "search"] {
        assert!(advice.get(k).is_none_or(Value::is_null), "{surface}: {k}");
    }
    assert!(advice["best"].is_object(), "{surface}: {advice}");
}

/// Whether the environment leaves the defaults alone.
fn default_switches() -> bool {
    std::env::vars().all(|(k, _)| !k.starts_with("STS2_RULES") && k != "STS2_AD_SEARCH")
}

/// A directory of its own, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("sts2ad-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the directory");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_silent_model_plays_the_silent_alone_by_its_policy() {
    if !default_switches() {
        eprintln!("skipped: the environment turns rules or the search on");
        return;
    }
    let dir = TempDir::new("silent-live");
    let graph = signature_onnx::write(signature_onnx::Graph::DcTc);
    let path = dir.0.join("silent_v1.onnx");
    std::fs::copy(graph.path(), &path).expect("the model");
    let brain = AlphaDefect::new(path);
    assert_eq!(
        brain.capabilities(&mut Vec::new()),
        [json!({"character": "Silent", "game_version": "v0.115.0"})]
    );
    for (character, build, plays) in [
        ("SILENT", "v0.115.0", true),
        ("SILENT", "v0.114.0", false),
        ("FOOL", "v0.115.0", false),
        ("FOOL", "v0.114.0", false),
        ("IRONCLAD", "v0.115.0", false),
    ] {
        let state = json!({"run_state": {"character": character}, "game_version": build});
        assert_eq!(brain.plays(&state), plays, "{character} {build}");
    }
    // A model that asks for the tactical block is fed it: the frame lane,
    // whose frames carry none, stays off.
    let model = brain.model(&mut Vec::new()).expect("the model");
    assert!(model.tactical_calc());
    assert_eq!(brain.frame_lane(), None);
    for (surface, _, advice) in answers(&brain) {
        assert_policy_only(&surface, &advice);
        assert_eq!(advice["model"], "alphadefect-silent-v1", "{surface}");
        let note = advice["note"].as_str().expect("a note");
        assert!(note.starts_with("AlphaDefect v1 (policy only)"), "{note}");
    }
}

#[test]
fn the_silents_model_answers_every_screen() {
    let Some(path) = std::env::var_os("STS2_SILENT_MODEL") else {
        eprintln!("skipped: STS2_SILENT_MODEL is not set");
        return;
    };
    assert!(default_switches(), "unset STS2_RULES* and STS2_AD_SEARCH");
    let path = Path::new(&path);
    let model = Model::load(path).expect("the model loads");
    assert!(model.tactical_calc());
    let version = path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("silent_"))
        .expect("silent_<version>.onnx");
    let brain = AlphaDefect::new(path.to_path_buf());
    let mut seen = Vec::new();
    for (surface, state, advice) in answers(&brain) {
        assert_policy_only(&surface, &advice);
        assert_eq!(advice["model"], format!("alphadefect-silent-{version}"));
        let e = &advice["estimate"];
        eprintln!("{surface}: {} | {} | {e}", advice["best"], advice["note"]);
        let num = |k: &str| {
            e[k].as_f64()
                .filter(|x| x.is_finite())
                .unwrap_or_else(|| panic!("{surface}: estimate.{k}: {e}"))
        };
        assert!((0.0..1.0).contains(&num("p_run")) && num("p_run") > 0.0);
        assert!((0.0..=1.0).contains(&num("p_run_hazard")));
        assert!((1.0..=60.0).contains(&num("expected_floor")));
        num("v_pub");
        for k in ["act1_boss", "act2_boss", "act3_boss1", "win"] {
            let p = e["milestones"][k].as_f64().expect("a milestone");
            assert!((0.0..=1.0).contains(&p), "{surface}: {k}");
        }
        assert_eq!(e["milestones"]["win"], e["p_run"]);
        // The fight heads are read in a fight only, but always stated.
        let fight = surface == "combat_action" || state["combat"].is_object();
        for k in ["p_fight", "hp_loss_mean"] {
            assert_eq!(e[k].is_f64(), fight, "{surface}: {k}");
            assert!(e.get(k).is_some(), "{surface}: {k}");
        }
        seen.push(surface);
    }
    seen.sort();
    seen.dedup();
    assert_eq!(
        seen,
        [
            "card_reward",
            "card_select",
            "combat_action",
            "event",
            "map_select",
            "rest_site",
            "shop",
            "treasure"
        ]
    );
}

/// A brain on the tiny graph, whose reads are sums of its inputs.
fn tiny_brain(name: &str) -> (TempDir, AlphaDefect) {
    let dir = TempDir::new(name);
    let graph = signature_onnx::write(signature_onnx::Graph::DcTc);
    let path = dir.0.join("silent_v1.onnx");
    std::fs::copy(graph.path(), &path).expect("the model");
    let brain = AlphaDefect::new(path);
    (dir, brain)
}

fn ask(brain: &AlphaDefect, state: &Value) -> Result<Value, String> {
    let names = Names::default();
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    let surface = state["advice_for"].as_str().expect("advice_for");
    brain
        .advise(state, surface, ctx, &mut Vec::new())
        .map_err(|e| e.to_string())
}

fn card(id: &str) -> Value {
    json!({"id": id, "name": id, "type": "Skill", "upgrade_level": 0, "base_cost": 1,
           "cost": 1, "effective_cost": 1, "stats": {"damage": 0, "block": 0}})
}

fn pile(name: &str, ids: &[&str]) -> Value {
    let cards: Vec<Value> = ids.iter().map(|id| card(id)).collect();
    json!({"type": name, "count": cards.len(), "cards": cards})
}

/// The fixture's fight turn with `hand`, `draw`, `discard` and `play` piles
/// (the `alphadefect` block names the recorded cards: left out).
fn turn(hand: &[&str], draw: &[&str], discard: &[&str], play: &[&str]) -> Value {
    let mut b = requests()
        .into_iter()
        .filter(|r| r["advice_for"] == "combat_action")
        .nth(1)
        .expect("a fight turn");
    b.as_object_mut().expect("object").remove("alphadefect");
    b["hand"] = pile("Hand", hand)["cards"].clone();
    b["draw_pile"] = pile("Draw", draw);
    b["discard_pile"] = pile("Discard", discard);
    b["play_pile"] = pile("Play", play);
    b
}

/// The select the mod sends on the fight `board`.
fn select(board: &Value, offered: &[&str], source: Option<(&str, &str)>) -> Value {
    let mut m = json!({"advice_for": "card_select", "min_select": 1, "max_select": 1,
                       "cancelable": false});
    for k in [
        "seed",
        "act",
        "floor",
        "game_version",
        "player_count",
        "run_state",
        "rng",
        "current_room",
    ] {
        m[k] = board[k].clone();
    }
    m["cards"] = pile("", offered)["cards"].clone();
    for (i, c) in m["cards"]
        .as_array_mut()
        .expect("cards")
        .iter_mut()
        .enumerate()
    {
        c["index"] = json!(i);
    }
    m["source_model"] = json!(source.map(|s| s.0));
    m["source_kind"] = json!(source.map(|s| s.1));
    m["combat"] = board.clone();
    m
}

/// `advice` picks one of `n` offered cards, opened by `opener`.
fn assert_picks(advice: &Value, n: usize, opener: &str) {
    assert_policy_only(opener, advice);
    assert_eq!(advice["opened_by"], opener, "{advice}");
    let best = advice["best"]["index"].as_u64().expect("an index");
    assert!(best < n as u64, "{advice}");
    assert_eq!(advice["options"].as_array().expect("options").len(), n);
}

/// Choices Paradox and Toolbox offer their cards as the fight starts, before
/// any fight turn was asked about: the select's own board is the fight.
#[test]
fn a_combat_start_offer_is_answered_on_its_own_board() {
    let (_dir, brain) = tiny_brain("silent-start");
    let hand = [
        "STRIKE_SILENT",
        "DEFEND_SILENT",
        "SURVIVOR",
        "NEUTRALIZE",
        "DEFEND_SILENT",
    ];
    let offer = [
        "BACKFLIP",
        "DAGGER_SPRAY",
        "PREPARED",
        "ACROBATICS",
        "POISONED_STAB",
    ];
    let mut board = turn(&hand, &["STRIKE_SILENT", "STRIKE_SILENT"], &[], &[]);
    board["round"] = json!(1);
    let relics = board["run_state"]["relics"].as_array_mut().expect("relics");
    relics.push(json!({"id": "CHOICES_PARADOX", "is_used_up": false, "status": "Normal"}));
    let hook = "hook:AddGeneratedRetainedToHand";
    for source in [Some(("CHOICES_PARADOX", "relic")), None] {
        let advice = ask(&brain, &select(&board, &offer, source)).expect("an answer");
        assert_picks(&advice, 5, hook);
    }
    // A relic nobody holds opened nothing: no guess.
    let three = &offer[..3];
    assert!(ask(&brain, &select(&board, three, None)).is_err());

    let relics = board["run_state"]["relics"].as_array_mut().expect("relics");
    relics.push(json!({"id": "TOOLBOX", "is_used_up": false, "status": "Normal"}));
    // The choose-a-card screen comes in the card reward's dialect.
    let mut m = select(&board, three, Some(("TOOLBOX", "relic")));
    m["advice_for"] = json!("card_reward");
    m["surface"] = json!("choose_a_card");
    m["can_skip"] = json!(false);
    let advice = ask(&brain, &m).expect("an answer");
    assert_picks(&advice, 3, "hook:AddGeneratedToHand");
}

/// Prepared draws, then asks for a discard: the game drew another card than
/// the replay from the last board does, and the select is read on its own
/// board instead.
#[test]
fn a_select_after_a_draw_stands_on_the_cards_the_game_drew() {
    let (_dir, brain) = tiny_brain("silent-drawn");
    let before = turn(
        &["PREPARED", "DEFEND_SILENT"],
        &[
            "STRIKE_SILENT",
            "NEUTRALIZE",
            "SURVIVOR",
            "BACKFLIP",
            "ACROBATICS",
        ],
        &[],
        &[],
    );
    ask(&brain, &before).expect("the turn");
    let draw = [
        "STRIKE_SILENT",
        "NEUTRALIZE",
        "SURVIVOR",
        "BACKFLIP",
        "ACROBATICS",
    ];
    for drawn in draw {
        let left: Vec<&str> = draw.into_iter().filter(|c| *c != drawn).collect();
        let hand = ["DEFEND_SILENT", drawn];
        let board = turn(&hand, &left, &[], &["PREPARED"]);
        for source in [Some(("PREPARED", "card")), None] {
            let m = select(&board, &hand, source);
            let advice = ask(&brain, &m).unwrap_or_else(|e| panic!("{drawn}: {e}"));
            assert_picks(&advice, 2, "card:PREPARED");
            let (_, read) = brain.last().expect("a read");
            assert_eq!(read.kind, "CardSelect");
        }
    }
}

/// Survivor discards a Sly Prepared, whose own draw and discard open while
/// Survivor still resolves: the second select is answered by itself, and
/// the first one's plan ends with its own pick.
#[test]
fn a_select_another_selects_pick_opened_is_answered() {
    let (_dir, brain) = tiny_brain("silent-chain");
    let draw = ["STRIKE_SILENT", "NEUTRALIZE", "BACKFLIP"];
    let hand = ["DEFEND_SILENT", "PREPARED", "STRIKE_SILENT"];
    let before = turn(
        &["SURVIVOR", "DEFEND_SILENT", "PREPARED", "STRIKE_SILENT"],
        &draw,
        &[],
        &[],
    );
    ask(&brain, &before).expect("the turn");
    let first = select(
        &turn(&hand, &draw, &[], &["SURVIVOR"]),
        &hand,
        Some(("SURVIVOR", "card")),
    );
    let advice = ask(&brain, &first).expect("the first select");
    assert_picks(&advice, 3, "card:SURVIVOR");
    // Asked again, the same answer.
    assert_eq!(ask(&brain, &first).expect("again")["best"], advice["best"]);
    for drawn in draw {
        let left: Vec<&str> = draw.into_iter().filter(|c| *c != drawn).collect();
        let hand = ["DEFEND_SILENT", "STRIKE_SILENT", drawn];
        // The mod's board names both cards in play, or the outer one only.
        for play in [&["SURVIVOR", "PREPARED"][..], &["SURVIVOR"]] {
            let board = turn(&hand, &left, &[], play);
            let m = select(&board, &hand, Some(("PREPARED", "card")));
            let advice = ask(&brain, &m).unwrap_or_else(|e| panic!("{drawn} {play:?}: {e}"));
            assert_picks(&advice, 3, "card:PREPARED");
        }
    }
}

/// A discard of two is one plan: the mod's ask after the first pick, with
/// its count or (while the select may not stop yet) without one, gets the
/// plan's second card.
#[test]
fn a_pick_of_two_continues_its_plan_with_and_without_a_count() {
    let (_dir, brain) = tiny_brain("silent-two");
    let hand = ["DEFEND_SILENT", "STRIKE_SILENT", "NEUTRALIZE", "BACKFLIP"];
    let before = turn(
        &[
            "HIDDEN_DAGGERS",
            "DEFEND_SILENT",
            "STRIKE_SILENT",
            "NEUTRALIZE",
            "BACKFLIP",
        ],
        &["STRIKE_SILENT"],
        &[],
        &[],
    );
    ask(&brain, &before).expect("the turn");
    let board = turn(&hand, &["STRIKE_SILENT"], &[], &["HIDDEN_DAGGERS"]);
    let mut m = select(&board, &hand, Some(("HIDDEN_DAGGERS", "card")));
    m["min_select"] = json!(2);
    m["max_select"] = json!(2);
    let first = ask(&brain, &m).expect("the select");
    assert_picks(&first, 4, "card:HIDDEN_DAGGERS");
    let planned: Vec<usize> = first["options"]
        .as_array()
        .expect("options")
        .iter()
        .filter(|o| o["is_best"] == true)
        .map(|o| o["index"].as_u64().expect("index") as usize)
        .collect();
    assert_eq!(planned.len(), 2, "{first}");
    let taken = first["best"]["index"].as_u64().expect("index") as usize;
    let second = hand[*planned.iter().find(|&&i| i != taken).expect("another")];
    let rest: Vec<&str> = (0..4).filter(|&i| i != taken).map(|i| hand[i]).collect();
    for count in [None, Some(1)] {
        let mut again = select(&board, &rest, Some(("HIDDEN_DAGGERS", "card")));
        again["min_select"] = json!(2);
        again["max_select"] = json!(2);
        if let Some(n) = count {
            again["selected_count"] = json!(n);
        }
        let advice = ask(&brain, &again).expect("the second pick");
        assert_eq!(advice["best"]["label"], second, "{count:?}: {advice}");
        assert_eq!(advice["estimate"], first["estimate"]);
    }
}

/// A Lizard Tail that has revived you is read as spent, in a fight and out
/// of it: the frames tell it from a fresh one by its record alone.
#[test]
fn a_spent_lizard_tail_is_read_as_spent() {
    let with_tail = |mut state: Value, used: bool| {
        let relics = state["run_state"]["relics"].as_array_mut().expect("relics");
        let status = if used { "Disabled" } else { "Normal" };
        relics.push(json!({"id": "LIZARD_TAIL", "is_used_up": used, "status": status}));
        state
    };
    for surface in ["combat_action", "map_select", "card_reward", "rest_site"] {
        let mut state = requests()
            .into_iter()
            .find(|r| r["advice_for"] == surface)
            .expect("a request");
        state.as_object_mut().expect("object").remove("alphadefect");
        let read = |used: bool| {
            let (_dir, brain) = tiny_brain(&format!("silent-tail-{surface}-{used}"));
            ask(&brain, &with_tail(state.clone(), used)).expect("an answer");
            if surface == "combat_action" {
                let (rm, _) = brain.last_fight().expect("the fight");
                let c = rm.combat.as_ref().expect("a fight");
                let tail = c
                    .relics
                    .iter()
                    .find(|r| r.kind == sts2_core::RelicKind::LizardTail)
                    .expect("the tail");
                assert_eq!(tail.counter, i32::from(used));
            }
            brain.last().expect("a read").1.frame
        };
        let (fresh, spent) = (read(false), read(true));
        assert_eq!(fresh.ti.len(), spent.ti.len());
        let moved = fresh
            .ti
            .iter()
            .zip(&spent.ti)
            .filter(|(a, b)| a != b)
            .count()
            + fresh
                .tf
                .iter()
                .zip(&spent.tf)
                .filter(|(a, b)| a != b)
                .count();
        assert!((1..=4).contains(&moved), "{surface}: {moved} values moved");
    }
}

/// The value the model gives the run moves with a spent Lizard Tail, and a
/// map with one way on states the estimate of the floor the run stands on.
#[test]
fn the_silents_model_values_a_spent_tail_and_a_corridor() {
    let Some(path) = std::env::var_os("STS2_SILENT_MODEL") else {
        eprintln!("skipped: STS2_SILENT_MODEL is not set");
        return;
    };
    let request = |surface: &str| {
        requests()
            .into_iter()
            .find(|r| r["advice_for"] == surface)
            .expect("a request")
    };
    let estimate = |state: &Value| {
        let brain = AlphaDefect::new(PathBuf::from(&path));
        ask(&brain, state).expect("an answer")["estimate"].clone()
    };
    for surface in ["combat_action", "card_reward"] {
        let v = |used: bool| {
            let mut state = request(surface);
            let relics = state["run_state"]["relics"].as_array_mut().expect("relics");
            relics.push(json!({"id": "LIZARD_TAIL", "is_used_up": used}));
            estimate(&state)["v_pub"].as_f64().expect("v_pub")
        };
        let (fresh, spent) = (v(false), v(true));
        eprintln!("{surface}: fresh {fresh} spent {spent}");
        assert!(fresh > spent + 0.1, "{surface}: {fresh} {spent}");
    }
    // One way on, with the act graph as the mod lists it to read a route on.
    let mut lone = request("map_select");
    lone["nodes"].as_array_mut().expect("nodes").truncate(1);
    let rows = lone["map"]["rows"].as_array().expect("rows").clone();
    lone["map"]["nodes"] = rows
        .iter()
        .flat_map(|r| r.as_array().expect("a row").clone())
        .filter(|n| n["row"] != json!(0))
        .collect();
    let names = Names::default();
    let brain = AlphaDefect::new(PathBuf::from(&path));
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    let routed = brain
        .advise(&lone, "map_select", ctx, &mut Vec::new())
        .expect("an answer");
    assert!(routed["path"].as_array().is_some_and(|p| p.len() > 1));
    let whole = estimate(&request("map_select"));
    eprintln!("corridor {} / crossroads {whole}", routed["estimate"]);
    for k in ["p_run", "p_run_hazard", "v_pub", "expected_floor"] {
        assert_eq!(
            routed["estimate"][k], whole[k],
            "{k}: the same floor, the same read"
        );
    }
}

/// `examples/fidelity.rs --character silent --fight board --mirror --block
/// --compass --hp 600 --dread --dump` (seed LS00100), its act maps in the
/// mod's shape: a Dread run handed Golden Compass on reaching Act 2, so Act 2
/// is the golden path, on every row of it, and Act 3 follows.
const COMPASS_REQUESTS: &str = include_str!("fixtures/silent_golden_compass_requests.jsonl");

fn compass_requests() -> Vec<Value> {
    COMPASS_REQUESTS
        .lines()
        .map(|l| serde_json::from_str(l).expect("a request"))
        .collect()
}

fn int(v: &Value) -> i64 {
    v.as_i64().unwrap_or_else(|| panic!("a number: {v}"))
}

/// A request by its act, screen and floor.
fn place(state: &Value) -> String {
    format!(
        "act {} floor {} {}",
        state["act"], state["floor"], state["advice_for"]
    )
}

#[test]
fn a_golden_compass_run_is_rebuilt_and_answered_on_every_screen() {
    // The relics' map hooks, which the advisor installs as it starts.
    sts2_advisor::serve::install_engine();
    let (_dir, brain) = tiny_brain("golden-compass");
    let mut act_2_rows = std::collections::BTreeSet::new();
    for state in compass_requests() {
        let at = place(&state);
        let (rm, notes) = sts2_advisor::graft::graft_run(&state, "v0.115.0")
            .unwrap_or_else(|e| panic!("{at}: {e:?}"));
        assert!(
            !notes.iter().any(|n| n.contains("map differs")),
            "{at}: {notes:?}"
        );
        let rs = &rm.run_state;
        let (act, floor) = (int(&state["act"]), int(&state["floor"]));
        assert_eq!(i64::from(rs.total_floor), floor - act, "{at}");
        let map = rs.current_act_map.as_ref().expect("a map");
        let one_path = map.points.iter().all(|p| p.coord.col == 3);
        // The golden path's boss row is 17, a standard Act 3's 14.
        let (boss_row, golden) = if act == 2 { (17, true) } else { (14, false) };
        assert_eq!((map.map_length, one_path), (boss_row, golden), "{at}");
        assert_eq!(
            rs.relic_counters.get(&sts2_core::RelicId::GoldenCompass),
            Some(&2),
            "{at}"
        );
        if act == 2 {
            act_2_rows.insert(floor - 18);
        }
        assert_eq!(
            sts2_alphadefect::clear_floor::clear_floor_of_board(&state),
            51.0,
            "{at}"
        );
        ask(&brain, &state).unwrap_or_else(|e| panic!("{at}: {e}"));
    }
    let every_row: std::collections::BTreeSet<i64> = (0..=17).collect();
    assert_eq!(act_2_rows, every_row);
}

#[test]
fn the_silents_model_reads_a_golden_compass_run() {
    let Some(path) = std::env::var_os("STS2_SILENT_MODEL") else {
        eprintln!("skipped: STS2_SILENT_MODEL is not set");
        return;
    };
    assert!(default_switches(), "unset STS2_RULES* and STS2_AD_SEARCH");
    sts2_advisor::serve::install_engine();
    let brain = AlphaDefect::new(PathBuf::from(path));
    for state in compass_requests() {
        let at = place(&state);
        let advice = ask(&brain, &state).unwrap_or_else(|e| panic!("{at}: {e}"));
        assert_policy_only(&at, &advice);
        let e = &advice["estimate"];
        eprintln!("{at}: {} | {e}", advice["note"]);
        let num = |k: &str| {
            e[k].as_f64()
                .filter(|x| x.is_finite())
                .unwrap_or_else(|| panic!("{at}: estimate.{k}: {e}"))
        };
        assert!((0.0..=1.0).contains(&num("p_run")), "{at}: {e}");
        let floor = int(&state["floor"]) as f64;
        assert!((floor..=51.0).contains(&num("expected_floor")), "{at}: {e}");
        // A deck screen's read states no run value.
        let deck = state["advice_for"] == json!("card_select") && state["combat"].is_null();
        if !deck {
            num("ev");
        }
    }
}
