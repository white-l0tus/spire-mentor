//! `replay_run_json` against `run_eval`'s records of two real runs
//! (`fixtures/`, v5200 standard and v6000 Dread), and its HUD against the
//! run itself, driven here without the replay.
//!
//! The fixtures hold for the engine they were recorded on: a change in what a
//! run does shows up here, and the tapes then have to be recorded again.

use serde_json::{json, Value};
use sts2_core::potions::CharacterId;
use sts2_core::run_manager::{Phase, RunManager};
use sts2_core::{GameMode, GameVersion};
use sts2_wasm::replay::Driver;
use sts2_wasm::replay_run_json;
use sts2_wasm::verify::check_record;

const FIXTURES: [(&str, bool); 2] = [
    (include_str!("fixtures/fool_standard_win.json"), false),
    (include_str!("fixtures/fool_dread_win.json"), true),
];

const CHARACTERS: [(&str, CharacterId); 6] = [
    ("FOOL", CharacterId::Fool),
    ("IRONCLAD", CharacterId::Ironclad),
    ("SILENT", CharacterId::Silent),
    ("DEFECT", CharacterId::Defect),
    ("REGENT", CharacterId::Regent),
    ("NECROBINDER", CharacterId::Necrobinder),
];

fn replay(seed: &str, character: &str, dread: bool, tape: &Value) -> Value {
    let text = replay_run_json(seed, character, dread, &tape.to_string());
    serde_json::from_str(&text).expect("a JSON document")
}

fn scenes(doc: &Value) -> &[Value] {
    doc["scenes"].as_array().expect("scenes")
}

/// `FirePotion` / `FIRE_POTION` as `FIREPOTION`, without a `_CARD`-like tail.
fn letters(s: &str) -> String {
    let s = s.rsplit('.').next().unwrap_or(s);
    s.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

/// The run's own HUD, through the engine wire's emitters.
fn truth(rm: &RunManager) -> Value {
    use sts2_wire::emit::run_manager as wire;
    let rs = &rm.run_state;
    let hp = match rm.combat.as_ref() {
        Some(c) if rm.phase() == Phase::Combat && !c.is_over => c.player.current_hp,
        _ => rs.current_hp,
    };
    let mut potions: Vec<String> = wire::potions(rm).iter().map(|p| letters(p)).collect();
    potions.sort();
    let relics: Vec<String> = wire::relics(rm).iter().map(|r| letters(r)).collect();
    json!({"hp": hp.max(0), "gold": wire::gold(rm), "potions": potions, "relics": relics})
}

fn hud(scene: &Value) -> Value {
    let mut potions: Vec<String> = scene["potions"]
        .as_array()
        .expect("potions")
        .iter()
        .filter_map(Value::as_str)
        .map(letters)
        .collect();
    potions.sort();
    let relics: Vec<String> = scene["relics"]
        .as_array()
        .expect("relics")
        .iter()
        .map(|r| letters(r["id"].as_str().expect("relic id")))
        .collect();
    json!({"hp": scene["hp"], "gold": scene["gold"], "potions": potions, "relics": relics})
}

/// Drive the run itself along `pick`, at most `steps` decisions: the tape,
/// the same tape as action objects, and the HUD at every decision.
fn drive(
    seed: &str,
    character: CharacterId,
    dread: bool,
    steps: usize,
    mut pick: impl FnMut(usize, usize, &Driver) -> Option<usize>,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
    let mode = if dread {
        GameMode::Dread
    } else {
        GameMode::Standard
    };
    let (mut driver, mut rm) = Driver::new_run(seed, character, mode).expect("a run");
    let (mut tape, mut keys, mut huds) = (Vec::new(), Vec::new(), Vec::new());
    for step in 0..steps {
        let pos = driver.observe(&mut rm, step > 0).expect("observe");
        huds.push(truth(&rm));
        if pos.over {
            break;
        }
        let Some(i) = pick(step, pos.n, &driver) else {
            break;
        };
        tape.push(json!(i));
        let key = driver.actions().get(i);
        keys.push(key.map_or(json!(i), sts2_wire::emit::run_action_to_value));
        driver.step(&mut rm, i).expect("step");
    }
    (tape, keys, huds)
}

#[test]
fn real_runs_replay_as_run_eval_recorded_them() {
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        assert_eq!(check_record(&record, &doc), Vec::<String>::new(), "{seed}");
        for screen in [
            "ancient",
            "card_reward",
            "shop",
            "rest",
            "event",
            "boss",
            "summary",
        ] {
            assert!(
                scenes(&doc).iter().any(|s| s["screen"] == screen),
                "{seed}: no {screen} scene"
            );
        }
    }
}

#[test]
fn every_scene_shows_the_runs_hud() {
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let tape: Vec<usize> = serde_json::from_value(record["actions"].clone()).expect("tape");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        let (_, keys, huds) = drive(seed, CharacterId::Fool, dread, tape.len() + 1, |s, _, _| {
            tape.get(s).copied()
        });
        let all = scenes(&doc);
        for s in &all[..all.len() - 1] {
            let step = s["step"].as_u64().expect("step") as usize;
            assert_eq!(hud(s), huds[step], "{seed} step {step}");
            let slots = s["potion_slots"].as_u64().expect("slots") as usize;
            assert_eq!(s["potions"].as_array().expect("potions").len(), slots);
        }
        // The same run, its tape written as engine actions.
        assert_eq!(replay(seed, "FOOL", dread, &json!(keys)), doc, "{seed}");
    }
}

#[test]
fn every_character_replays_in_both_modes() {
    for (name, character) in CHARACTERS {
        for dread in [false, true] {
            for n in 0..3u64 {
                let seed = format!("WASM{n}");
                let mut x = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let (tape, keys, huds) = drive(&seed, character, dread, 600, |_, count, d| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    // Play cards more often than not, so that fights are won.
                    let plays: Vec<usize> = d
                        .actions()
                        .iter()
                        .enumerate()
                        .filter(|(i, a)| {
                            *i < count
                                && matches!(a, sts2_core::run_manager::RunAction::PlayCard { .. })
                        })
                        .map(|(i, _)| i)
                        .collect();
                    Some(match plays.get((x >> 8) as usize % plays.len().max(1)) {
                        Some(&i) if !x.is_multiple_of(8) => i,
                        _ => (x >> 8) as usize % count,
                    })
                });
                let doc = replay(&seed, name, dread, &json!(tape));
                let what = format!("{name} {seed} dread={dread}: {}", doc["error"]);
                assert!(
                    matches!(doc["status"].as_str(), Some("defeat" | "incomplete")),
                    "{what}"
                );
                assert_eq!(doc["steps"], json!(tape.len()), "{what}");
                assert_eq!(scenes(&doc)[0]["screen"], "ancient", "{what}");
                let all = scenes(&doc);
                for s in &all[..all.len() - 1] {
                    let step = s["step"].as_u64().expect("step") as usize;
                    assert_eq!(hud(s), huds[step], "{what} step {step}");
                }
                // Deterministic, and the same from action objects.
                assert_eq!(replay(&seed, name, dread, &json!(tape)), doc, "{what}");
                assert_eq!(replay(&seed, name, dread, &json!(keys)), doc, "{what}");
            }
        }
    }
}

/// A scene's `deck_diff` names the cards its decision changed: the Smiths'
/// upgrades and the shop removals are those of the summary.
#[test]
fn deck_diff_names_the_smithed_and_removed_cards() {
    let (mut smiths, mut removals, mut events) = (0, 0, 0);
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        let all = scenes(&doc);
        let summary = &all.last().expect("summary")["summary"];
        let (mut smithed, mut removed) = (Vec::new(), Vec::new());
        for s in all {
            let diff = &s["deck_diff"];
            if let Some(diff) = diff.as_object() {
                assert_ne!(s["screen"], "summary");
                assert!(!diff.is_empty());
                assert!(diff.values().all(|v| v != &json!([])), "{diff:?}");
            }
            let action = &s["choice"]["action"];
            let idx = action["idx"].as_u64().unwrap_or(0) as usize;
            if s["screen"] == "rest" && s["rest"]["options"][idx]["id"] == "SMITH" {
                let cards = diff["upgraded"].as_array().expect("a smithed card");
                smithed.extend(cards.iter().cloned());
                smiths += 1;
            }
            if action["action"] == "shop_remove_card" {
                let cards = diff["removed"].as_array().expect("a removed card");
                assert_eq!(cards.len(), 1, "{seed}: {diff}");
                let id = cards[0].as_str().expect("id");
                removed.push(json!(id.trim_end_matches('+')));
                removals += 1;
            }
            events += usize::from(s["screen"] == "event" && !diff.is_null());
        }
        assert_eq!(json!(smithed), summary["smith_cards"], "{seed}");
        assert_eq!(json!(removed), summary["removed_cards"], "{seed}");
    }
    assert!(
        smiths > 0 && removals > 0 && events > 0,
        "smiths {smiths}, removals {removals}, events {events}"
    );
}

/// The mode reaches the engine: a Dread tape does not hold in Standard.
#[test]
fn a_dread_tape_needs_the_dread_flag() {
    let record: Value = serde_json::from_str(FIXTURES[1].0).expect("fixture");
    let seed = record["seed"].as_str().expect("seed");
    let doc = replay(seed, "FOOL", false, &record["actions"]);
    assert_ne!(check_record(&record, &doc), Vec::<String>::new());
}

#[test]
fn bad_input_is_reported_in_the_document() {
    let error = |doc: &Value| {
        assert_eq!(doc["status"], "error", "{doc}");
        doc["error"].as_str().expect("error").to_string()
    };
    assert!(error(&replay("A", "WATCHER", false, &json!([]))).contains("unknown character"));
    assert!(error(&replay("A", "FOOL", false, &json!("x"))).starts_with("actions:"));
    let doc = replay("A", "FOOL", false, &json!([99]));
    assert!(error(&doc).contains("index 99 outside"));
    // The scenes up to the failure are kept, and a summary closes them.
    assert_eq!(scenes(&doc).first().expect("scene")["screen"], "ancient");
    assert_eq!(scenes(&doc).last().expect("scene")["screen"], "summary");
    let doc = replay("A", "FOOL", false, &json!([{"action": "end_turn"}]));
    assert!(error(&doc).contains("no candidate is"));
    assert_eq!(
        replay("A", "FOOL", false, &json!([]))["status"],
        "incomplete"
    );
}

/// Every id a document names is one the localization table knows. Skipped
/// where the table is absent (it is not part of this repository).
#[test]
fn ids_are_the_games() {
    let path = std::env::var("STS2_NAMES_TSV").unwrap_or_else(|_| {
        format!(
            "{}/sts2/localization_kor/names_v0.114.0.tsv",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let Ok(table) = std::fs::read_to_string(&path) else {
        eprintln!("skipped: no {path}");
        return;
    };
    let known: std::collections::BTreeSet<(&str, &str)> = table
        .lines()
        .filter_map(|l| {
            let mut f = l.split('\t');
            Some((f.next()?, f.next()?))
        })
        .collect();
    let mut unknown = std::collections::BTreeSet::new();
    let mut check = |kind: &'static str, id: &Value| {
        if let Some(id) = id.as_str() {
            if !known.contains(&(kind, id)) {
                unknown.insert(format!("{kind}:{id}"));
            }
        }
    };
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let doc = replay(
            record["seed"].as_str().expect("seed"),
            "FOOL",
            dread,
            &record["actions"],
        );
        for s in scenes(&doc) {
            check("act", &s["act_id"]);
            list(&s["potions"]).iter().for_each(|p| check("potion", p));
            list(&s["relics"])
                .iter()
                .for_each(|r| check("relic", &r["id"]));
            for c in list(&s["card_reward"]["cards"])
                .iter()
                .chain(&list(&s["shop"]["cards"]))
                .chain(&list(&s["summary"]["deck"]))
            {
                check("card", &c["id"]);
                check("enchantment", &c["enchantment"]["id"]);
            }
            for k in ["added", "removed", "upgraded"] {
                for c in list(&s["deck_diff"][k]) {
                    let id = c.as_str().expect("card").split('+').next();
                    check("card", &json!(id));
                }
            }
            for o in list(&s["ancient"]["options"]) {
                check("relic", &o["relic"]);
            }
            check("ancient", &s["ancient"]["id"]);
            check("event", &s["event"]["id"]);
            check("encounter", &s["boss"]["encounter"]);
            list(&s["boss"]["enemies"])
                .iter()
                .for_each(|e| check("monster", &e["id"]));
            list(&s["shop"]["relics"])
                .iter()
                .for_each(|r| check("relic", &r["id"]));
            list(&s["shop"]["potions"])
                .iter()
                .for_each(|p| check("potion", &p["id"]));
            list(&s["summary"]["relics"])
                .iter()
                .for_each(|r| check("relic", r));
            for k in ["smith_cards", "removed_cards"] {
                list(&s["summary"][k]).iter().for_each(|c| check("card", c));
            }
        }
    }
    assert!(unknown.is_empty(), "{unknown:?}");
}
