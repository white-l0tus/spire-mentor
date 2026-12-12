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
use sts2_wasm::verify::check_record;
use sts2_wasm::{replay_combat_json, replay_run_json};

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
    let text = replay_run_json(seed, character, dread, &tape.to_string(), None);
    serde_json::from_str(&text).expect("a JSON document")
}

fn combat(seed: &str, character: &str, dread: bool, tape: &Value, floor: u64) -> Value {
    let floor = u32::try_from(floor).expect("floor");
    let text = replay_combat_json(seed, character, dread, &tape.to_string(), floor, None);
    serde_json::from_str(&text).expect("a JSON document")
}

fn list(v: &Value) -> Vec<Value> {
    v.as_array().cloned().unwrap_or_default()
}

/// A fight's scene and its payload.
fn fight_of(scene: &Value) -> Option<&Value> {
    let screen = scene["screen"].as_str()?;
    matches!(screen, "combat" | "boss").then(|| &scene[screen])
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
            "combat",
            "treasure",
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

/// A run of random decisions, as [`drive`] returns it.
fn random_run(
    seed: &str,
    character: CharacterId,
    dread: bool,
    n: u64,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let mut x = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    drive(seed, character, dread, 600, |_, count, d| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        // Play cards more often than not, so that fights are won.
        let plays: Vec<usize> = d
            .actions()
            .iter()
            .enumerate()
            .filter(|(i, a)| {
                *i < count && matches!(a, sts2_core::run_manager::RunAction::PlayCard { .. })
            })
            .map(|(i, _)| i)
            .collect();
        Some(match plays.get((x >> 8) as usize % plays.len().max(1)) {
            Some(&i) if !x.is_multiple_of(8) => i,
            _ => (x >> 8) as usize % count,
        })
    })
}

#[test]
fn every_character_replays_in_both_modes() {
    for (name, character) in CHARACTERS {
        for dread in [false, true] {
            for n in 0..3u64 {
                let seed = format!("WASM{n}");
                let (tape, keys, huds) = random_run(&seed, character, dread, n);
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
            for e in list(&s["deck_diff"]["enchanted"]) {
                let id = e["card"].as_str().expect("card").split('+').next();
                check("card", &json!(id));
                check("enchantment", &e["enchantment"]);
            }
            for c in list(&s["deck"]) {
                let tag = c.as_str().expect("deck tag");
                let (card_part, ench_part) = match tag.split_once('@') {
                    Some((a, b)) => (a, Some(b)),
                    None => (tag, None),
                };
                let id = card_part.split('+').next();
                check("card", &json!(id));
                if let Some(ench) = ench_part {
                    let eid = ench.split(':').next();
                    check("enchantment", &json!(eid));
                }
            }
            for o in list(&s["ancient"]["options"]) {
                check("relic", &o["relic"]);
            }
            check("ancient", &s["ancient"]["id"]);
            check("event", &s["event"]["id"]);
            for k in ["boss", "combat"] {
                check("encounter", &s[k]["encounter"]);
                list(&s[k]["enemies"])
                    .iter()
                    .for_each(|e| check("monster", &e["id"]));
            }
            list(&s["treasure"]["relics_gained"])
                .iter()
                .for_each(|r| check("relic", r));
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
        let seed = record["seed"].as_str().expect("seed");
        for floor in scenes(&doc)
            .iter()
            .filter(|s| fight_of(s).is_some())
            .filter_map(|s| s["floor"].as_u64())
        {
            for turn in list(&combat(seed, "FOOL", dread, &record["actions"], floor)["turns"]) {
                for c in list(&turn["start"]["hand"]) {
                    let id = c.as_str().expect("card").split('+').next();
                    check("card", &json!(id));
                }
                list(&turn["end"]["enemies"])
                    .iter()
                    .for_each(|e| check("monster", &e["id"]));
                for e in list(&turn["events"]) {
                    check("card", &e["card"]);
                    check("potion", &e["potion"]);
                    for c in list(&e["hand"]) {
                        let id = c.as_str().expect("card").split('+').next();
                        check("card", &json!(id));
                    }
                }
            }
        }
    }
    assert!(unknown.is_empty(), "{unknown:?}");
}

/// The fixed chests of floors 10, 26 and 41 are scenes, whose gold and relics
/// are what the run gained between the move into the room and the next
/// decision.
#[test]
fn treasure_rooms_show_what_the_chest_gave() {
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let tape: Vec<usize> = serde_json::from_value(record["actions"].clone()).expect("tape");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        let (_, keys, huds) = drive(seed, CharacterId::Fool, dread, tape.len() + 1, |s, _, _| {
            tape.get(s).copied()
        });
        let chests: Vec<&Value> = scenes(&doc)
            .iter()
            .filter(|s| s["screen"] == "treasure")
            .collect();
        let floors: Vec<u64> = chests.iter().filter_map(|s| s["floor"].as_u64()).collect();
        for floor in [10, 26, 41] {
            assert!(floors.contains(&floor), "{seed}: chests on {floors:?}");
        }
        for s in chests {
            let what = format!("{seed} floor {}", s["floor"]);
            assert_eq!(s["room"], "Treasure", "{what}");
            let step = s["step"].as_u64().expect("step") as usize;
            assert_eq!(keys[step]["action"], "move", "{what}");
            let (before, after) = (&huds[step], &huds[step + 1]);
            let gold = after["gold"].as_i64().zip(before["gold"].as_i64());
            let gold = gold.map(|(a, b)| a - b);
            assert_eq!(s["treasure"]["gold_gained"].as_i64(), gold, "{what}");
            let had = list(&before["relics"]);
            let new: Vec<Value> = list(&after["relics"])
                .into_iter()
                .filter(|r| !had.contains(r))
                .collect();
            let gained: Vec<Value> = list(&s["treasure"]["relics_gained"])
                .iter()
                .map(|r| json!(letters(r.as_str().expect("relic"))))
                .collect();
            assert!(!gained.is_empty(), "{what}");
            assert_eq!(gained, new, "{what}");
        }
    }
}

/// Every floor a tape fights on has one fight scene, and its `CombatReplay`
/// holds that fight: one event per decision, turns that follow on, and the
/// boss records' HP at the end.
#[test]
fn combat_replays_hold_every_decision_of_every_fight() {
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let tape: Vec<usize> = serde_json::from_value(record["actions"].clone()).expect("tape");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        // The combat decisions per floor, from the run itself.
        let mut decisions = std::collections::BTreeMap::<u64, usize>::new();
        drive(seed, CharacterId::Fool, dread, tape.len() + 1, |s, _, d| {
            let i = tape.get(s).copied()?;
            use sts2_core::run_manager::RunAction as A;
            if matches!(
                d.actions().get(i),
                Some(
                    A::PlayCard { .. }
                        | A::EndTurn
                        | A::DrinkPotion { .. }
                        | A::CombatResolveChoice { .. }
                        | A::CombatResolveChoiceTakeFirst { .. }
                )
            ) {
                let scene = scenes(&doc)
                    .iter()
                    .rfind(|x| fight_of(x).is_some() && x["step"].as_u64() <= Some(s as u64));
                let floor = scene.expect("a fight scene")["floor"].as_u64();
                *decisions.entry(floor.expect("floor")).or_default() += 1;
            }
            Some(i)
        });
        let fights: Vec<&Value> = scenes(&doc)
            .iter()
            .filter(|s| fight_of(s).is_some())
            .collect();
        let floors: Vec<u64> = fights.iter().filter_map(|s| s["floor"].as_u64()).collect();
        assert_eq!(
            floors,
            decisions.keys().copied().collect::<Vec<_>>(),
            "{seed}"
        );
        for room in ["monster", "elite", "boss"] {
            assert!(fights.iter().any(|s| s["room"] == room), "{seed}: {room}");
        }
        let (mut cards, mut attacks) = (0, 0);
        for s in fights {
            let floor = s["floor"].as_u64().expect("floor");
            let what = format!("{seed} floor {floor}");
            let fight = fight_of(s).expect("payload");
            assert_eq!(fight["won"], true, "{what}");
            let c = combat(seed, "FOOL", dread, &record["actions"], floor);
            assert_eq!(c["format"], "CombatReplay", "{what}");
            assert_eq!(c["error"], Value::Null, "{what}");
            assert_eq!(c["won"], true, "{what}");
            assert_eq!(c["encounter"], fight["encounter"], "{what}");
            assert_eq!(c["act"], s["act"], "{what}");
            let room = c["room"].as_str().expect("room").to_ascii_lowercase();
            assert_eq!(s["room"], room.as_str(), "{what}");
            let turns = list(&c["turns"]);
            let events: Vec<Value> = turns.iter().flat_map(|t| list(&t["events"])).collect();
            assert_eq!(events.len(), decisions[&floor], "{what}");
            assert_eq!(turns[0]["turn"], 1, "{what}");
            assert_eq!(turns[0]["start"]["hp"], s["hp"], "{what}");
            for t in &turns {
                assert!(t["start"]["max_energy"].as_u64() > Some(0), "{what}");
                assert!(!list(&t["start"]["enemies"]).is_empty(), "{what}");
                assert!(!list(&t["events"]).is_empty(), "{what}");
            }
            for pair in turns.windows(2) {
                assert!(
                    pair[0]["turn"].as_u64() < pair[1]["turn"].as_u64(),
                    "{what}"
                );
                assert_eq!(pair[0]["end"]["hp"], pair[1]["start"]["hp"], "{what}");
            }
            for e in &events {
                match e["action"].as_str().expect("action") {
                    "play_card" => {
                        assert!(e["card"].is_string(), "{what}: {e}");
                        let n = list(&e["enemies"]).len() as u64;
                        assert!(e["target"].as_u64().is_none_or(|t| t < n), "{what}: {e}");
                        cards += 1;
                    }
                    "drink_potion" => assert!(e["potion"].is_string(), "{what}: {e}"),
                    "end_turn" | "choose" => {}
                    other => panic!("{what}: {other}"),
                }
                for enemy in list(&e["enemies"]) {
                    attacks += usize::from(enemy["intent_dmg"].as_i64() > Some(0));
                }
            }
            let boss = list(&record["bosses"])
                .into_iter()
                .find(|b| b["floor"] == floor);
            if let Some(b) = boss {
                assert_eq!(turns.last().expect("turn")["end"]["hp"], b["hp1"], "{what}");
            }
        }
        assert!(cards > 100 && attacks > 100, "{cards} {attacks}");
    }
}

/// A fight the run dies in has a scene with `won: false`, whatever the
/// character; a tape that stops inside a fight leaves `won` open.
#[test]
fn lost_and_unfinished_fights() {
    let mut lost = 0;
    for (name, character) in [
        ("FOOL", CharacterId::Fool),
        ("IRONCLAD", CharacterId::Ironclad),
    ] {
        for n in 0..3u64 {
            let seed = format!("WASM{n}");
            let (tape, _, _) = random_run(&seed, character, false, n);
            let doc = replay(&seed, name, false, &json!(tape));
            let death = &scenes(&doc).last().expect("summary")["summary"]["death"];
            if death.is_null() {
                continue;
            }
            let s = scenes(&doc).iter().rfind(|s| fight_of(s).is_some());
            let s = s.expect("a fight scene");
            assert_eq!(fight_of(s).expect("payload")["encounter"], *death);
            assert_eq!(fight_of(s).expect("payload")["won"], false);
            let floor = s["floor"].as_u64().expect("floor");
            let c = combat(&seed, name, false, &json!(tape), floor);
            assert_eq!(c["error"], Value::Null);
            assert_eq!(c["won"], false);
            let turns = list(&c["turns"]);
            assert_eq!(turns.last().expect("turn")["end"]["hp"], 0);
            lost += 1;

            // Stop two decisions into that fight.
            let cut = s["step"].as_u64().expect("step") as usize + 2;
            let part = json!(tape[..cut]);
            let doc = replay(&seed, name, false, &part);
            let s = scenes(&doc).iter().rfind(|s| fight_of(s).is_some());
            assert_eq!(
                fight_of(s.expect("scene")).expect("payload")["won"],
                Value::Null
            );
            let c = combat(&seed, name, false, &part, floor);
            assert_eq!(c["error"], Value::Null);
            assert_eq!(c["won"], Value::Null);
            let events: usize = list(&c["turns"])
                .iter()
                .map(|t| list(&t["events"]).len())
                .sum();
            assert_eq!(events, 2);
        }
    }
    assert!(lost > 0, "no random run died in a fight");
}

#[test]
fn combat_replay_reports_bad_input_and_floors_without_a_fight() {
    let record: Value = serde_json::from_str(FIXTURES[0].0).expect("fixture");
    let seed = record["seed"].as_str().expect("seed");
    for floor in [1, 10, 999] {
        let c = combat(seed, "FOOL", false, &record["actions"], floor);
        assert_eq!(c["error"], format!("no combat on floor {floor}"));
        assert_eq!(c["turns"], json!([]));
    }
    let error = |c: Value| c["error"].as_str().expect("error").to_string();
    assert!(error(combat("A", "WATCHER", false, &json!([]), 2)).contains("unknown character"));
    assert!(error(combat("A", "FOOL", false, &json!("x"), 2)).starts_with("actions:"));
    assert!(error(combat("A", "FOOL", false, &json!([99]), 2)).contains("index 99 outside"));
}

#[test]
fn non_summary_scenes_have_deck_snapshot_and_consistent_diff() {
    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        let all = scenes(&doc);
        assert!(all.len() >= 2);
        let summary = all.last().expect("summary");
        assert_eq!(summary["screen"], "summary");
        assert!(summary.get("deck").is_none());

        for (idx, s) in all[..all.len() - 1].iter().enumerate() {
            let deck = s["deck"]
                .as_array()
                .unwrap_or_else(|| panic!("{seed} scene {idx} missing deck"));
            assert!(!deck.is_empty(), "{seed} scene {idx} empty deck");
            for entry in deck {
                let tag = entry.as_str().expect("string card tag");
                assert!(!tag.is_empty());
                if let Some((_, ench)) = tag.split_once('@') {
                    if let Some((_, amt)) = ench.split_once(':') {
                        let n: i32 = amt.parse().expect("positive enchant amount");
                        assert!(n > 0, "{seed} scene {idx} tag {tag}");
                    }
                }
            }

            let added = list(&s["deck_diff"]["added"]).len();
            let removed = list(&s["deck_diff"]["removed"]).len();
            let next_len = if idx + 1 < all.len() - 1 {
                all[idx + 1]["deck"].as_array().expect("next deck").len()
            } else {
                summary["summary"]["deck"]
                    .as_array()
                    .expect("summary deck")
                    .len()
            };
            assert_eq!(
                deck.len() + added - removed,
                next_len,
                "{seed} scene {idx} deck length mismatch"
            );

            for e in list(&s["deck_diff"]["enchanted"]) {
                let card = e["card"].as_str().expect("enchanted card");
                let ench = e["enchantment"].as_str().expect("enchantment id");
                let amt = e["amount"].as_i64().expect("enchantment amount");
                assert!(!card.is_empty() && !ench.is_empty());
                if idx + 1 < all.len() - 1 {
                    let expected_tag = if amt > 0 {
                        format!("{card}@{ench}:{amt}")
                    } else {
                        format!("{card}@{ench}")
                    };
                    let next_deck = all[idx + 1]["deck"].as_array().expect("next deck");
                    assert!(
                        next_deck.iter().any(|v| v.as_str() == Some(expected_tag.as_str())),
                        "{seed} scene {idx}: expected {expected_tag} in next scene deck"
                    );
                }
            }
        }
    }
}

#[test]
fn combat_replays_emit_post_action_hand_and_powers() {
    let mut hand_grew_after_play = 0usize;
    let mut player_powers = std::collections::BTreeSet::<String>::new();
    let mut enemy_powers = std::collections::BTreeSet::<String>::new();

    let check_powers = |obj: &Value, sink: &mut std::collections::BTreeSet<String>, ctx: &str| {
        if let Some(arr) = obj.get("powers") {
            let list = arr
                .as_array()
                .unwrap_or_else(|| panic!("{ctx}: powers not array"));
            assert!(!list.is_empty(), "{ctx}: empty powers must be omitted");
            for p in list {
                let id = p["id"].as_str().expect("power id");
                let amt = p["amount"].as_i64().expect("power amount");
                assert!(!id.is_empty(), "{ctx}: empty power id");
                assert_eq!(id, id.to_ascii_uppercase(), "{ctx}: non-uppercase power {id}");
                assert_ne!(amt, 0, "{ctx}: zero-amount power {id} must be omitted");
                sink.insert(id.to_string());
            }
        }
    };

    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        for s in scenes(&doc).iter().filter(|s| fight_of(s).is_some()) {
            let floor = s["floor"].as_u64().expect("floor");
            let what = format!("{seed} floor {floor}");
            let c = combat(seed, "FOOL", dread, &record["actions"], floor);
            assert_eq!(c["error"], Value::Null, "{what}");
            for t in list(&c["turns"]) {
                let start = &t["start"];
                check_powers(start, &mut player_powers, &format!("{what} start"));
                for en in list(&start["enemies"]) {
                    check_powers(&en, &mut enemy_powers, &format!("{what} start enemy"));
                }
                let mut prev_hand_len = start["hand"].as_array().expect("start hand").len();
                for e in list(&t["events"]) {
                    let act = e["action"].as_str().expect("action");
                    if act == "end_turn" {
                        assert!(e.get("hand").is_none(), "{what}: end_turn has hand");
                        assert!(e.get("draw_count").is_none(), "{what}: end_turn has draw_count");
                        assert!(
                            e.get("discard_count").is_none(),
                            "{what}: end_turn has discard_count"
                        );
                        assert!(e.get("powers").is_none(), "{what}: end_turn has powers");
                        continue;
                    }
                    let hand = e["hand"]
                        .as_array()
                        .unwrap_or_else(|| panic!("{what}: {act} missing hand"));
                    assert!(e["draw_count"].is_u64(), "{what}: {act} missing draw_count");
                    assert!(
                        e["discard_count"].is_u64(),
                        "{what}: {act} missing discard_count"
                    );
                    if act == "play_card" && hand.len() >= prev_hand_len {
                        // Playing a card consumes 1 card from hand, so keeping or
                        // increasing hand size proves cards were drawn or generated.
                        hand_grew_after_play += 1;
                    }
                    prev_hand_len = hand.len();
                    check_powers(&e, &mut player_powers, &format!("{what} {act}"));
                    for en in list(&e["enemies"]) {
                        check_powers(&en, &mut enemy_powers, &format!("{what} {act} enemy"));
                    }
                }
                if !t["end"].is_null() {
                    check_powers(&t["end"], &mut player_powers, &format!("{what} end"));
                    for en in list(&t["end"]["enemies"]) {
                        check_powers(&en, &mut enemy_powers, &format!("{what} end enemy"));
                    }
                }
            }
        }
    }

    assert!(
        hand_grew_after_play > 0,
        "expected at least one play_card event that drew/generated cards into hand"
    );
    assert!(
        !player_powers.is_empty(),
        "expected active player powers across fixture fights"
    );
    assert!(
        !enemy_powers.is_empty(),
        "expected active enemy powers across fixture fights"
    );
    eprintln!(
        "hand_grew_after_play={hand_grew_after_play}, player_powers({}): {:?}, enemy_powers({}): {:?}",
        player_powers.len(),
        player_powers.iter().take(15).collect::<Vec<_>>(),
        enemy_powers.len(),
        enemy_powers.iter().take(15).collect::<Vec<_>>(),
    );
}

#[test]
fn post_combat_card_rewards_include_combat_reward_summary() {
    let mut with_gold = 0usize;
    let mut with_relics = 0usize;
    let mut potions_taken = 0usize;
    let mut potions_skipped = 0usize;
    let mut with_discarded = 0usize;
    let mut samples: Vec<Value> = Vec::new();

    for (text, dread) in FIXTURES {
        let record: Value = serde_json::from_str(text).expect("fixture");
        let seed = record["seed"].as_str().expect("seed");
        let doc = replay(seed, "FOOL", dread, &record["actions"]);
        let all = scenes(&doc);
        let combat_floors: std::collections::BTreeSet<i64> = all
            .iter()
            .filter(|s| fight_of(s).is_some())
            .filter_map(|s| s["floor"].as_i64())
            .collect();

        let mut seen_combat_reward_floor = std::collections::BTreeSet::new();
        for s in all.iter().filter(|s| s["screen"] == "card_reward") {
            let floor = s["floor"].as_i64().expect("floor");
            let room = s["room"].as_str().unwrap_or("");
            let is_combat_floor =
                combat_floors.contains(&floor) && matches!(room, "monster" | "elite" | "boss");
            let first_on_floor = seen_combat_reward_floor.insert(floor);
            let Some(rewards) = s.get("rewards") else {
                assert!(
                    !(is_combat_floor && first_on_floor),
                    "{seed} floor {floor} ({room}): first post-combat card_reward missing rewards"
                );
                continue;
            };
            assert!(
                first_on_floor,
                "{seed} floor {floor}: duplicate rewards on second card_reward scene"
            );
            let obj = rewards.as_object().expect("rewards object");
            assert!(!obj.is_empty(), "{seed} floor {floor}: empty rewards object");
            for (k, v) in obj {
                assert_ne!(v, &json!([]), "{seed} floor {floor}: empty array for {k}");
                assert!(!v.is_null(), "{seed} floor {floor}: null for {k}");
            }
            if let Some(g) = obj.get("gold").and_then(Value::as_i64) {
                assert!(g > 0, "{seed} floor {floor}: non-positive gold {g}");
                with_gold += 1;
            }
            if let Some(rs) = obj.get("relics").and_then(Value::as_array) {
                assert!(rs.iter().all(|r| r.is_string()));
                with_relics += 1;
            }
            if let Some(ps) = obj.get("potions").and_then(Value::as_array) {
                for p in ps {
                    assert!(p["id"].is_string(), "{seed} floor {floor}: {p}");
                    let taken = p["taken"].as_bool().expect("taken bool");
                    if taken {
                        potions_taken += 1;
                    } else {
                        potions_skipped += 1;
                    }
                }
            }
            if let Some(ds) = obj.get("discarded_potions").and_then(Value::as_array) {
                assert!(ds.iter().all(|d| d.is_string()));
                with_discarded += 1;
            }
            if samples.len() < 8
                && (obj.contains_key("relics")
                    || obj.contains_key("potions")
                    || obj.contains_key("discarded_potions"))
            {
                samples.push(json!({
                    "seed": seed,
                    "floor": floor,
                    "room": room,
                    "rewards": rewards,
                }));
            }
        }
    }

    assert!(with_gold > 0, "expected combat rewards with gold");
    assert!(with_relics > 0, "expected elite/combat rewards with relics");
    assert!(potions_taken > 0, "expected taken potion rewards");
    assert!(potions_skipped > 0, "expected skipped potion rewards");
    eprintln!(
        "rewards stats: gold={with_gold} relics={with_relics} potions_taken={potions_taken} potions_skipped={potions_skipped} discarded={with_discarded}"
    );
    for sample in &samples {
        eprintln!("sample: {}", serde_json::to_string(sample).unwrap());
    }
}

#[test]
fn the_build_is_the_callers_to_name() {
    let run = |version: Option<&str>| -> Value {
        let text = replay_run_json("WASMV115", "FOOL", false, "[0,0,0]", version.map(str::to_owned));
        serde_json::from_str(&text).expect("a JSON document")
    };
    for (name, built) in [
        (None, "0.114.0"),
        (Some("v0.114.0"), "0.114.0"),
        (Some("v0.115.0"), "0.115.0"),
        (Some("0.115.0"), "0.115.0"),
    ] {
        let doc = run(name);
        assert_eq!(doc["game_version"], json!(built), "{name:?}");
        assert_eq!(doc["error"], Value::Null, "{name:?}");
    }
    assert_eq!(run(None), run(Some("v0.114.0")));
    let doc = run(Some("v0.113.0"));
    assert_eq!(doc["status"], json!("error"));
    assert_eq!(doc["error"], json!("unknown game_version \"v0.113.0\""));
}
