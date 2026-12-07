//! AD search in the live advisor ([`sts2_alphadefect::ad_live`]) on a
//! fight rebuilt from a live game's requests (the next-lethal fixtures:
//! run 18L1N6SQYNUB, floor 2, the Shrinker Beetle, a Monster room). The
//! tests skip without the v36500 model file.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use serde_json::Value;
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct TestEnv {
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl TestEnv {
    fn new(settings: &[(&str, &str)]) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut saved = Vec::new();
        for key in [
            "STS2_RULES",
            "STS2_AD_SEARCH",
            "STS2_AD_SEARCH_OPT",
            "STS2_AD_SEARCH_ROOMS",
            "STS2_AD_SEARCH_SIMS",
            "STS2_RULES_BUDGET_MS",
            "STS2_RULES35_BUDGET_MS",
        ] {
            saved.push((key, std::env::var_os(key)));
            std::env::remove_var(key);
        }
        let guard = Self { saved, _lock: lock };
        for &(key, value) in settings {
            std::env::set_var(key, value);
        }
        guard
    }
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            if let Some(value) = value {
                std::env::set_var(key, value);
            } else {
                std::env::remove_var(key);
            }
        }
    }
}

fn cases() -> Vec<Value> {
    include_str!("fixtures/next_lethal_cases.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a case"))
        .collect()
}

fn case(prefix: &str) -> Value {
    cases()
        .into_iter()
        .find(|c| c["case"].as_str().unwrap().starts_with(prefix))
        .expect("the case")
}

fn advise(prefix: &str) -> Option<Value> {
    let path = PathBuf::from(format!(
        "{}/../../../sts2-pycli/data/alphadefect/fool_v36500.onnx",
        env!("CARGO_MANIFEST_DIR")
    ));
    if !path.is_file() {
        eprintln!("skip: no model");
        return None;
    }
    sts2_advisor::serve::install_engine();
    sts2_core::event_log::arm_new_combats(true);
    let board = case(prefix)["board"].clone();
    let b = AlphaDefect::new(path);
    let floor = board["floor"].as_i64().unwrap_or(0);
    for n in case("history")["notes"].as_array().unwrap() {
        if n["seed"] == board["seed"] && n["floor"].as_i64().unwrap_or(0) < floor {
            b.note_request(n, n["advice_for"].as_str().unwrap());
        }
    }
    let names = sts2_advisor::display_names::Names::default();
    let ctx = Context {
        names: &names,
        cfg: None,
        mirror: None,
        session: None,
        sims: None,
    };
    let a = b
        .advise(&board, "combat_action", ctx, &mut Vec::new())
        .expect("advice");
    eprintln!("{} | {} | {}", a["best"]["label"], a["note"], a["search"]);
    Some(a)
}

#[test]
fn a_monster_fight_is_not_searched_by_default() {
    let _env = TestEnv::new(&[("STS2_RULES", "off")]);
    let Some(a) = advise("a11") else { return };
    assert!(
        a.get("search").is_none_or(Value::is_null),
        "{}",
        a["search"]
    );
}

#[test]
fn every_room_searches_an_unsure_decision() {
    let _env = TestEnv::new(&[("STS2_RULES", "off"), ("STS2_AD_SEARCH_ROOMS", "all")]);
    let Some(a) = advise("a11") else { return };
    let s = &a["search"];
    assert_eq!(s["ran"], true, "{s}");
    assert!(s["sims"].as_u64().unwrap() >= 28, "{s}");
    assert_eq!(s["errors"], 0, "{s}");
    assert!(a["timing_ms"]["ad_search"].as_f64().is_some());
    if s["changed"] == true {
        assert_eq!(a["best"]["label"], s["pick"]);
        assert!(a["note"].as_str().unwrap().contains("AD search"));
    } else {
        assert_eq!(a["best"]["label"], s["model"]);
        assert!(a["note"]
            .as_str()
            .unwrap()
            .contains("AD search: model move kept"));
    }
}

#[test]
fn a_rule_that_settled_the_move_stands() {
    // The next-turn lethal rule takes this decision: no search after it.
    // It is opt-in on the live advisor (`backend::live_rules_cfg`).
    let _env = TestEnv::new(&[
        ("STS2_RULES", "all"),
        ("STS2_AD_SEARCH_ROOMS", "all"),
        ("STS2_RULES_BUDGET_MS", "60000"),
        ("STS2_RULES35_BUDGET_MS", "60000"),
    ]);
    let Some(a) = advise("a11") else { return };
    assert!(!a["dominance"].is_null(), "{}", a["note"]);
    assert!(
        a.get("search").is_none_or(Value::is_null),
        "{}",
        a["search"]
    );
}

#[test]
fn off_is_off() {
    let _env = TestEnv::new(&[
        ("STS2_RULES", "off"),
        ("STS2_AD_SEARCH_ROOMS", "all"),
        ("STS2_AD_SEARCH", "off"),
    ]);
    let Some(a) = advise("a11") else { return };
    assert!(a.get("search").is_none_or(Value::is_null));
}
