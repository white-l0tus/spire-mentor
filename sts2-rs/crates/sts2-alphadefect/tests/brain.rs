//! The brain's contract: what it plays, and the model on a host frame.
//! The model tests skip without the model file.

use std::path::PathBuf;

use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::json;
use sts2_advisor::instinct_advisor::{ExternalBrain, InstinctAdvisor};
use sts2_alphadefect::backend::AlphaDefect;
use sts2_alphadefect::model::Model;

fn model_path() -> Option<PathBuf> {
    let p = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../sts2-pycli/data/alphadefect/fool_v32260.onnx"
    ));
    p.is_file().then_some(p)
}

#[test]
fn it_plays_the_fool_on_v0_114_only() {
    let b = AlphaDefect::new(PathBuf::from("/nonexistent.onnx"));
    let fool = json!({"run_state": {"character": "FOOL"}, "game_version": "v0.114.0"});
    assert!(b.plays(&fool));
    assert!(!b.plays(&json!({"run_state": {"character": "FOOL"}, "game_version": "v0.113.0"})));
    assert!(!b.plays(&json!({"run_state": {"character": "IRONCLAD"}, "game_version": "v0.114.0"})));
    // No model: no capability row, and Instinct says why.
    assert!(b.capabilities(&mut Vec::new()).is_empty());
    let adv = InstinctAdvisor::new(PathBuf::from("/nonexistent.e2ew"))
        .with_external(std::sync::Arc::new(b));
    let caps = adv.capabilities(&mut Vec::new());
    assert_eq!(caps, json!([]));
}

#[test]
fn the_model_reads_a_host_frame() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no model file");
        return;
    };
    let _scope = sts2_e2e::build::Scope::enter(sts2_core::GameVersion::V0_114_0);
    let model = Model::load(&path).expect("model loads");
    let (mut host, mut rm) = Host::new_run(&RunConfig {
        seed: "LS02560".into(),
        ascension: 10,
        ..RunConfig::default()
    })
    .expect("run");
    let f = host.observe(&mut rm, false).expect("frame");
    let out = model.eval(&f.frame).expect("eval");
    assert_eq!(out.logits.len(), f.choices.len());
    assert_eq!(out.fh.len(), f.choices.len());
    let p: f64 = out.probs().iter().sum();
    assert!((p - 1.0).abs() < 1e-6, "{p}");
    assert!(
        out.value.is_finite() && out.value > -1.0 && out.value < 10.0,
        "{}",
        out.value
    );
    // The brain advertises its build once the model loads.
    let b = AlphaDefect::new(path);
    assert_eq!(
        b.capabilities(&mut Vec::new()),
        vec![json!({"character": "Fool", "game_version": "v0.114.0"})]
    );
}

#[test]
fn the_mods_block_parses() {
    use sts2_alphadefect::overrides::Block;
    assert!(Block::of(&json!({"seed": "X"})).is_none());
    let b = Block::of(&json!({"alphadefect": {
        "v": 1,
        "combat_stats": {"0": {"1": 3, "7": 12.0, "99": 1}, "4": {"5": 1}},
        "header": {"24": 1, "25": 1},
        "run": {"potion_odds": 0.3, "card_shop_removals_used": 2,
                "unknown_odds": {"monster": 0.2, "shop": 0.06}},
    }}))
    .expect("block");
    let mut cs = b.combat_stats.clone();
    cs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(
        cs,
        vec![(0, 1, 3.0), (0, 7, 12.0), (4, 5, 1.0)],
        "an out-of-range feature is dropped"
    );
    assert_eq!(b.header, vec![(24, 1), (25, 1)]);
    assert_eq!(b.potion_odds, Some(0.3));
    assert_eq!(b.removals_used, Some(2));
    assert_eq!(b.unknown_odds.len(), 2);
}
