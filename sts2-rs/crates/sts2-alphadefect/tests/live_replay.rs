//! A live log the mod recorded, replayed through the AlphaDefect brain in
//! order, as `SimAdvisor --replay` feeds it: every request answers. Set
//! `STS2_AD_LIVE_REPLAY` to the JSONL and `STS2_AD_LIVE_MODEL` to the
//! `.onnx`; without them the test returns early (the logs and the model
//! stay out of the repository).
//!
//! The Knowledge Demon's Curse of Knowledge screens (`a339`, `a371` of the
//! floor-33 log, `card_reward` with `source_model: null`) once failed with
//! "no move of the fight's last board opens this choice".

use serde_json::Value;
use sts2_advisor::display_names::Names;
use sts2_advisor::instinct_advisor::{Context, ExternalBrain};
use sts2_alphadefect::backend::AlphaDefect;

#[test]
fn every_request_of_a_live_log_answers() {
    let (Ok(log), Ok(model)) = (
        std::env::var("STS2_AD_LIVE_REPLAY"),
        std::env::var("STS2_AD_LIVE_MODEL"),
    ) else {
        eprintln!("STS2_AD_LIVE_REPLAY / STS2_AD_LIVE_MODEL unset: skipped");
        return;
    };
    let brain = AlphaDefect::new(model.into());
    let names = Names::default();
    let text = std::fs::read_to_string(&log).expect("the log");
    let mut failed = Vec::new();
    let mut n = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let state: Value = serde_json::from_str(line).expect("json");
        let Some(advice_for) = state["advice_for"].as_str() else {
            continue;
        };
        let id = state["request_id"].to_string();
        let ctx = Context {
            names: &names,
            cfg: None,
            mirror: None,
            session: None,
            sims: None,
        };
        n += 1;
        match brain.advise(&state, advice_for, ctx, &mut Vec::new()) {
            Ok(a) => {
                eprintln!(
                    "{id} {advice_for}: {} | opened_by {} | {}",
                    a["best"]["label"], a["opened_by"], a["note"]
                );
                if state["surface"] == "choose_a_card" {
                    assert_eq!(a["best"]["action"], "choose", "{id}");
                }
            }
            Err(e) => {
                eprintln!("{id} {advice_for}: {e:?}");
                failed.push(id);
            }
        }
    }
    assert!(n > 0, "no request in {log}");
    assert!(failed.is_empty(), "declined: {failed:?}");
}
