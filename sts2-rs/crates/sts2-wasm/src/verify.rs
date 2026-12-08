//! A replay document against the `run_eval --telemetry --record-actions`
//! record its tape came from: outcome, steps, floor, relics, smithed and
//! removed cards, card and Ancient offers, boss entry HP.

use serde_json::Value;

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

/// The record names cards and relics as the engine does, which for some
/// cards adds a `_CARD` the game's id does not have.
fn plain(v: &Value) -> Value {
    match v {
        Value::String(s) => s.strip_suffix("_CARD").unwrap_or(s).into(),
        Value::Array(a) => a.iter().map(plain).collect(),
        Value::Object(o) => o.iter().map(|(k, v)| (k.clone(), plain(v))).collect(),
        other => other.clone(),
    }
}

/// The differences between a record and the document of its tape.
pub fn check_record(record: &Value, doc: &Value) -> Vec<String> {
    let mut bad = Vec::new();
    let mut eq = |what: &str, want: &Value, got: &Value| {
        if want != got {
            bad.push(format!("{what}: record {want}, replay {got}"));
        }
    };
    let status = if record["win"] == 1 {
        "victory"
    } else if record["stuck"] == 1 {
        "stuck"
    } else {
        "defeat"
    };
    eq("status", &status.into(), &doc["status"]);
    eq("error", &Value::Null, &doc["error"]);
    eq("steps", &record["steps"], &doc["steps"]);
    if !record["engine"].is_null() {
        eq("engine", &record["engine"], &doc["engine"]);
    }
    let scenes = list(&doc["scenes"]);
    let Some(summary) = scenes.last() else {
        bad.push("no scenes".into());
        return bad;
    };
    eq("floor", &record["floor"], &summary["floor"]);
    // The record counts acts from 0, the document from 1.
    let act = record["act"].as_i64().map(|a| a + 1);
    eq("act", &act.into(), &summary["act"]);

    let tel = &plain(&record["telemetry"]);
    eq(
        "relics",
        &tel["relics"],
        &summary["summary"]["relics"].clone(),
    );
    for k in ["smith_cards", "removed_cards"] {
        eq(k, &tel[k], &summary["summary"][k]);
    }

    let of = |screen: &'static str| scenes.iter().filter(move |s| s["screen"] == screen);
    // Every offer of the record is a scene of the replay, with the pick.
    let picked = |s: &Value, options: &[Value], id: &str| -> Value {
        let i = s["choice"]["action"]["idx"].as_i64();
        i.and_then(|i| usize::try_from(i).ok())
            .and_then(|i| options.get(i))
            .map_or(Value::Null, |o| o[id].clone())
    };
    for offer in list(&tel["card_offers"]) {
        let found = of("card_reward").any(|s| {
            let cards = list(&s["card_reward"]["cards"]);
            let ids: Vec<Value> = cards.iter().map(|c| c["id"].clone()).collect();
            ids == list(&offer["cards"]) && picked(s, cards, "id") == offer["picked"]
        });
        if !found {
            bad.push(format!("card offer without a scene: {offer}"));
        }
    }
    for offer in list(&tel["ancient_offers"]) {
        let found = of("ancient").any(|s| {
            let options = list(&s["ancient"]["options"]);
            let ids: Vec<Value> = options.iter().map(|c| c["relic"].clone()).collect();
            ids == list(&offer["offered"]) && picked(s, options, "relic") == offer["picked"]
        });
        if !found {
            bad.push(format!("ancient offer without a scene: {offer}"));
        }
    }
    let bosses = list(&record["bosses"]);
    let scenes_boss: Vec<&Value> = of("boss").collect();
    if bosses.len() != scenes_boss.len() {
        bad.push(format!(
            "bosses: record {}, replay {}",
            bosses.len(),
            scenes_boss.len()
        ));
    }
    for (b, s) in bosses.iter().zip(scenes_boss) {
        let want = (&b["floor"], &b["hp0"], &b["enc"]);
        let got = (&s["floor"], &s["boss"]["entry_hp"], &s["boss"]["encounter"]);
        if want != got {
            bad.push(format!(
                "boss (floor, hp, encounter): record {want:?}, replay {got:?}"
            ));
        }
    }
    bad
}
