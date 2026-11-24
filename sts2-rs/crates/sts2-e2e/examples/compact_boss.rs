//! Convert a verified first-boss action history to a standalone game-state blob.
//! compact_boss MODEL OUTPUT_DIRECTORY HISTORY.json [...]
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};
use sts2_core::{potions::CharacterId, run_manager::Phase, GameVersion};
use sts2_e2e::{
    env::{boss_state, new_run_for, Driver, Next, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};
fn convert(file: &str, dir: &Path, net: &E2eNet) -> Result<Value, String> {
    let history: Value = serde_json::from_slice(&fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let seed = history["panel_line"]
        .as_str()
        .ok_or("missing panel")?
        .split_whitespace()
        .next()
        .ok_or("missing seed")?
        .parse::<i64>()
        .map_err(|e| e.to_string())?;
    let actions = history["actions"].as_array().ok_or("missing actions")?;
    let mut rm = new_run_for(seed, CharacterId::Fool, 10);
    let mut drv = Driver::new(seed);
    let mut action_index = 0;
    let mut cache = TokCache::new();
    let (blob, write_time) = loop {
        let (a, k) = match drv.peek(&mut rm) {
            Next::Terminal(_) => return Err("terminal before boss".into()),
            Next::Forced(f) => (f.action, f.kind),
            Next::Decision(d) => {
                encode_for(net, &d, &rm, &mut cache)?;
                let choice = actions
                    .get(action_index)
                    .and_then(Value::as_u64)
                    .ok_or("prefix ended early")?;
                action_index += 1;
                d.class_action(usize::try_from(choice).map_err(|_| "invalid action index")?)?
            }
        };
        let before = (rm.phase() == Phase::MapChoice && rm.run_state.act_index == 3)
            .then(|| (rm.clone(), drv.clone()));
        drv.apply(&mut rm, &a, k)?;
        if let Some((pre, driver)) = before.filter(|_| rm.run_state.awaiting_second_boss()) {
            if action_index != actions.len() {
                return Err("wrong boss decision index".into());
            }
            let start = Instant::now();
            let blob = boss_state::serialize(&pre, &driver, &a, k)?;
            break (blob, start.elapsed());
        }
    };
    let start = Instant::now();
    let (mut restored, mut step) = boss_state::restore(&blob)?;
    let restore_time = start.elapsed();
    let mut new_cache = TokCache::new();
    let mut decisions = 0;
    let outcome = loop {
        match drv.peek(&mut rm) {
            Next::Forced(f) => {
                drv.apply(&mut rm, &f.action, f.kind)?;
            }
            Next::Decision(d) => {
                let Step::Decision(copy) = step else {
                    return Err("early terminal after restore".into());
                };
                if decisions == 0
                    && d.combat.as_ref().and_then(|x| x.encounter_id)
                        != history["first_boss"].as_str()
                {
                    return Err("boss mismatch".into());
                }
                let row = encode_for(net, &d, &rm, &mut cache)?;
                let other = encode_for(net, &copy, restored.rm(), &mut new_cache)?;
                if row != other || d.actions != copy.actions || d.members != copy.members {
                    return Err(format!("restored decision {decisions} differs"));
                }
                let pick = net.act_greedy(&row.into());
                let (a, k) = d.class_action(pick)?;
                drv.apply(&mut rm, &a, k)?;
                step = restored.step(pick);
                decisions += 1;
            }
            Next::Terminal(t) => {
                let Step::Terminal(copy) = step else {
                    return Err("late terminal after restore".into());
                };
                if (t.outcome, t.rows, t.floor, t.act)
                    != (copy.outcome, copy.rows, copy.floor, copy.act)
                    || t.error != copy.error
                    || rm.run_state != restored.rm().run_state
                {
                    return Err("terminal state differs".into());
                }
                break t.outcome;
            }
        }
    };
    let out = dir.join(format!("{seed}.boss"));
    fs::write(out.with_extension("tmp"), &blob).map_err(|e| e.to_string())?;
    fs::rename(out.with_extension("tmp"), out).map_err(|e| e.to_string())?;
    Ok(
        json!({"seed":seed,"bytes":blob.len(),"capture_ms":write_time.as_secs_f64()*1000.,"restore_ms":restore_time.as_secs_f64()*1000.,"verified_decisions":decisions,"outcome":outcome}),
    )
}
fn main() -> Result<(), String> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() < 4 {
        return Err("usage: compact_boss MODEL OUTPUT_DIRECTORY HISTORY.json [...]".into());
    }
    let net = E2eNet::from_bytes(&fs::read(&a[1]).map_err(|e| e.to_string())?)?;
    let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_113_0);
    if a[2] == "--play" {
        for file in &a[3..] {
            let bytes = fs::read(file).map_err(|e| e.to_string())?;
            let (mut env, mut step) = boss_state::restore(&bytes)?;
            let mut cache = TokCache::new();
            loop {
                match step {
                    Step::Decision(d) => {
                        let row = encode_for(&net, &d, env.rm(), &mut cache)?;
                        step = env.step(net.act_greedy(&row.into()));
                    }
                    Step::Terminal(t) => {
                        println!(
                            "{}",
                            json!({"file":file,"outcome":t.outcome,"rows":t.rows,"floor":t.floor})
                        );
                        break;
                    }
                }
            }
        }
        return Ok(());
    }
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    for file in &a[3..] {
        println!(
            "{}",
            convert(file, dir, &net).map_err(|e| format!("{file}: {e}"))?
        );
    }
    Ok(())
}
