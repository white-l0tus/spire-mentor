//! Fork at the first Act 3 boss and validate the baseline against the historical terminal record.
#[path = "support/gpu_pick.rs"]
mod gpu;
use serde_json::{json, Value};
use std::{
    fs,
    os::unix::net::UnixStream,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
use sts2_e2e::{
    env::{parse_character_for, E2eEnv, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};

#[derive(serde::Serialize, serde::Deserialize)]
struct Entry {
    version: u8,
    panel_line: String,
    first_boss: String,
    actions: Vec<usize>,
}

fn evaluate(base: &E2eNet, expert: &E2eNet, line: &str, use_gpu: bool) -> Option<Value> {
    let f: Vec<_> = line.split_whitespace().collect();
    let seed: i64 = f[0].parse().unwrap();

    let mut expert_sock =
        use_gpu.then(|| UnixStream::connect("/tmp/boss-eval-policy.sock").unwrap());
    let mut env = E2eEnv::new_for(
        seed,
        parse_character_for("Fool", base.build().unwrap()).unwrap(),
    );
    let mut cache = TokCache::new();
    let mut step = env.reset();
    let mut entry = None;
    let mut first_encounter = None;
    let mut last_fight = None;
    let mut idx = 0;
    let entry_path = format!("first-boss/{seed}.json");
    let stored: Option<Entry> = if Path::new(&entry_path).exists() {
        Some(serde_json::from_slice(&fs::read(&entry_path).unwrap()).unwrap())
    } else {
        None
    };
    if let Some(e) = &stored {
        assert!(e.version == 1 && e.panel_line == line);
    }
    let mut baseline_sock = (use_gpu && stored.is_none())
        .then(|| UnixStream::connect("/tmp/boss-policy.sock").unwrap());
    let mut actions = Vec::new();
    let history_path = format!("../entries/{seed}.json");
    let history: Vec<usize> = if stored.is_none() && Path::new(&history_path).exists() {
        serde_json::from_slice(&fs::read(history_path).unwrap()).unwrap()
    } else {
        Vec::new()
    };
    loop {
        match step {
            Step::Decision(d) => {
                last_fight = d
                    .combat
                    .as_ref()
                    .and_then(|v| v.encounter_id)
                    .map(|id| (d.act, d.floor, id));
                if entry.is_none()
                    && d.act == 3
                    && d.is_combat()
                    && env.rm().run_state.awaiting_second_boss()
                {
                    first_encounter = d.combat.as_ref().and_then(|v| v.encounter_id);
                    if let Some(e) = &stored {
                        assert_eq!(idx, e.actions.len());
                        assert_eq!(first_encounter, Some(e.first_boss.as_str()));
                    }
                    entry = Some((env.clone(), Step::Decision(d.clone()), cache.clone(), idx));
                }
                if stored.is_some() && entry.is_some() {
                    break;
                }
                let row = encode_for(base, &d, env.rm(), &mut cache).unwrap();
                let pick = if let Some(e) = &stored {
                    e.actions[idx]
                } else if entry.is_none() && idx < history.len() {
                    history[idx]
                } else {
                    match &mut baseline_sock {
                        Some(s) => gpu::gpu_pick(s, &row),
                        None => base.act_greedy(&row.into()),
                    }
                };
                if stored.is_none() && entry.is_none() {
                    actions.push(pick);
                }
                idx += 1;
                step = env.step(pick);
            }
            Step::Terminal(t) => {
                let rs = &env.rm().run_state;
                let encounter = last_fight
                    .filter(|(a, fl, _)| *a == t.act && *fl == t.floor)
                    .map(|x| x.2)
                    .or_else(|| {
                        rs.current_encounter_idx
                            .and_then(sts2_content::encounters::by_index)
                            .map(|e| e.id)
                    });
                if t.act != 3
                    || t.outcome != f[1]
                    || rs.at_second_boss_point() != (f[2] == "2")
                    || t.floor != f[3].parse::<i32>().unwrap()
                    || encounter != Some(f[4])
                    || t.rows != f[5].parse::<usize>().unwrap()
                {
                    return None;
                }
                break;
            }
        }
    }
    let Some((mut env, mut step, mut cache, entry_idx)) = entry else {
        return None;
    };
    if let Ok(raw) = fs::read(format!("rows/{seed}.json")) {
        let prior: Value = serde_json::from_slice(&raw).unwrap();
        if prior["entry_decision"].as_u64() != Some(entry_idx as u64)
            || prior["first_boss"].as_str() != first_encounter
        {
            return None;
        }
    }
    if stored.is_none() {
        let saved = Entry {
            version: 1,
            panel_line: line.to_string(),
            first_boss: first_encounter.unwrap().to_string(),
            actions,
        };
        assert_eq!(saved.actions.len(), entry_idx);
        let tmp = format!("{entry_path}.tmp");
        fs::write(&tmp, serde_json::to_vec(&saved).unwrap()).unwrap();
        fs::rename(tmp, &entry_path).unwrap();
    }
    if Path::new(&format!("rows/{seed}.json")).is_file() {
        return Some(Value::Null);
    }
    loop {
        match step {
            Step::Decision(d) => {
                let row = encode_for(expert, &d, env.rm(), &mut cache).unwrap();
                let pick = match &mut expert_sock {
                    Some(s) => gpu::gpu_pick(s, &row),
                    None => expert.act_greedy(&row.into()),
                };
                step = env.step(pick);
            }
            Step::Terminal(t) => {
                assert!(matches!(t.outcome, "won" | "lost" | "capped") && t.error.is_none());
                return Some(
                    json!({"seed":seed,"baseline":f[1],"baseline_stage":f[2],"expert":t.outcome,
                    "expert_stage":if env.rm().run_state.at_second_boss_point(){2}else{1},
                    "entry_decision":entry_idx,"first_boss":first_encounter,"expert_floor":t.floor,"expert_decisions":t.rows,"backend":if use_gpu{"gpu"}else{"cpu"}}),
                );
            }
        }
    }
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let base = E2eNet::from_bytes(&fs::read(&a[1]).unwrap()).unwrap();
    let expert = E2eNet::from_bytes(&fs::read(&a[2]).unwrap()).unwrap();
    let panel = fs::read_to_string(&a[3]).unwrap();
    let lines: Vec<_> = panel.lines().collect();
    fs::create_dir_all("first-boss").unwrap();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for id in 0..40 {
            let (base, expert, lines, next) = (&base, &expert, &lines, &next);
            scope.spawn(move || {
                let _scope = sts2_e2e::build::Scope::enter(base.build().unwrap());
                while let Some(line) = lines.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let seed = line.split_whitespace().next().unwrap();
                    let path = format!("rows/{seed}.json");
                    if Path::new(&path).exists()
                        && Path::new(&format!("first-boss/{seed}.json")).exists()
                    {
                        continue;
                    }
                    let gpu = if let Ok(raw) = fs::read(&path) {
                        serde_json::from_slice::<Value>(&raw).unwrap()["backend"] == "gpu"
                    } else {
                        id >= 8 && std::env::var_os("BOSS_EVAL_CPU_ONLY").is_none()
                    };
                    if let Some(row) = evaluate(base, expert, line, gpu)
                        .or_else(|| evaluate(base, expert, line, !gpu))
                    {
                        if row.is_null() {
                            continue;
                        }
                        let tmp = format!("{path}.tmp");
                        fs::write(&tmp, row.to_string()).unwrap();
                        fs::rename(tmp, path).unwrap();
                    } else {
                        eprintln!("unverified {seed}");
                    }
                }
            });
        }
    });
}
