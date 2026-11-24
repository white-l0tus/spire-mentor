use super::gpu;
use serde_json::json;
use std::{
    fs,
    os::unix::net::UnixStream,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
use sts2_core::{potions::CharacterId, run_manager::Phase};
use sts2_e2e::{
    env::{boss_state, new_run_for, Driver, Next, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache, TokRow},
};

fn pick(net: &E2eNet, s: &mut Option<UnixStream>, row: TokRow) -> usize {
    match s {
        Some(s) => gpu::gpu_pick(s, &row),
        None => net.act_greedy(&row.into()),
    }
}
fn write(path: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, bytes)
        .and_then(|()| fs::rename(tmp, path))
        .map_err(|e| e.to_string())
}
fn play(line: &str, base: &E2eNet, expert: &E2eNet, gpu: bool) -> Result<(), String> {
    let fields: Vec<_> = line.split_whitespace().collect();
    let seed = fields[0].parse().map_err(|_| "invalid seed")?;
    let mut baseline_socket = gpu.then(|| UnixStream::connect("/tmp/boss-policy.sock").unwrap());
    let mut expert_socket = gpu.then(|| UnixStream::connect("/tmp/boss-eval-policy.sock").unwrap());
    let mut rm = new_run_for(seed, CharacterId::Fool, 10);
    let mut drv = Driver::new(seed);
    let mut cache = TokCache::new();
    let mut prefix = Vec::new();
    let mut payload = None;
    let mut expert_entry = None;
    let mut first_boss = None;
    let mut last_fight = None;
    let known = match fs::read(format!("../entries/{seed}.json")) {
        Ok(raw) => serde_json::from_slice::<Vec<usize>>(&raw).map_err(|e| e.to_string())?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e.to_string()),
    };
    loop {
        let (action, kind) = match drv.peek(&mut rm) {
            Next::Forced(f) => (f.action, f.kind),
            Next::Decision(d) => {
                last_fight = d
                    .combat
                    .as_ref()
                    .and_then(|v| v.encounter_id)
                    .map(|id| (d.act, d.floor, id));
                let row = encode_for(base, &d, &rm, &mut cache)?;
                if payload.is_some() && expert_entry.is_none() {
                    if !rm.run_state.awaiting_second_boss() || !d.is_combat() {
                        return Err("unexpected boss entry".into());
                    }
                    first_boss = d.combat.as_ref().and_then(|v| v.encounter_id);
                    let (env, step) = boss_state::restore(payload.as_deref().unwrap())?;
                    let Step::Decision(ref restored) = step else {
                        return Err("restored terminal".into());
                    };
                    let mut tokens = TokCache::new();
                    if d.actions != restored.actions
                        || d.members != restored.members
                        || encode_for(expert, restored, env.rm(), &mut tokens)? != row
                    {
                        return Err("entry restore mismatch".into());
                    }
                    expert_entry = Some((env, step, tokens));
                }
                let choice = if payload.is_none() && prefix.len() < known.len() {
                    known[prefix.len()]
                } else {
                    pick(base, &mut baseline_socket, row)
                };
                if payload.is_none() {
                    prefix.push(choice);
                }
                d.class_action(choice)?
            }
            Next::Terminal(t) => {
                let rs = &rm.run_state;
                let encounter = last_fight
                    .filter(|(act, floor, _)| *act == t.act && *floor == t.floor)
                    .map(|v| v.2)
                    .or_else(|| {
                        rs.current_encounter_idx
                            .and_then(sts2_content::encounters::by_index)
                            .map(|e| e.id)
                    });
                if t.act != 3
                    || t.outcome != fields[1]
                    || rs.at_second_boss_point() != (fields[2] == "2")
                    || t.floor.to_string() != fields[3]
                    || encounter != Some(fields[4])
                    || t.rows.to_string() != fields[5]
                {
                    return Err("historical baseline mismatch".into());
                }
                break;
            }
        };
        let before = (payload.is_none()
            && rm.run_state.act_index == 3
            && rm.phase() == Phase::MapChoice
            && action["action"] == "move")
            .then(|| (rm.clone(), drv.clone()));
        drv.apply(&mut rm, &action, kind)?;
        if let Some((source, driver)) = before.filter(|_| rm.run_state.awaiting_second_boss()) {
            payload = Some(boss_state::serialize(&source, &driver, &action, kind)?);
        }
    }
    let (mut env, mut step, mut tokens) = expert_entry.ok_or("missing entry")?;
    loop {
        match step {
            Step::Decision(d) => {
                let row = encode_for(expert, &d, env.rm(), &mut tokens)?;
                step = env.step(pick(expert, &mut expert_socket, row));
            }
            Step::Terminal(t) => {
                if !matches!(t.outcome, "won" | "lost" | "capped") || t.error.is_some() {
                    return Err("invalid expert terminal".into());
                }
                let result = json!({"seed":seed,"baseline":fields[1],"baseline_stage":fields[2],"expert":t.outcome,
                    "expert_stage":if env.rm().run_state.at_second_boss_point(){2}else{1},
                    "entry_decision":prefix.len(),"first_boss":first_boss,"expert_floor":t.floor,"expert_decisions":t.rows,"backend":if gpu{"gpu"}else{"cpu"}});
                let history =
                    json!({"version":1,"panel_line":line,"first_boss":first_boss,"actions":prefix});
                write(
                    &format!("first-boss/{seed}.json"),
                    history.to_string().as_bytes(),
                )?;
                write(
                    &format!("payloads/{seed}.boss"),
                    payload.as_deref().ok_or("missing payload")?,
                )?;
                return write(&format!("rows/{seed}.json"), result.to_string().as_bytes());
            }
        }
    }
}
pub(super) fn run() {
    let a: Vec<_> = std::env::args().collect();
    let base = E2eNet::from_bytes(&fs::read(&a[1]).unwrap()).unwrap();
    let expert = E2eNet::from_bytes(&fs::read(&a[2]).unwrap()).unwrap();
    let panel = fs::read_to_string(&a[3]).unwrap();
    let lines: Vec<_> = panel.lines().collect();
    fs::create_dir_all("payloads").unwrap();
    let next = AtomicUsize::new(0);
    let errors = AtomicUsize::new(0);
    thread::scope(|scope| {
        for id in 0..40 {
            let (base, expert, lines, next, errors) = (&base, &expert, &lines, &next, &errors);
            scope.spawn(move || {
                let _scope = sts2_e2e::build::Scope::enter(base.build().unwrap());
                while let Some(line) = lines.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let seed = line.split_whitespace().next().unwrap();
                    if Path::new(&format!("rows/{seed}.json")).exists() {
                        continue;
                    }
                    let gpu = id >= 8;
                    if let Err(e) =
                        play(line, base, expert, gpu).or_else(|_| play(line, base, expert, !gpu))
                    {
                        eprintln!("{seed}: {e}");
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "some forward runs need attention"
    );
}
