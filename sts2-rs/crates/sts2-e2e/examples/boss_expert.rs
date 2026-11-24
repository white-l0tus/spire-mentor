//! Verify d850 losses and replay their action prefixes for terminal-reward training.
#[path = "support/gpu_pick.rs"]
mod gpu;
use std::{
    fs,
    io::Write,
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

fn run(net: &E2eNet, line: &str, mode: &str, gpu: bool) {
    let f: Vec<_> = line.split_whitespace().collect();
    let seed = f[0].parse().unwrap();
    let path = format!("entries/{seed}.json");
    let diagnose = mode == "diagnose";
    let capture = mode == "capture" || diagnose;
    if capture && Path::new(&path).exists() {
        return;
    }
    let stage: usize = f[1].parse().unwrap();
    let floor: i32 = f[2].parse().unwrap();
    let rows: usize = f[4].parse().unwrap();
    for attempt in 0..if capture { 2 } else { 1 } {
        let mut socket = if !diagnose && (!capture || (attempt == 0) == gpu) {
            Some(
                UnixStream::connect(if capture {
                    "/tmp/boss-policy.sock"
                } else {
                    "/tmp/boss-expert.sock"
                })
                .unwrap(),
            )
        } else {
            None
        };
        let mut env = E2eEnv::new_for(
            seed,
            parse_character_for("Fool", net.build().unwrap()).unwrap(),
        );
        let mut cache = TokCache::new();
        let mut prefix: Vec<usize> = if capture {
            vec![]
        } else {
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap()
        };
        let mut step = env.reset();
        let mut entry = false;
        let mut idx = 0;
        loop {
            match step {
                Step::Decision(d) => {
                    let rs = &env.rm().run_state;
                    let at = d.act == 3
                        && d.floor == floor
                        && d.combat
                            .as_ref()
                            .is_some_and(|v| v.encounter_id == Some(f[3]))
                        && rs
                            .current_room
                            .is_some_and(|r| format!("{:?}", r.room_type) == "Boss")
                        && rs.at_second_boss_point() == (stage == 2);
                    if diagnose && d.act == 3 && d.floor >= floor - 1 {
                        eprintln!(
                            "{seed} {} {} {:?} {:?} {}",
                            idx,
                            d.floor,
                            d.combat.as_ref().map(|v| v.encounter_id),
                            rs.current_room.map(|r| r.room_type),
                            rs.at_second_boss_point()
                        );
                    }
                    let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                    let pick = if capture {
                        entry |= at;
                        let pick = match &mut socket {
                            Some(s) => gpu::gpu_pick(s, &row),
                            None => net.act_greedy(&row.into()),
                        };
                        if !entry {
                            prefix.push(pick);
                        }
                        pick
                    } else if idx < prefix.len() {
                        prefix[idx]
                    } else {
                        let s = socket.as_mut().unwrap();
                        if !entry {
                            assert!(at, "entry mismatch {seed}");
                            s.write_all(&(seed as u32).to_le_bytes()).unwrap();
                            entry = true;
                        }
                        gpu::gpu_pick(s, &row)
                    };
                    idx += 1;
                    step = env.step(pick);
                }
                Step::Terminal(t) => {
                    if diagnose {
                        eprintln!(
                            "{seed} terminal {} {} {} entry={entry}",
                            t.outcome, t.floor, t.rows
                        );
                        return;
                    }
                    if capture {
                        // A boss can kill the player before its first policy decision.
                        let rs = &env.rm().run_state;
                        let automatic_loss = !entry
                            && prefix.len() == t.rows
                            && rs
                                .current_encounter_idx
                                .and_then(sts2_content::encounters::by_index)
                                .is_some_and(|enc| enc.id == f[3])
                            && rs
                                .current_room
                                .is_some_and(|r| format!("{:?}", r.room_type) == "Boss");
                        if (entry || automatic_loss)
                            && t.outcome == "lost"
                            && t.floor == floor
                            && t.rows == rows
                            && t.act == 3
                            && env.rm().run_state.at_second_boss_point() == (stage == 2)
                        {
                            let tmp = format!("{path}.tmp");
                            fs::write(&tmp, serde_json::to_vec(&prefix).unwrap()).unwrap();
                            fs::rename(tmp, &path).unwrap();
                            return;
                        }
                    } else {
                        assert!(
                            (entry
                                || (idx == prefix.len()
                                    && idx == rows
                                    && t.outcome == "lost"
                                    && t.floor == floor
                                    && t.act == 3
                                    && env.rm().run_state.at_second_boss_point() == (stage == 2)))
                                && matches!(t.outcome, "won" | "lost"),
                            "unexpected {seed} {:?}",
                            t.outcome
                        );
                        let s = socket.as_mut().unwrap();
                        if !entry {
                            s.write_all(&(seed as u32).to_le_bytes()).unwrap();
                        }
                        s.write_all(&0u32.to_le_bytes()).unwrap();
                        s.write_all(&u32::from(t.outcome == "won").to_le_bytes())
                            .unwrap();
                        return;
                    }
                    break;
                }
            }
        }
    }
    eprintln!("unverified seed {seed}");
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let model = E2eNet::from_bytes(&fs::read(&a[1]).unwrap()).unwrap();
    let panel = fs::read_to_string(&a[2]).unwrap();
    let lines: Vec<_> = panel.lines().collect();
    let threads: usize = a[4].parse().unwrap();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for id in 0..threads {
            let (model, lines, next, mode) = (&model, &lines, &next, &a[3]);
            scope.spawn(move || {
                let _scope = sts2_e2e::build::Scope::enter(model.build().unwrap());
                while let Some(line) = lines.get(next.fetch_add(1, Ordering::Relaxed)) {
                    run(model, line, mode, id >= threads / 5);
                }
            });
        }
    });
}
