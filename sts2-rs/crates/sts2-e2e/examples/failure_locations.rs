//! Play complete Fool A10 runs and retain the terminal room and combat identity.
#[path = "support/gpu_pick.rs"]
mod gpu;
use serde_json::{json, Value};
use std::{
    fs,
    os::unix::net::UnixStream,
    sync::atomic::{AtomicI64, Ordering},
    thread,
};
use sts2_e2e::{
    env::{parse_character_for, E2eEnv, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};

fn play(net: &E2eNet, seed: i64, mut socket: Option<&mut UnixStream>) -> Value {
    let mut env = E2eEnv::new_for(
        seed,
        parse_character_for("Fool", net.build().unwrap()).unwrap(),
    );
    let mut cache = TokCache::new();
    let mut step = env.reset();
    let mut last_fight = None;
    let mut last_event = None;
    loop {
        match step {
            Step::Decision(d) => {
                if let Some(view) = &d.combat {
                    last_fight = Some((d.act, d.floor, view.room, view.encounter_id));
                } else {
                    last_fight = None;
                }
                if let Some(event) = &d.event_name {
                    last_event = Some((d.act, d.floor, event.clone()));
                }
                let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                let pick = match socket.as_deref_mut() {
                    Some(s) => gpu::gpu_pick(s, &row),
                    None => net.act_greedy(&row.into()),
                };
                step = env.step(pick);
            }
            Step::Terminal(t) => {
                let rs = &env.rm().run_state;
                let room = rs.current_room.map(|r| format!("{:?}", r.room_type));
                let combat = last_fight.filter(|(a, f, _, _)| *a == t.act && *f == t.floor);
                let encounter = combat.and_then(|c| c.3).or_else(|| {
                    if matches!(room.as_deref(), Some("Boss" | "Elite" | "Monster")) {
                        rs.current_encounter_idx
                            .and_then(sts2_content::encounters::by_index)
                            .map(|e| e.id)
                    } else {
                        None
                    }
                });
                let tier = encounter
                    .and_then(sts2_content::encounters::find)
                    .map(|e| format!("{:?}", e.tier));
                let boss_stage = if room.as_deref() == Some("Boss") {
                    Some(if rs.at_second_boss_point() { 2 } else { 1 })
                } else {
                    None
                };
                let event = last_event
                    .filter(|(a, f, _)| *a == t.act && *f == t.floor)
                    .map(|e| e.2);
                let loss_to = if t.outcome == "lost" {
                    Some(match room.as_deref() {
                        Some("Boss") => "act_boss",
                        Some("Elite") => "elite",
                        _ if tier.as_deref() == Some("Elite") => "elite",
                        _ if combat.is_some() || encounter.is_some() => "other_combat",
                        _ => "noncombat_or_unobserved",
                    })
                } else {
                    None
                };
                return json!({"seed":seed,"outcome":t.outcome,"act":t.act,"sim_floor":t.floor,"displayed_floor":rs.game_floor(),"room":room,"encounter":encounter,"encounter_tier":tier,"event":event,"boss_number_in_act":boss_stage,"loss_to":loss_to,"decisions":t.rows,"cap":t.cap,"error":t.error});
            }
        }
    }
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let net = E2eNet::from_bytes(&fs::read(&a[1]).unwrap()).unwrap();
    let build = net.build().unwrap();
    let start = a[2].parse::<i64>().unwrap();
    let end = start + a[3].parse::<i64>().unwrap();
    let cpu = a[4].parse::<usize>().unwrap();
    let streams = a[5].parse::<usize>().unwrap();
    let next = AtomicI64::new(start);
    thread::scope(|s| {
        for worker in 0..cpu + streams {
            let net = &net;
            let next = &next;
            s.spawn(move || {
                let _scope = sts2_e2e::build::Scope::enter(build);
                let mut socket =
                    (worker >= cpu).then(|| UnixStream::connect("/tmp/boss-policy.sock").unwrap());
                loop {
                    let seed = next.fetch_add(1, Ordering::Relaxed);
                    if seed >= end {
                        break;
                    }
                    println!("{}", play(net, seed, socket.as_mut()));
                }
            });
        }
    });
}
