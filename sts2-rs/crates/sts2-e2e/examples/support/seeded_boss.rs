//! Restore a v1 pre-boss snapshot with a fresh set of combat streams before the opening draw.
use crate::gpu;
use ciborium::Value;
use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
use std::{
    fs,
    io::{Read, Write},
    os::unix::net::UnixStream,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
use sts2_core::{run_rng_set::RunRngSet, GameVersion};
use sts2_e2e::{
    env::{boss_state, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};

fn seeded(original: &Value, seed: u64) -> Vec<u8> {
    let mut ck = original.clone();
    let map = ck.as_map_mut().unwrap();
    let field = |name: &str| {
        map.iter()
            .position(|(k, _)| k.as_text() == Some(name))
            .unwrap()
    };
    let pin = field("pin_seed");
    let cursor = field("cursors");
    let streams = RunRngSet::new_for(GameVersion::V0_113_0, seed);
    if map[pin].1 != Value::Null {
        map[pin].1 = Value::from((seed % i32::MAX as u64) as i32);
    }
    // Slot order is the v1 boss_state::streams wire format. The map and reward streams stay historical.
    let slots = map[cursor].1.as_array_mut().unwrap();
    assert_eq!(slots.len(), 17);
    for (i, stream) in [
        (1, streams.shuffle),
        (3, streams.combat_card_generation),
        (4, streams.combat_potion_generation),
        (5, streams.combat_card_selection),
        (6, streams.combat_energy_costs),
        (7, streams.combat_targets),
        (8, streams.monster_ai),
        (9, streams.niche),
        (10, streams.combat_orbs),
    ] {
        slots[i] = Value::Array(vec![Value::from(stream.seed()), Value::from(0)]);
    }
    let mut out = ZlibEncoder::new(Vec::new(), Compression::fast());
    ciborium::into_writer(&ck, &mut out).unwrap();
    out.finish().unwrap()
}

pub(super) fn run() {
    let a: Vec<_> = std::env::args().collect();
    let net = E2eNet::from_bytes(&fs::read(&a[1]).unwrap()).unwrap();
    let panel = fs::read_to_string(&a[2]).unwrap();
    let lines: Vec<_> = panel.lines().collect();
    let next = AtomicUsize::new(0);
    let dir = Path::new(&a[3]);
    fs::create_dir_all(dir).unwrap();
    thread::scope(|scope| {
        for _ in 0..a[5].parse().unwrap() {
            scope.spawn(|| {
                let _scope = sts2_e2e::build::Scope::enter(net.build().unwrap());
                let mut socket = if a[4] == "cpu" {
                    None
                } else {
                    Some(UnixStream::connect(&a[4]).unwrap())
                };
                while let Some(line) = lines.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut fields = line.split_whitespace();
                    let state = fields.next().unwrap();
                    let dest = dir.join(format!("{state}.csv"));
                    if dest.exists() {
                        continue;
                    }
                    let data = fs::read(format!("payloads/{state}.boss")).unwrap();
                    let original: Value =
                        ciborium::from_reader(ZlibDecoder::new(&data[..])).unwrap();
                    let capture = a.get(6).is_some_and(|arg| arg == "--features");
                    let all_decisions =
                        a.get(6).is_some_and(|arg| arg == "--second-boss-decisions");
                    let mut records = Vec::new();
                    let mut result = String::new();
                    for seed in fields.map(|x| x.parse::<u64>().unwrap()) {
                        let (mut env, mut step) =
                            boss_state::restore(&seeded(&original, seed)).unwrap();
                        let mut cache = TokCache::new();
                        let mut second = false;
                        let mut decisions = 0usize;
                        let mut entries: [Option<[u8; 1024]>; 2] = [None, None];
                        loop {
                            match step {
                                Step::Decision(d) => {
                                    second |=
                                        d.is_combat() && env.rm().run_state.at_second_boss_point();
                                    let row = encode_for(&net, &d, env.rm(), &mut cache).unwrap();
                                    let stage = usize::from(second);
                                    let save_entry =
                                        capture && d.is_combat() && entries[stage].is_none();
                                    let save_decision = all_decisions
                                        && d.is_combat()
                                        && env.rm().run_state.at_second_boss_point();
                                    if save_entry || save_decision {
                                        socket
                                            .as_mut()
                                            .expect("feature server required")
                                            .write_all(&0u32.to_le_bytes())
                                            .unwrap();
                                    }
                                    let pick = match socket.as_mut() {
                                        Some(s) => gpu::gpu_pick(s, &row),
                                        None => net.act_greedy(&row.into()),
                                    };
                                    if save_decision {
                                        let mut embedding = [0u8; 512];
                                        socket
                                            .as_mut()
                                            .unwrap()
                                            .read_exact(&mut embedding)
                                            .unwrap();
                                        records.extend_from_slice(&embedding);
                                        decisions += 1;
                                    } else if save_entry {
                                        let mut feature = [0u8; 1024];
                                        socket.as_mut().unwrap().read_exact(&mut feature).unwrap();
                                        entries[stage] = Some(feature);
                                    }
                                    step = env.step(pick);
                                }
                                Step::Terminal(t) => {
                                    assert!(
                                        t.error.is_none() && matches!(t.outcome, "won" | "lost"),
                                        "{state}/{seed}: {t:?}"
                                    );
                                    second |= env.rm().run_state.at_second_boss_point();
                                    assert!(second || t.outcome == "lost");
                                    if capture {
                                        for (i, entry) in entries.iter().enumerate() {
                                            if let Some(embedding) = entry {
                                                records.extend_from_slice(
                                                    &u32::try_from(seed).unwrap().to_le_bytes(),
                                                );
                                                records.push((i + 1) as u8);
                                                records.push(u8::from(if i == 0 {
                                                    second
                                                } else {
                                                    t.outcome == "won"
                                                }));
                                                records.extend_from_slice(embedding);
                                            }
                                        }
                                    }
                                    if all_decisions {
                                        result += &format!(
                                            "{state},{seed},{},{},{}\n",
                                            u8::from(second),
                                            u8::from(t.outcome == "won"),
                                            decisions
                                        );
                                        break;
                                    }
                                    result += &format!(
                                        "{state},{seed},{},{}\n",
                                        u8::from(second),
                                        u8::from(t.outcome == "won")
                                    );
                                    break;
                                }
                            }
                        }
                    }
                    if capture || all_decisions {
                        let tmp = dest.with_extension("features.tmp");
                        fs::write(&tmp, records).unwrap();
                        fs::rename(tmp, dest.with_extension("features")).unwrap();
                    }
                    let tmp = dest.with_extension("tmp");
                    fs::write(&tmp, result).unwrap();
                    fs::rename(tmp, dest).unwrap();
                }
            });
        }
    });
}
