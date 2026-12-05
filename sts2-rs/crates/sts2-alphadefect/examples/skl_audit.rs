//! G3-0 파일럿. 온도 1 정책으로 진행하고 경합 루트만 독립 월드로 두 번 탐색한다.
use fool_alphadefect_adapter::{obs::Frame, Host, RunConfig};
use serde_json::json;
use std::{collections::HashSet, path::Path};
use sts2_alphadefect::{ad_search::*, ad_world::EngineWorlds, model::Model};
use sts2_core::run_manager::Phase;

// 첫 비전투 결정까지 전투를 greedy로 완주한다. 종료 프레임에는 가치 부트스트랩을 더하지 않는다.
fn fight_return(
    ws: &mut EngineWorlds,
    model: &Model,
    root: &Frame,
    ctx: FightCtx,
    seed: u32,
    action: usize,
) -> Result<(f64, i32, bool), String> {
    let mut world = ws.start(seed, action)?;
    let mut path = PathAcc::new(root);
    loop {
        let f = ws.frame(&world);
        let h = &f.header;
        path.add(&Rewards::default(), &ctx, h);
        if h[hdr::STUCK] != 0 || ws.steps(&world) > 600 {
            return Err("보류 월드 전투 진행 실패".into());
        }
        if h[hdr::DONE] != 0 {
            return Ok((path.acc, h[hdr::HP], h[hdr::VICTORY] == 0));
        }
        let output = model.eval(f)?;
        if h[hdr::IN_COMBAT] == 0 {
            return Ok((path.acc + f64::from(output.value), h[hdr::HP], false));
        }
        ws.step(&mut world, output.argmax())?;
    }
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let model = Model::open("tract", Path::new(&args[1]))?;
    let limit: usize = args[2].parse().expect("루트 수");
    let sims: usize = args[3].parse().expect("시뮬레이션 수");
    let cfg = Cfg {
        tau: 0.85,
        sims,
        ..Cfg::default()
    };
    sts2_advisor::serve::install_engine();
    let w1: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../AlphaDefect-Public/tools/remote/seed_pool_w1.json"
    ))
    .unwrap();
    let hash = |s: &str| sts2_core::GameVersion::V0_114_0.run_seed_hash(s);
    let mut used: HashSet<_> = w1["seeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| hash(v.as_str().unwrap()))
        .collect();
    // 층별 할당으로 초반 엘리트만 채집하는 편향을 방지한다.
    let mut boss_count = 0;
    let mut elite_count = 0;
    for run in 0..10000 {
        let seed = format!("G3AUDIT{run:04}");
        if !used.insert(hash(&seed)) {
            continue;
        }
        fool_alphadefect_adapter::obs::COMBATS_WON.store(0, std::sync::atomic::Ordering::Relaxed);
        let (mut host, mut rm) = Host::new_run(&RunConfig {
            seed: seed.clone(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        })?;
        let mut sampled = [0; 2];
        let mut boss_floors = HashSet::new();
        let mut rng = u64::from(decision_seed(&seed, 0));
        for step in 0..10000 {
            let f = host.observe(&mut rm, step > 0)?;
            if f.choices.is_empty() || f.frame.header[hdr::DONE] != 0 {
                break;
            }
            if f.choices.len() == 1 {
                host.step(&mut rm, 0)?;
                continue;
            }
            let output = model.eval(&f.frame)?;
            let p = output.probs();
            let g = output.argmax();
            let h = f.frame.header;
            if let Some(c) = rm.combat.as_ref().filter(|c| {
                rm.phase() == Phase::Combat
                    && !c.is_over
                    && (c.is_boss || c.is_elite)
                    && h[hdr::IN_COMBAT] != 0
            }) {
                let floor = h[hdr::FLOOR];
                if c.is_boss && h[hdr::ACT] == 2 {
                    boss_floors.insert(floor);
                }
                let stratum = usize::from(c.is_boss);
                let needed = if c.is_boss {
                    boss_count < limit / 2
                } else {
                    elite_count < limit.div_ceil(2)
                };
                if needed && sampled[stratum] < 4 && gated(&p, &cfg) {
                    let room = if c.is_boss { "boss" } else { "elite" };
                    let ctx = FightCtx {
                        floor0: floor,
                        boss3_first: c.is_boss && h[hdr::ACT] == 2 && boss_floors.len() == 1,
                    };
                    let keys = frame_keys(&f.frame);
                    let groups = first_index(&keys);
                    let ids: Vec<_> = keys
                        .iter()
                        .map(|k| groups.iter().find(|(key, _)| key == k).unwrap().1)
                        .collect();
                    let mut repeats = Vec::new();
                    let mut first_pick = g;
                    for offset in [0, 1 << 30] {
                        let mut trace = Vec::new();
                        let mut ws = EngineWorlds::new(&rm, &host);
                        let out = search_with_trace(
                            &mut ws,
                            &model,
                            &f.frame,
                            &p,
                            decision_seed(&seed, step) + offset,
                            ctx,
                            &cfg,
                            Some(&mut trace),
                        )?;
                        if out.errors > 0 {
                            return Err(format!("{seed}/{step}: search errors"));
                        }
                        if out.sims == 0 {
                            break;
                        }
                        if offset == 0 {
                            first_pick = out.best;
                        }
                        repeats.push(json!({"flip":out.changed,"best":out.best,"trace":trace}));
                    }
                    if repeats.len() == 2 {
                        println!(
                            "{}",
                            json!({"seed":seed,"step":step,"room":room,"greedy":g,"p":p,"groups":ids,"repeats":repeats})
                        );
                        if args.get(4).is_some_and(|flag| flag == "--holdout") {
                            let mut request = String::new();
                            std::io::stdin()
                                .read_line(&mut request)
                                .map_err(|e| e.to_string())?;
                            match request.trim() {
                                "skip" => (),
                                "measure" => {
                                    let base = decision_seed(&seed, step) + (1 << 31);
                                    let mut ws = EngineWorlds::new(&rm, &host);
                                    ws.stop_at_macro();
                                    let mut paired = Vec::new();
                                    for s in base..base + 16 {
                                        let raw =
                                            fight_return(&mut ws, &model, &f.frame, ctx, s, g)?;
                                        let ad = if ids[g] == ids[first_pick] {
                                            raw
                                        } else {
                                            fight_return(
                                                &mut ws, &model, &f.frame, ctx, s, first_pick,
                                            )?
                                        };
                                        paired.push(json!({"seed":s,"raw":raw,"ad":ad}));
                                    }
                                    println!("{}", json!({"paired":paired}));
                                }
                                _ => return Err("보류 월드 감사 요청 누락".into()),
                            }
                        }
                        if c.is_boss {
                            boss_count += 1;
                        } else {
                            elite_count += 1;
                        }
                        sampled[stratum] += 1;
                        if boss_count + elite_count == limit {
                            return Ok(());
                        }
                        if (sampled[0] == 4 || elite_count == limit.div_ceil(2))
                            && (sampled[1] == 4 || boss_count == limit / 2)
                        {
                            break;
                        }
                    }
                }
            }
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (rng >> 11) as f64 / ((1u64 << 53) as f64);
            let mut acc = 0.;
            let action = p
                .iter()
                .position(|x| {
                    acc += x;
                    acc > u
                })
                .unwrap_or(g);
            host.step(&mut rm, action)?;
        }
    }
    Err("표본 부족".into())
}
