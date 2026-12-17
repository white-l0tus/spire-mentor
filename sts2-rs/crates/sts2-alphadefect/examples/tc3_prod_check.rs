//! The shipped `tactical_calc_ver` 3 columns (`fool_alphadefect_adapter::obs::turn_search`,
//! and the frames they end in) against the audit's reference solver, by model-free replay of
//! `experiments/_shared_cache/tc3_80runs_v0115/`. The reference is the one
//! `tc3_stage1_bench.rs` measures itself against (`solve`, included from the same file).
//!
//! `tc3_prod_check parity --recs DIR [--jobs 6]`: every candidate of every decision at caps 256
//! and 1024; exits 1 on any difference.
//! `tc3_prod_check lat --recs DIR`: time of the shipped search alone, one thread.
#![allow(clippy::all, clippy::pedantic, dead_code, unused_imports)]
#![recursion_limit = "512"]

mod bench {
    include!("/home/bluearan/sts2/experiments/tc3_release_bench/src/bench.rs");

    use fool_alphadefect_adapter::obs::{tac, turn_search::turn_search};

    const CAPS: [usize; 2] = [256, 1024];

    #[derive(Default)]
    struct Tally {
        runs: usize,
        decisions: usize,
        values: usize,
        /// Differing values by cap and column.
        bad: [[usize; 3]; 2],
        nodes_bad: usize,
        nodes_seen: usize,
        frame_values: usize,
        frame_bad: usize,
        /// Frames of a decision the block was not computed on.
        blank: usize,
        blank_values: usize,
        blank_standing: usize,
        fired: [usize; 3],
        ns: [Vec<u64>; 2],
    }

    fn choices(host: &Host, rm: &RunManager) -> Vec<Choice> {
        let st = rm.combat.as_ref().expect("fight");
        host.actions()
            .iter()
            .map(|a| {
                let _ = st;
                Choice::Core(match *a {
                    RunAction::EndTurn => Action::EndTurn,
                    RunAction::PlayCard { hand_idx, target } => {
                        Action::PlayCard { hand_index: hand_idx as u8, target: target.map(|t| t as u8) }
                    }
                    RunAction::DrinkPotion { potion_slot, target } => {
                        Action::DrinkPotion { potion_slot: potion_slot as u8, target: target.map(|t| t as u8) }
                    }
                    ref x => panic!("{x:?} in a fight decision"),
                })
            })
            .collect()
    }

    fn replay_chunk(chunk: &[Value], check: bool) -> Tally {
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        sts2_core::event_log::arm_new_combats(true);
        let mut t = Tally::default();
        let mut carry = ObsState::default();
        carry.set_format(chunk[0]["obs_format"].as_u64().unwrap() as _);
        if check {
            carry.set_tactical(3);
            carry.set_turn_cap(1024);
        }
        for rec in chunk {
            let acts: Vec<usize> =
                rec["actions"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let decs = rec["decisions"].as_array().unwrap();
            let mut di = 0;
            let steps = walk(
                rec["seed"].as_str().unwrap(),
                character_of(rec["character"].as_str().unwrap()),
                GameMode::parse(rec["mode"].as_str().unwrap()).unwrap(),
                &mut carry,
                |host, rm, frame, info| {
                    let act = *acts.get(info.step).ok_or("replay ran past the recording")?;
                    if !info.dec {
                        return Ok(act);
                    }
                    assert_eq!(decs[di][0].as_u64(), Some(info.step as u64), "recorded decision");
                    di += 1;
                    t.decisions += 1;
                    let st = rm.combat.as_ref().expect("fight");
                    let acts = choices(host, rm);
                    for (ci, &cap) in CAPS.iter().enumerate() {
                        let t0 = Instant::now();
                        let got = turn_search(st, &acts, cap);
                        t.ns[ci].push(t0.elapsed().as_nanos() as u64);
                        if !check {
                            continue;
                        }
                        let cands = cands_of(host, rm);
                        let want = solve(st, &cands, cap, false, true);
                        let c = c3(&want);
                        assert_eq!((c.len(), got.cols.len()), (info.nc, info.nc));
                        if got.nodes > 0 {
                            t.nodes_seen += 1;
                            t.nodes_bad += usize::from(got.nodes != want.nodes);
                        }
                        let mut any = false;
                        for (w, g) in c.iter().zip(&got.cols) {
                            let g = [g.regret, i32::from(g.misses_win), g.waste];
                            for k in 0..3 {
                                t.values += 1;
                                t.bad[ci][k] += usize::from(w[k] != g[k]);
                                any |= w[k] != g[k];
                            }
                        }
                        if any {
                            eprintln!("MISMATCH cap {cap} {} step {}", rec["seed"], info.step);
                        }
                        if cap == 1024 {
                            // The frame the model gets: the same numbers, normalised.
                            assert_eq!(frame.xc.len(), info.nc * tac::CAND_TURN);
                            // No enemy stands (or the fight is settling): the whole block reads "not
                            // computed", in every version, whatever the search would have said.
                            let valid = frame.xg[tac::g::VALID] == 1.;
                            if !valid {
                                t.blank += 1;
                                let standing = st.enemy_uids.iter().filter(|&&u| st.creatures.iter().any(|c| c.id == u.0 && c.current_hp > 0)).count();
                                t.blank_standing += standing;
                            }
                            let hp = st.player.current_hp.max(1) as f32;
                            for (w, row) in c.iter().zip(frame.xc.chunks(tac::CAND_TURN)) {
                                let n = [
                                    tac::ratio(w[0] as f32, enemy_hp_sum(st) as f32, 0., 2.),
                                    w[1] as f32,
                                    tac::ratio(w[2] as f32, hp, 0., 2.),
                                ];
                                for k in 0..3 {
                                    if !valid {
                                        t.blank_values += usize::from(n[k] != 0.);
                                        t.frame_bad += usize::from(row[tac::CAND + k].to_bits() != 0);
                                        continue;
                                    }
                                    t.frame_values += 1;
                                    t.fired[k] += usize::from(n[k] > 0.);
                                    t.frame_bad += usize::from(n[k].to_bits() != row[tac::CAND + k].to_bits());
                                }
                            }
                        }
                    }
                    Ok(act)
                },
                |_, _| {},
            )
            .unwrap_or_else(|e| panic!("replay {} {}: {e}", rec["tag"], rec["seed"]));
            assert_eq!((steps, di), (acts.len(), decs.len()), "replay length");
            t.runs += 1;
        }
        t
    }

    pub fn prod_main() {
        let v: Vec<String> = std::env::args().skip(1).collect();
        let mode = v.first().cloned().unwrap_or_default();
        let mut kv = HashMap::new();
        for p in v.get(1..).unwrap_or(&[]).chunks(2) {
            kv.insert(p[0].trim_start_matches("--").to_string(), p[1].clone());
        }
        let o = Opt { kv };
        let check = match mode.as_str() {
            "parity" => true,
            "lat" => false,
            _ => {
                eprintln!("usage: tc3_prod_check parity|lat --recs DIR [--jobs N]");
                std::process::exit(2);
            }
        };
        sts2_advisor::serve::install_engine();
        let jobs: usize = if check { o.or("jobs", "6").parse().unwrap() } else { 1 };
        let chunks = load_chunks(o.get("recs"), 999);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let wall = Instant::now();
        let parts: Vec<Tally> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..jobs)
                .map(|_| {
                    s.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(c) = chunks.get(i) else { return out };
                            out.push(replay_chunk(c, check));
                        }
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().expect("worker")).collect()
        });
        let mut a = Tally::default();
        for p in parts {
            a.runs += p.runs;
            a.decisions += p.decisions;
            a.values += p.values;
            a.nodes_bad += p.nodes_bad;
            a.nodes_seen += p.nodes_seen;
            a.frame_values += p.frame_values;
            a.frame_bad += p.frame_bad;
            a.blank += p.blank;
            a.blank_values += p.blank_values;
            a.blank_standing += p.blank_standing;
            for k in 0..3 {
                a.fired[k] += p.fired[k];
                a.bad[0][k] += p.bad[0][k];
                a.bad[1][k] += p.bad[1][k];
            }
            for (x, y) in a.ns.iter_mut().zip(p.ns) {
                x.extend(y);
            }
        }
        let mut ms = Map::new();
        for (cap, ns) in CAPS.iter().zip(&mut a.ns) {
            ns.sort_unstable();
            let q = |p: f64| ns[((ns.len() - 1) as f64 * p) as usize] as f64 / 1e6;
            ms.insert(cap.to_string(), json!({
                "mean": ns.iter().sum::<u64>() as f64 / ns.len() as f64 / 1e6,
                "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": q(1.0),
            }));
        }
        println!("{}", json!({
            "mode": mode, "jobs": jobs, "runs": a.runs, "decisions": a.decisions,
            "values": a.values, "mismatches_cap256": a.bad[0], "mismatches_cap1024": a.bad[1],
            "node_counts": a.nodes_seen, "node_count_mismatches": a.nodes_bad,
            "frame_values": a.frame_values, "frame_mismatches": a.frame_bad,
            "frames_not_computed": a.blank, "values_dropped_there": a.blank_values, "enemies_standing_there": a.blank_standing,
            "fired_cap1024": a.fired,
            "ms_per_decision": ms, "wall_s": wall.elapsed().as_secs_f64(),
        }));
        let bad: usize = a.bad.iter().flatten().sum::<usize>() + a.frame_bad;
        if bad != 0 {
            std::process::exit(1);
        }
    }
}

fn main() {
    bench::prod_main()
}
