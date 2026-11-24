//! Compare the shipped greedy policy and full-fight, hidden-information MCTS on paired combat deals.
#[path = "support/gpu_pick.rs"]
mod gpu;
use gpu::gpu_pick;
use serde_json::json;
use std::{
    fs,
    os::unix::net::UnixStream,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
use sts2_e2e::{
    env::{bridge_action, parse_character_for, Decision, E2eEnv, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};
use sts2_mcts::{HiddenInfoMode, Mcts, MctsConfig};
use sts2_wire::emit::run_manager::event_option_infos;

type Root = (E2eEnv, Box<Decision>, TokCache);
const SIMS: u32 = 32;
#[derive(Default)]
struct RootPrior {
    hash: u64,
    actions: Vec<(sts2_core::Action, f32)>,
}
impl sts2_mcts::Policy for RootPrior {
    fn prior(
        &self,
        state: &sts2_core::CombatState,
        actions: &[sts2_core::Action],
    ) -> smallvec::SmallVec<[f32; 16]> {
        if sts2_core::search_hash(state) != self.hash {
            return sts2_mcts::UniformPolicy.prior(state, actions);
        }
        let mut p: smallvec::SmallVec<[f32; 16]> = actions
            .iter()
            .map(|a| {
                self.actions
                    .iter()
                    .find(|(action, _)| a == action)
                    .map_or(0., |(_, v)| *v)
            })
            .collect();
        let sum: f32 = p.iter().sum();
        if sum == 0. {
            return sts2_mcts::UniformPolicy.prior(state, actions);
        }
        for v in &mut p {
            *v /= sum;
        }
        p
    }
}
fn root(net: &E2eNet, line: &str) -> Option<Root> {
    let v: Vec<_> = line.split(',').collect();
    let seed = v[0].parse().unwrap();
    assert_eq!(v[2], "lost");
    let mut env = E2eEnv::new_for(
        seed,
        parse_character_for("Fool", net.build().unwrap()).unwrap(),
    );
    let Step::Decision(neow) = env.reset() else {
        panic!("no Neow")
    };
    let offers = event_option_infos(env.rm());
    let c = neow
        .members
        .iter()
        .position(|m| offers[neow.actions[m[0]]["idx"].as_u64().unwrap() as usize]["label"] == v[1])
        .unwrap();
    let mut cache = TokCache::new();
    encode_for(net, &neow, env.rm(), &mut cache).unwrap();
    let mut entry = None;
    let mut step = env.step(c);
    loop {
        match step {
            Step::Terminal(t) => {
                return (t.outcome == "lost"
                    && t.floor == 46
                    && t.rows == v[3].parse::<usize>().unwrap()
                    && env.rm().run_state.at_second_boss_point())
                .then_some(entry)
                .flatten()
            }
            Step::Decision(d) => {
                if entry.is_none() && d.is_combat() && env.rm().run_state.at_second_boss_point() {
                    entry = Some((env.clone(), d.clone(), cache.clone()));
                }
                let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                step = env.step(net.act_greedy(&row.into()));
            }
        }
    }
}
fn fight(
    net: &E2eNet,
    entry: &Root,
    combat_seed: u64,
    arm: &str,
    mut sock: Option<&mut UnixStream>,
) -> (&'static str, usize, usize) {
    let (mut env, first, mut cache) = entry.clone();
    assert!(env.redeal_hidden(combat_seed));
    let mut step = Step::Decision(first);
    let mut count = 0;
    let mut fallback = 0;
    loop {
        match step {
            Step::Terminal(t) => {
                assert!(
                    matches!(t.outcome, "won" | "lost" | "capped"),
                    "{:?}",
                    t.error
                );
                return (t.outcome, count, fallback);
            }
            Step::Decision(d) => {
                let mut selected = None;
                if arm == "mcts" && d.is_combat() {
                    let cfg = MctsConfig {
                        max_simulations: SIMS,
                        use_puct_prior: true,
                        max_rollout_depth: 24,
                        hidden_info: HiddenInfoMode::BeliefDraw,
                        seed: 0x5d8967d204f13u64.wrapping_add(count as u64),
                        ..Default::default()
                    };
                    let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                    let probs = sts2_e2e::net::softmax(&net.logits(&row.into()));
                    let mut m = Mcts::with_policy(
                        env.rm().combat.as_ref().unwrap().clone(),
                        cfg,
                        RootPrior::default(),
                    );
                    let weights = d
                        .members
                        .iter()
                        .zip(probs)
                        .flat_map(|(members, p)| {
                            members
                                .iter()
                                .filter_map(|&i| bridge_action(&d.actions[i]).ok())
                                .map(move |a| (a, (p / members.len() as f64) as f32))
                        })
                        .collect();
                    m.set_policy(RootPrior {
                        hash: sts2_core::search_hash(&m.tree.root_state),
                        actions: weights,
                    });
                    if let Ok(a) = m.try_search_n(SIMS) {
                        selected = d
                            .actions
                            .iter()
                            .position(|v| bridge_action(v).is_ok_and(|b| a == b));
                    }
                    if selected.is_none() {
                        fallback += 1
                    }
                }
                count += 1;
                if let Some(index) = selected {
                    step = env.step_action(index);
                } else {
                    let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                    let pick = if let Some(s) = sock.as_deref_mut() {
                        gpu_pick(s, &row)
                    } else {
                        net.act_greedy(&row.into())
                    };
                    step = env.step(pick);
                }
            }
        }
    }
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let arm = &a[1];
    assert!(matches!(
        arm.as_str(),
        "verify" | "instinct" | "mcts" | "parity"
    ));
    let net = E2eNet::from_bytes(&fs::read(&a[2]).unwrap()).unwrap();
    let replay = E2eNet::from_bytes(&fs::read("replay.e2ew").unwrap()).unwrap();
    let build = net.build().unwrap();
    assert_eq!(build, replay.build().unwrap());
    let text = fs::read_to_string(&a[3]).unwrap();
    let rows: Vec<_> = text.lines().skip(1).collect();
    let seeds_text = fs::read_to_string(&a[4]).unwrap();
    let seeds: Vec<u64> = seeds_text
        .lines()
        .skip(1)
        .map(|l| l.rsplit(',').next().unwrap().parse().unwrap())
        .collect();
    let out = Path::new(&a[5]);
    fs::create_dir_all(out).unwrap();
    let workers: usize = a[6].parse().unwrap();
    let ids: Vec<usize> = if arm == "verify" {
        (0..rows.len().min(110)).collect()
    } else {
        fs::read_to_string(&a[7])
            .unwrap()
            .lines()
            .map(|l| l.parse().unwrap())
            .collect()
    };
    let index = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let _scope = sts2_e2e::build::Scope::enter(build);
                let mut sock = if matches!(arm.as_str(), "instinct" | "parity") {
                    Some(UnixStream::connect("/tmp/boss-policy.sock").unwrap())
                } else { None };
                while let Some(&i) = ids.get(index.fetch_add(1,Ordering::Relaxed)) {
                    let file=out.join(format!("{i:03}.json"));
                    if file.exists() {continue;}
                    let entry=root(&replay,rows[i]);
                    let r=if arm=="verify" {
                        json!({"candidate":i,"eligible":entry.is_some()})
                    } else {
                        let entry=entry.expect("fight must qualify");
                        let partial=file.with_extension("partial");
                        let mut trials:Vec<serde_json::Value>=if partial.exists(){
                            serde_json::from_slice(&fs::read(&partial).unwrap()).unwrap()
                        } else {Vec::new()};
                        let reps=if arm=="parity"{4}else{100};
                        for j in trials.len()..reps {
                            let seed=seeds[i*100+j];
                            let (outcome,n,fallback)=fight(&net,&entry,seed,arm,sock.as_mut());
                            if arm=="parity" {
                                let reference=fight(&net,&entry,seed,"cpu",None);
                                assert_eq!((outcome,n),(reference.0,reference.1));
                            }
                            trials.push(json!({"seed":seed,"outcome":outcome,"decisions":n,"fallback":fallback}));
                            let tmp=file.with_extension("saving");
                            fs::write(&tmp,serde_json::to_vec(&trials).unwrap()).unwrap();
                            fs::rename(tmp,&partial).unwrap();
                        }
                        json!({"candidate":i,"boss":entry.1.combat.as_ref().unwrap().encounter_id,"trials":trials})
                    };
                    let tmp=file.with_extension("tmp");
                    fs::write(&tmp,serde_json::to_vec(&r).unwrap()).unwrap();
                    fs::rename(tmp,&file).unwrap();
                }
            });
        }
    });
}
