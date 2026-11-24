//! Build a seed/relic panel, or play its rows with only the opening choice forced.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, thread,
};
use sts2_e2e::{
    env::{parse_character_for, CharacterId, Decision, E2eEnv, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};
use sts2_wire::emit::run_manager::event_option_infos;

fn opening(seed: i64, character: CharacterId) -> (E2eEnv, Box<Decision>, Vec<String>) {
    let mut env = E2eEnv::new_for(seed, character);
    let Step::Decision(d) = env.reset() else {
        panic!("seed {seed}: no opening")
    };
    assert_eq!(d.event_name.as_deref(), Some("Neow"));
    let info = event_option_infos(env.rm());
    let offers: Vec<String> = d
        .members
        .iter()
        .map(|m| {
            let idx = d.actions[m[0]]["idx"].as_u64().unwrap() as usize;
            info[idx]["label"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(offers.iter().collect::<BTreeSet<_>>().len(), 3);
    (env, d, offers)
}

fn main() {
    let a: Vec<_> = std::env::args().collect();
    let net = E2eNet::from_bytes(&fs::read(&a[2]).unwrap()).unwrap();
    let build = net.build().unwrap();
    let _scope = sts2_e2e::build::Scope::enter(build);
    let character = parse_character_for("Fool", build).unwrap();
    match a[1].as_str() {
        "panel" => {
            let names = fs::read_to_string(&a[3]).unwrap();
            let mut counts: BTreeMap<_, usize> = names
                .lines()
                .skip(1)
                .map(|l| (l.split(',').next().unwrap().to_owned(), 0))
                .collect();
            assert_eq!(counts.len(), 29);
            let n: usize = a[4].parse().unwrap();
            for seed in a[5].parse::<i64>().unwrap().. {
                let (_, _, offers) = opening(seed, character);
                for relic in &offers {
                    let c = counts.get_mut(relic).unwrap();
                    if *c < n {
                        println!("{seed},{relic}");
                        *c += 1;
                    }
                }
                if counts.values().all(|v| *v == n) {
                    break;
                }
            }
        }
        "choices" => {
            let panel = fs::read_to_string(&a[3]).unwrap();
            let mut last = None;
            let mut offers = Vec::new();
            for line in panel.lines() {
                let (seed, relic) = line.split_once(',').unwrap();
                let seed: i64 = seed.parse().unwrap();
                if last != Some(seed) {
                    offers = opening(seed, character).2;
                    last = Some(seed);
                }
                let choice = offers.iter().position(|r| r == relic).unwrap();
                println!("{seed},{relic},{choice}");
            }
        }
        "play" => {
            let panel = fs::read_to_string(&a[3]).unwrap();
            let rows: Vec<_> = panel.lines().map(|l| l.split_once(',').unwrap()).collect();
            let threads: usize = a[4].parse().unwrap();
            assert!(threads > 0);
            thread::scope(|s| {
                for w in 0..threads {
                    let rows = &rows;
                    let net = &net;
                    s.spawn(move ||{
                        let _scope=sts2_e2e::build::Scope::enter(build);
                        for &(seed,relic) in rows.iter().skip(w).step_by(threads){
                            let seed=seed.parse::<i64>().unwrap();
                            let (mut env,d,offers)=opening(seed,character);
                            let c=offers.iter().position(|r|r==relic).unwrap();
                            let mut cache=TokCache::new();
                            // Keep the tokenizer's initial observation in its per-run cache.
                            let _=encode_for(net,&d,env.rm(),&mut cache).unwrap();
                            let mut step=env.step(c);
                            loop {match step {
                                Step::Decision(d)=>{
                                    let row=encode_for(net,&d,env.rm(),&mut cache).unwrap();
                                    step=env.step(net.act_greedy(&row.into()));
                                }
                                Step::Terminal(t)=>{
                                    println!("{}",serde_json::json!({"seed":seed,"relic":relic,"won":t.won,"outcome":t.outcome,"cap":t.cap,"error":t.error,"floor":t.floor,"decisions":t.rows}));
                                    break;
                                }
                            }}
                        }
                    });
                }
            });
        }
        _ => panic!("use panel WEIGHTS RELIC_CSV N START or play WEIGHTS PANEL THREADS"),
    }
}
