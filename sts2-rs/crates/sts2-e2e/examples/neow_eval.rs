//! Greedy Fool A10 Neow offer and selection counts. Stop at the opening choice.
use std::collections::{BTreeMap, BTreeSet};
use std::thread;

use sts2_e2e::env::{parse_character_for, E2eEnv, Step};
use sts2_e2e::net::E2eNet;
use sts2_e2e::tokens::{encode_for, TokCache};
use sts2_wire::emit::run_manager::event_option_infos;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 5, "neow_eval WEIGHTS FIRST_SEED COUNT THREADS");
    let net = E2eNet::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap();
    let build = net.build().unwrap();
    let character = parse_character_for("Fool", build).unwrap();
    let first: i64 = args[2].parse().unwrap();
    let count: usize = args[3].parse().unwrap();
    let workers: usize = args[4].parse().unwrap();
    assert!(workers > 0);
    let counts = thread::scope(|scope| {
        let mut jobs = Vec::new();
        for worker in 0..workers {
            let net = &net;
            jobs.push(scope.spawn(move || {
                let _scope = sts2_e2e::build::Scope::enter(build);
                let mut totals = BTreeMap::<String, [u64; 2]>::new();
                for offset in (worker..count).step_by(workers) {
                    let seed = first + i64::try_from(offset).unwrap();
                    let mut env = E2eEnv::new_for(seed, character);
                    let Step::Decision(d) = env.reset() else {
                        panic!("seed {seed} terminal at reset")
                    };
                    assert_eq!(d.event_name.as_deref(), Some("Neow"), "seed {seed}");
                    let row = encode_for(net, &d, env.rm(), &mut TokCache::new()).unwrap();
                    let chosen = net.act_greedy(&row.into());
                    let info = event_option_infos(env.rm());
                    let mut seen = BTreeSet::new();
                    for (class, members) in d.members.iter().enumerate() {
                        let slot = d.actions[members[0]]["idx"].as_u64().unwrap() as usize;
                        let label = info[slot]["label"].as_str().unwrap();
                        assert!(seen.insert(label), "duplicate option on seed {seed}");
                        let n = totals.entry(label.to_owned()).or_default();
                        n[0] += 1;
                        n[1] += u64::from(class == chosen);
                    }
                }
                totals
            }));
        }
        let mut merged = BTreeMap::<String, [u64; 2]>::new();
        for job in jobs {
            for (name, [offers, picks]) in job.join().unwrap() {
                let n = merged.entry(name).or_default();
                n[0] += offers;
                n[1] += picks;
            }
        }
        merged
    });
    assert_eq!(counts.values().map(|n| n[1]).sum::<u64>(), count as u64);
    println!(
        "{}",
        serde_json::json!({"first_seed":first,"runs":count,"offered_picked":counts})
    );
}
