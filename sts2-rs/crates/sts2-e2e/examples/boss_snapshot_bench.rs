//! Minimal single-threaded evaluator for a whole-process boss-entry checkpoint.
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    thread,
    time::{Duration, Instant},
};
use sts2_core::GameVersion;
use sts2_e2e::{
    env::{parse_character_for, E2eEnv, Step},
    net::E2eNet,
    tokens::{encode, encode_for, TokCache},
};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let version = GameVersion::V0_113_0;
    let _scope = sts2_e2e::build::Scope::enter(version);
    let mut entries = Vec::new();
    let start = Instant::now();
    for source in &args[3..] {
        let e: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        let seed = e["panel_line"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<i64>()
            .unwrap();
        let mut env = E2eEnv::new_for(seed, parse_character_for("Fool", version).unwrap());
        let mut step = env.reset();
        let mut cache = TokCache::new();
        cache.set_chars(true);
        for action in e["actions"].as_array().unwrap() {
            let Step::Decision(d) = step else {
                panic!("early terminal")
            };
            encode(&d, env.rm(), &mut cache).unwrap();
            step = env.step(action.as_u64().unwrap() as usize);
        }
        let Step::Decision(ref d) = step else {
            panic!("missing boss")
        };
        assert!(d.act == 3 && env.rm().run_state.awaiting_second_boss());
        assert_eq!(
            d.combat.as_ref().unwrap().encounter_id,
            e["first_boss"].as_str()
        );
        entries.push((seed, env, step, cache));
    }
    if std::env::var_os("BOSS_RAM_BENCH").is_some() {
        fn private_dirty() -> u64 {
            fs::read_to_string("/proc/self/smaps_rollup")
                .unwrap()
                .lines()
                .find_map(|s| s.strip_prefix("Private_Dirty:"))
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<u64>()
                .unwrap()
                * 1024
        }
        let replay = start.elapsed().as_secs_f64();
        let before = private_dirty();
        let n = 64;
        let clock = Instant::now();
        let copies: Vec<_> = (0..n).map(|_| entries.clone()).collect();
        let elapsed = clock.elapsed().as_secs_f64();
        let after = private_dirty();
        println!(
            "{}",
            json!({"seed":entries[0].0,"n":n,"replay_s":replay,"clone_s":elapsed/n as f64,
            "private_dirty_bytes_per_copy":(after.saturating_sub(before))/n})
        );
        entries = copies.into_iter().last().unwrap();
    }
    fs::write(dir.join("ready"), start.elapsed().as_secs_f64().to_string()).unwrap();
    while !dir.join("go").exists() {
        if dir.join("restoring").exists() && !dir.join("restored").exists() {
            fs::write(dir.join("restored"), "1").unwrap();
        }
        thread::sleep(Duration::from_millis(1));
    }
    let net = E2eNet::from_bytes(&fs::read(&args[2]).unwrap()).unwrap();
    let mut result = Vec::new();
    for (seed, mut env, mut step, mut cache) in entries {
        let mut actions = Vec::new();
        loop {
            match step {
                Step::Decision(d) => {
                    let row = encode_for(&net, &d, env.rm(), &mut cache).unwrap();
                    let pick = net.act_greedy(&row.into());
                    actions.push(pick);
                    step = env.step(pick);
                }
                Step::Terminal(t) => {
                    result.push(json!({"seed":seed,"actions":actions,"outcome":t.outcome,"floor":t.floor,"rows":t.rows}));
                    break;
                }
            }
        }
    }
    fs::write(
        dir.join("result.json"),
        serde_json::to_vec(&result).unwrap(),
    )
    .unwrap();
}
