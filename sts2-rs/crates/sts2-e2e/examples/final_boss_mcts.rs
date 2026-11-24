//! Search fixed boss-entry positions using open-loop UCT with observable legal-action branches.
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path, thread};
use sts2_e2e::{
    env::{parse_character_for, Decision, E2eEnv, Step},
    net::E2eNet,
    tokens::{encode_for, TokCache},
};
use sts2_wire::emit::run_manager::event_option_infos;

#[derive(Default)]
struct Edge {
    visits: u32,
    wins: u32,
    children: BTreeMap<Vec<String>, usize>,
}
type Node = Vec<Edge>;
#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Greedy,
    Search,
    Opening,
    Tree,
}
const SEARCH: usize = 96;
const SELECT: usize = 24;
const TEST: usize = 64;
const DEPTH: usize = 8;

fn keys(d: &Decision) -> Vec<String> {
    d.members.iter().map(|m| d.keys[m[0]].clone()).collect()
}
fn execute(
    root: &(E2eEnv, Box<Decision>, TokCache),
    net: &E2eNet,
    tree: &mut Vec<Node>,
    policy: Policy,
    deal: Option<u64>,
    trace: bool,
) -> (bool, Vec<Value>) {
    let (mut env, d, mut cache) = root.clone();
    if let Some(seed) = deal {
        assert!(env.redeal_hidden(seed));
    }
    let mut step = Step::Decision(d);
    let mut path = Vec::new();
    let mut log = Vec::new();
    let mut node = Some(0);
    let mut parent = None::<(usize, usize)>;
    loop {
        match step {
            Step::Terminal(t) => {
                assert!(
                    matches!(t.outcome, "won" | "lost" | "capped"),
                    "{:?}",
                    t.error
                );
                if policy == Policy::Search {
                    for (n, e) in path {
                        let edges: &mut Node = &mut tree[n];
                        edges[e as usize].visits += 1;
                        edges[e as usize].wins += u32::from(t.won);
                    }
                }
                return (t.won, log);
            }
            Step::Decision(d) => {
                let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                let greedy = net.act_greedy(&row.into());
                if let Some((n, e)) = parent.take() {
                    let labels = keys(&d);
                    node = tree[n][e].children.get(&labels).copied();
                    if node.is_none() && policy == Policy::Search {
                        let next = tree.len();
                        tree.push((0..labels.len()).map(|_| Edge::default()).collect());
                        tree[n][e].children.insert(labels, next);
                        node = Some(next);
                    }
                }
                let mut choice = greedy;
                if policy != Policy::Greedy {
                    if let Some(n) = node.take() {
                        let edges = &tree[n];
                        let total = edges.iter().map(|e| e.visits).sum::<u32>() as f64;
                        if policy == Policy::Search {
                            choice = (0..edges.len())
                                .max_by(|&a, &b| {
                                    let score = |i: usize| {
                                        let e = &edges[i];
                                        if e.visits == 0 {
                                            f64::INFINITY
                                        } else {
                                            e.wins as f64 / e.visits as f64
                                                + (2.0 * total.ln() / e.visits as f64).sqrt()
                                        }
                                    };
                                    score(a)
                                        .total_cmp(&score(b))
                                        .then((a == greedy).cmp(&(b == greedy)))
                                        .then(b.cmp(&a))
                                })
                                .unwrap();
                        } else if let Some(i) = (0..edges.len())
                            .filter(|&i| edges[i].visits > 0)
                            .max_by_key(|&i| (edges[i].visits, i == greedy))
                        {
                            choice = i;
                        }
                        path.push((n, choice));
                        if path.len() < DEPTH
                            && policy != Policy::Opening
                            && edges[choice].visits > 0
                        {
                            parent = Some((n, choice));
                        }
                    }
                }
                if trace {
                    let i = d.members[choice][0];
                    log.push(json!({"turn":d.turn(),"action":d.actions[i],"key":d.keys[i]}));
                }
                step = env.step(choice);
            }
        }
    }
}
fn evaluate_sample(net: &E2eNet, records: &[&str], idx: usize, out: &Path, exact: bool) {
    let parts: Vec<_> = records[idx].split(',').collect();
    let seed: i64 = parts[0].parse().unwrap();
    let relic = parts[1];
    let file = out.join(format!("{seed}-{relic}.json"));
    if file.exists() {
        return;
    }
    let mut env = E2eEnv::new_for(
        seed,
        parse_character_for("Fool", net.build().unwrap()).unwrap(),
    );
    let Step::Decision(open) = env.reset() else {
        panic!()
    };
    let info = event_option_infos(env.rm());
    let forced = open
        .members
        .iter()
        .position(|m| info[open.actions[m[0]]["idx"].as_u64().unwrap() as usize]["label"] == relic)
        .unwrap();
    let mut cache = TokCache::new();
    encode_for(net, &open, env.rm(), &mut cache).unwrap();
    let mut root = None;
    let mut step = env.step(forced);
    let t = loop {
        match step {
            Step::Terminal(t) => break t,
            Step::Decision(d) => {
                if root.is_none() && d.is_combat() && env.rm().run_state.at_second_boss_point() {
                    root = Some((env.clone(), d.clone(), cache.clone()));
                }
                let row = encode_for(net, &d, env.rm(), &mut cache).unwrap();
                step = env.step(net.act_greedy(&row.into()));
            }
        }
    };
    let matched =
        t.floor == 46 && t.outcome == parts[2] && t.rows == parts[3].parse::<usize>().unwrap();
    let mut result = json!({"seed":seed,"relic":relic,"baseline":parts[2],"replay_outcome":t.outcome,"replay_rows":t.rows,"replay_floor":t.floor,"matched":matched,"boss2":env.rm().run_state.at_second_boss_point()});
    if matched && result["boss2"] == true {
        let root = root.expect("no boss decision");
        result["boss"] = json!(root.1.combat.as_ref().unwrap().encounter_id);
        if exact {
            let evidence = out
                .parent()
                .unwrap()
                .join("loss-runs")
                .join(file.file_name().unwrap());
            let estimate: Value = serde_json::from_slice(&fs::read(evidence).unwrap()).unwrap();
            let mut witness = if estimate["original_won"] == true {
                Some(estimate["original_actions"].clone())
            } else {
                None
            };
            let mut checked = 0;
            if witness.is_none() {
                let (mut cursor, opening, mut state_cache) = root.clone();
                let mut step = Step::Decision(opening);
                let mut path = Vec::new();
                let mut anchors = Vec::new();
                while let Step::Decision(d) = step {
                    if path.len() % 5 == 0 {
                        anchors.push((
                            (cursor.clone(), d.clone(), state_cache.clone()),
                            path.clone(),
                        ));
                    }
                    let row = encode_for(net, &d, cursor.rm(), &mut state_cache).unwrap();
                    let pick = net.act_greedy(&row.into());
                    let a = d.members[pick][0];
                    path.push(json!({"turn":d.turn(),"action":d.actions[a],"key":d.keys[a]}));
                    step = cursor.step(pick);
                }
                // Try interventions at different moments; every trajectory uses the archived fight RNG.
                let mut trees: Vec<Vec<Node>> = anchors
                    .iter()
                    .map(|(r, _)| vec![(0..r.1.n_classes()).map(|_| Edge::default()).collect()])
                    .collect();
                'trials: for attempt in 0..128 {
                    let index = attempt % anchors.len();
                    let (anchor, prefix) = &anchors[index];
                    let (win, trace) =
                        execute(anchor, net, &mut trees[index], Policy::Search, None, true);
                    checked += 1;
                    if win {
                        let mut full = prefix.clone();
                        full.extend(trace);
                        witness = Some(json!(full));
                        break 'trials;
                    }
                }
            }
            if let Some(actions) = &witness {
                let (mut verify, dec, _) = root.clone();
                let mut current = Step::Decision(dec);
                for expected in actions.as_array().unwrap() {
                    let Step::Decision(d) = current else {
                        panic!("trace continued past terminal")
                    };
                    let pick = d
                        .members
                        .iter()
                        .position(|m| {
                            d.actions[m[0]] == expected["action"] && d.keys[m[0]] == expected["key"]
                        })
                        .expect("action must match");
                    current = verify.step(pick);
                }
                assert!(matches!(current,Step::Terminal(t) if t.won));
            }
            result["verified_win"] = json!(witness.is_some());
            result["winning_actions"] = json!(witness);
            result["additional_trials"] = json!(checked);
        } else {
            let mut tree = vec![(0..root.1.n_classes()).map(|_| Edge::default()).collect()];
            let base = 0x93498acc00000000u64 ^ ((idx as u64) << 20);
            for i in 0..SEARCH {
                execute(
                    &root,
                    net,
                    &mut tree,
                    Policy::Search,
                    Some(base + i as u64),
                    false,
                );
            }
            let policies = [Policy::Greedy, Policy::Opening, Policy::Tree];
            let mut counts = [0u32; 3];
            for i in 0..SELECT {
                for (k, p) in policies.iter().enumerate() {
                    counts[k] += u32::from(
                        execute(
                            &root,
                            net,
                            &mut tree,
                            *p,
                            Some(base + 1000 + i as u64),
                            false,
                        )
                        .0,
                    );
                }
            }
            let best = (0..3)
                .max_by_key(|&k| (counts[k], std::cmp::Reverse(k)))
                .unwrap();
            let mut baseline = 0;
            let mut selected = 0;
            let mut gained = 0;
            let mut dropped = 0;
            for i in 0..TEST {
                let deal = Some(base + 2000 + i as u64);
                let a = execute(&root, net, &mut tree, Policy::Greedy, deal, false).0;
                let b = if best == 0 {
                    a
                } else {
                    execute(&root, net, &mut tree, policies[best], deal, false).0
                };
                baseline += u32::from(a);
                selected += u32::from(b);
                gained += u32::from(b && !a);
                dropped += u32::from(a && !b);
            }
            let (won, log) = execute(&root, net, &mut tree, policies[best], None, true);
            result["strategy"] = json!(["greedy", "mcts_opening", "mcts_tree"][best]);
            result["selection_wins"] = json!(counts);
            result["test_n"] = json!(TEST);
            result["test_wins"] = json!(selected);
            result["greedy_test_wins"] = json!(baseline);
            result["gained"] = json!(gained);
            result["dropped"] = json!(dropped);
            result["original_won"] = json!(won);
            result["original_actions"] = json!(log);
            fn export(tree: &[Node], n: usize, d: &Decision, p: Policy) -> Value {
                fn walk(tree: &[Node], n: usize, labels: &[String], deep: bool) -> Value {
                    let Some(i) = (0..labels.len())
                        .filter(|&i| tree[n][i].visits > 0)
                        .max_by_key(|&i| tree[n][i].visits)
                    else {
                        return Value::Null;
                    };
                    let max = tree[n][i].visits;
                    let choices:Vec<_>=(0..labels.len()).filter(|&j|tree[n][j].visits==max).map(|j|json!({"class":j,"key":labels[j],"next":if deep{tree[n][j].children.iter().map(|(l,k)|json!({"legal":l,"rule":walk(tree,*k,l,true)})).collect::<Vec<_>>()}else{vec![]}})).collect();
                    json!({"most_visited":choices})
                }
                if p == Policy::Greedy {
                    Value::Null
                } else {
                    walk(tree, n, &keys(d), p == Policy::Tree)
                }
            }
            result["rules"] = export(&tree, 0, &root.1, policies[best]);
        }
    }
    let tmp = file.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec(&result).unwrap()).unwrap();
    fs::rename(tmp, file).unwrap();
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let net = E2eNet::from_bytes(&fs::read(&args[1]).unwrap()).unwrap();
    let build = net.build().unwrap();
    let panel = fs::read_to_string(&args[2]).unwrap();
    let records: Vec<_> = panel.lines().skip(1).collect();
    let out = Path::new(&args[3]);
    let workers: usize = args[4].parse().unwrap();
    let exact = args.get(5).is_some_and(|a| a == "exact");
    thread::scope(|s| {
        for w in 0..workers {
            let net = &net;
            let records = &records;
            s.spawn(move || {
                let _scope = sts2_e2e::build::Scope::enter(build);
                for idx in (w..records.len()).step_by(workers) {
                    evaluate_sample(net, records, idx, out, exact);
                }
            });
        }
    });
}
