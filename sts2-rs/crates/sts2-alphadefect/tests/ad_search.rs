//! AD search's tree core against the original's numbers and on a toy game.
//!
//! `ad_search_vectors.json`: random nodes run through `tree_search.py`'s
//! `_completed`, `_sigma` and `_select` (the script is
//! `experiments/advisor/ad_vectors.py`), the port must give the same.

use std::collections::BTreeMap as HashMap;

use fool_alphadefect_adapter::obs::{Frame, CAND_FEATS, CAND_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV};
use serde_json::Value;
use sts2_alphadefect::ad_search::{
    completed, crc32, decision_seed, frame_keys, gated, hdr, search, select, sigma, Cfg, Desc,
    Eval, FightCtx, Key, Node, Out, Reduce, Slot, Worlds,
};

fn key(i: i64) -> Key {
    Key(0, i as i32, Desc::None, Desc::None, 0)
}

fn node_of(c: &Value) -> Node {
    let mut n = Node {
        v0: c["v0"].as_f64().unwrap(),
        expanded: true,
        ..Node::default()
    };
    let num = |m: &Value| -> Vec<(Key, f64)> {
        m.as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (key(k.parse().unwrap()), v.as_f64().unwrap()))
            .collect()
    };
    n.prior = num(&c["prior"]).into_iter().collect();
    n.n = num(&c["N"])
        .into_iter()
        .map(|(k, v)| (k, v as u32))
        .collect();
    n.nq = num(&c["Nq"])
        .into_iter()
        .map(|(k, v)| (k, v as u32))
        .collect();
    n.w = num(&c["W"]).into_iter().collect();
    n
}

fn close(a: &[f64], b: &Value) {
    let b: Vec<f64> = b
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-9, "{a:?} vs {b:?}");
    }
}

#[test]
fn selection_matches_the_original() {
    let cases: Value =
        serde_json::from_str(include_str!("ad_search_vectors.json")).expect("vectors");
    let cfg = Cfg::default();
    for c in cases.as_array().unwrap() {
        let n = node_of(c);
        let legal: Vec<Key> = (0..c["m"].as_i64().unwrap()).map(key).collect();
        let (lp, cq, nk) = completed(&n, &legal);
        close(&lp, &c["lp"]);
        close(&cq, &c["cq"]);
        close(&sigma(&cq, &nk, &cfg), &c["sigma"]);
        assert_eq!(
            select(&n, &legal, &cfg) as i64,
            c["select"].as_i64().unwrap()
        );
    }
}

#[test]
fn the_decision_seed_is_zlibs_crc() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    // zlib.crc32(b"W1_123:57:0") & 0x3FFFFFFF
    assert_eq!(decision_seed("W1_123", 57), 714_946_821);
}

#[test]
fn gating_follows_tau_and_pmin() {
    let cfg = Cfg::default();
    assert!(!gated(&[1.0], &cfg));
    assert!(!gated(&[0.95, 0.05], &cfg));
    assert!(gated(&[0.85, 0.15], &cfg));
    // Every runner-up in the top four under pmin: nothing to compare.
    assert!(!gated(&[0.93, 0.019, 0.019, 0.019, 0.013], &cfg));
    assert!(gated(&[0.88, 0.019, 0.019, 0.019, 0.063], &cfg));
    assert!(!gated(
        &[0.88, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        &cfg
    ));
}

// ───────────────────────────── a toy game ─────────────────────────────
//
// A fight of `DEPTH` decisions with `width` candidates each. Candidate `i`
// at the root is worth `ROOT_WORTH[i]`; later moves add a little. Move 2
// (any depth) draws: its next position depends on the world's seed, so it
// opens chance children. The run ends after `DEPTH` moves, won.

const DEPTH: usize = 3;

fn frame(cands: usize, in_combat: bool, done: bool, hp: i32) -> Frame {
    let mut f = Frame::default();
    f.header[hdr::FORMAT] = 27;
    f.header[hdr::DECISION] = 1;
    f.header[hdr::NUM_ACTIONS] = cands as i32;
    f.header[hdr::IN_COMBAT] = i32::from(in_combat);
    f.header[hdr::DONE] = i32::from(done);
    f.header[hdr::VICTORY] = i32::from(done);
    f.header[hdr::HP] = hp;
    // One global record (energy) and the player.
    f.ti.extend_from_slice(&[1, 0, 0, -1, 0]);
    f.tf.extend_from_slice(&[0.0; TOK_FEATS]);
    f.tp.extend_from_slice(&[0.0; TOK_PRIV]);
    let mut p = [0.0f32; TOK_FEATS];
    p[5] = 1.0;
    f.ti.extend_from_slice(&[2, 0, 1, -1, 0]);
    f.tf.extend_from_slice(&p);
    f.tp.extend_from_slice(&[0.0; TOK_PRIV]);
    for i in 0..cands {
        f.ci.extend_from_slice(&[2, -1, -1, i as i32, 0]);
        f.cf.extend_from_slice(&[0.0; CAND_FEATS]);
    }
    assert_eq!(f.ti.len() % TOK_INTS, 0);
    assert_eq!(f.ci.len() % CAND_INTS, 0);
    f
}

struct Toy {
    cands: usize,
    /// Moves that fail in the engine (root index), for the abort path.
    fail_first: Option<usize>,
    started: usize,
}

struct ToyWorld {
    seed: u32,
    moves: Vec<usize>,
    f: Frame,
    steps: usize,
}

impl ToyWorld {
    fn refresh(&mut self, cands: usize) {
        let d = self.moves.len();
        let drawn = self.moves.iter().filter(|&&m| m == 2).count() as u32;
        let hp = 50 + (self.seed.wrapping_mul(2_654_435_761) >> 28) as i32 * i32::from(drawn > 0)
            - d as i32;
        self.f = frame(cands, d < DEPTH, d >= DEPTH, hp);
        self.steps += 1;
    }
}

impl Worlds for Toy {
    type W = ToyWorld;
    fn start(&mut self, seed: u32, first: usize) -> Result<ToyWorld, String> {
        self.started += 1;
        if self.fail_first == Some(first) {
            return Err("refused".into());
        }
        let mut w = ToyWorld {
            seed,
            moves: vec![first],
            f: Frame::default(),
            steps: 0,
        };
        w.refresh(self.cands);
        Ok(w)
    }
    fn step(&mut self, w: &mut ToyWorld, i: usize) -> Result<(), String> {
        w.moves.push(i);
        w.refresh(self.cands);
        Ok(())
    }
    fn frame<'a>(&self, w: &'a ToyWorld) -> &'a Frame {
        &w.f
    }
    fn steps(&self, w: &ToyWorld) -> usize {
        w.steps
    }
}

/// The value head: whatever the frame's hp says, a flat prior.
struct ToyEval {
    calls: std::cell::Cell<usize>,
    batches: std::cell::RefCell<Vec<usize>>,
}

impl Eval for ToyEval {
    fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String> {
        self.calls.set(self.calls.get() + frames.len());
        self.batches.borrow_mut().push(frames.len());
        Ok(frames
            .iter()
            .map(|f| {
                let n = f.num_cands().max(1);
                (
                    vec![1.0 / n as f64; n],
                    f64::from(f.header[hdr::HP]) / 100.0,
                )
            })
            .collect())
    }
}

fn toy_eval() -> ToyEval {
    ToyEval {
        calls: 0.into(),
        batches: Vec::new().into(),
    }
}

fn run(
    cands: usize,
    p: &[f64],
    cfg: &Cfg,
    fail: Option<usize>,
) -> sts2_alphadefect::ad_search::Out {
    let mut toy = Toy {
        cands,
        fail_first: fail,
        started: 0,
    };
    let root = frame(cands, true, false, 50);
    search(
        &mut toy,
        &toy_eval(),
        &root,
        p,
        1000,
        FightCtx::default(),
        cfg,
    )
    .expect("search")
}

#[test]
fn the_root_budget_follows_sequential_halving() {
    let cfg = Cfg::default();
    // Four candidates: 4 × 4, then the greedy and one more × 8.
    let o = run(4, &[0.4, 0.3, 0.2, 0.1], &cfg, None);
    assert_eq!(o.sims, 32);
    assert_eq!(o.cands, vec![0, 1, 2, 3]);
    let visits: HashMap<usize, u32> = o.q.iter().map(|x| (x.0, x.2)).collect();
    assert_eq!(visits[&0], 12, "{:?}", o.q);
    assert_eq!(visits.values().filter(|&&v| v == 12).count(), 2);
    assert_eq!(visits.values().filter(|&&v| v == 4).count(), 2);
    // Three: 5 × 3, then 8 × 2 (31).
    assert_eq!(run(3, &[0.5, 0.3, 0.2], &cfg, None).sims, 31);
    // Two: 16 × 2.
    assert_eq!(run(2, &[0.6, 0.4], &cfg, None).sims, 32);
}

#[test]
fn nothing_to_compare_takes_the_greedy_move() {
    let cfg = Cfg::default();
    // The runner-up under pmin (0.02).
    let o = run(3, &[0.97, 0.015, 0.015], &cfg, None);
    assert_eq!((o.best, o.sims, o.cands.len()), (0, 0, 1));
}

#[test]
fn equal_candidates_merge() {
    let mut root = frame(3, true, false, 50);
    // Candidates 1 and 2 the same move.
    root.ci[CAND_INTS + 3] = 7;
    root.ci[2 * CAND_INTS + 3] = 7;
    let k = frame_keys(&root);
    assert_eq!(k[1], k[2]);
    assert_ne!(k[0], k[1]);
}

#[test]
fn a_draw_opens_chance_children_and_the_value_decides() {
    let cfg = Cfg::default();
    // Candidate 2 draws: the seed moves hp up by 0..15, so it is worth more
    // on average, and splits into chance children.
    let o = run(3, &[0.4, 0.35, 0.25], &cfg, None);
    assert!(o.chance > 0, "{o:?}");
    assert_eq!(o.best, 2, "{o:?}");
    assert!(o.changed);
    assert_eq!(o.errors, 0);
}

#[test]
fn a_failed_world_is_dropped() {
    let cfg = Cfg::default();
    let o = run(4, &[0.4, 0.3, 0.2, 0.1], &cfg, Some(3));
    assert_eq!(o.errors, 4);
    assert_eq!(o.sims, 28);
    assert!(o.q.iter().all(|x| x.0 != 3));
}

#[test]
fn width_batches_the_leaves() {
    let mut toy = Toy {
        cands: 4,
        fail_first: None,
        started: 0,
    };
    let ev = toy_eval();
    let root = frame(4, true, false, 50);
    let cfg = Cfg::default();
    let o = search(
        &mut toy,
        &ev,
        &root,
        &[0.4, 0.3, 0.2, 0.1],
        5,
        FightCtx::default(),
        &cfg,
    )
    .unwrap();
    assert_eq!(ev.calls.get(), o.evals);
    assert!(ev.batches.borrow().iter().all(|&b| b <= cfg.width));
    assert!(ev.batches.borrow().iter().any(|&b| b > 1));
    let one = Cfg {
        width: 1,
        ..Cfg::default()
    };
    let ev1 = toy_eval();
    let mut toy1 = Toy {
        cands: 4,
        fail_first: None,
        started: 0,
    };
    let o1 = search(
        &mut toy1,
        &ev1,
        &root,
        &[0.4, 0.3, 0.2, 0.1],
        5,
        FightCtx::default(),
        &one,
    )
    .unwrap();
    assert!(ev1.batches.borrow().iter().all(|&b| b == 1));
    assert_eq!(o1.sims, 32);
    // The same seeds, the same search.
    let o2 = search(
        &mut toy1,
        &toy_eval(),
        &root,
        &[0.4, 0.3, 0.2, 0.1],
        5,
        FightCtx::default(),
        &one,
    )
    .unwrap();
    assert_eq!((o1.best, o1.evals, o1.nodes), (o2.best, o2.evals, o2.nodes));
    let _ = o;
}

// ─────────────────────── `Cfg::opt`: the engine's reductions ───────────────────────

/// The toy game with an engine reduction: `root` at the root, `node` below.
struct OptToy {
    toy: Toy,
    root: Reduce,
    node: Option<Reduce>,
}

impl Worlds for OptToy {
    type W = ToyWorld;
    fn start(&mut self, seed: u32, first: usize) -> Result<ToyWorld, String> {
        self.toy.start(seed, first)
    }
    fn step(&mut self, w: &mut ToyWorld, i: usize) -> Result<(), String> {
        self.toy.step(w, i)
    }
    fn frame<'a>(&self, w: &'a ToyWorld) -> &'a Frame {
        self.toy.frame(w)
    }
    fn steps(&self, w: &ToyWorld) -> usize {
        self.toy.steps(w)
    }
    fn reduce(&self, w: Option<&ToyWorld>) -> Option<Reduce> {
        match w {
            None => Some(self.root.clone()),
            Some(_) => self.node.clone(),
        }
    }
}

fn opt_run(cands: usize, p: &[f64], root: Reduce, node: Option<Reduce>, opt: bool) -> Out {
    let mut w = OptToy {
        toy: Toy {
            cands,
            fail_first: None,
            started: 0,
        },
        root,
        node,
    };
    let cfg = Cfg {
        opt,
        ..Cfg::default()
    };
    search(
        &mut w,
        &toy_eval(),
        &frame(cands, true, false, 50),
        p,
        1000,
        FightCtx::default(),
        &cfg,
    )
    .expect("search")
}

fn digest(o: &Out) -> String {
    format!(
        "{} {} {:?} {:?} {} {} {} {} {}",
        o.best,
        o.greedy,
        o.cands,
        o.q.iter().map(|(c, q, n)| (*c, q.to_bits(), *n)).collect::<Vec<_>>(),
        o.sims,
        o.evals,
        o.nodes,
        o.chance,
        o.changed
    )
}

fn potion_slots_1_2(n: usize) -> Reduce {
    Reduce {
        slots: (0..n)
            .map(|i| if i == 1 || i == 2 { Slot::Class(7) } else { Slot::Frame })
            .collect(),
        win: vec![],
    }
}

#[test]
fn opt_off_ignores_the_reduction() {
    let p = [0.4, 0.3, 0.2, 0.1];
    let plain = run(4, &p, &Cfg::default(), None);
    let red = Reduce {
        slots: vec![Slot::Masked, Slot::Class(1), Slot::Class(1), Slot::Frame],
        win: vec![3],
    };
    let off = opt_run(4, &p, red.clone(), Some(red), false);
    assert_eq!(digest(&plain), digest(&off));
    assert!(!off.kill && off.merged == 0 && off.masked == 0);
}

#[test]
fn opt_s7_takes_the_win_without_simulations() {
    let o = opt_run(4, &[0.4, 0.3, 0.2, 0.1], potion_slots_1_2(4), None, true);
    assert!(!o.kill && o.sims > 0);
    let mut red = potion_slots_1_2(4);
    red.win = vec![3, 2];
    let o = opt_run(4, &[0.4, 0.3, 0.2, 0.1], red, None, true);
    // Of the wins, the likeliest action: 2 (merged with 1, 0.5) over 3 (0.1),
    // taken as its representative 1.
    assert!(o.kill && o.changed);
    assert_eq!((o.best, o.greedy, o.sims, o.evals), (1, 0, 0, 0));
}

#[test]
fn opt_potion_slots_pool_their_prior_and_visits() {
    let p = [0.4, 0.3, 0.2, 0.1];
    let off = opt_run(4, &p, potion_slots_1_2(4), None, false);
    assert!(off.cands.contains(&1) && off.cands.contains(&2));
    let on = opt_run(4, &p, potion_slots_1_2(4), Some(potion_slots_1_2(4)), true);
    assert!(on.cands.contains(&1) && !on.cands.contains(&2), "{:?}", on.cands);
    assert_eq!(on.merged, 1);
    assert_eq!(on.errors, 0);
    // The pooled action (0.5) is now above the model's own (0.4).
    let visits = |o: &Out, c: usize| o.q.iter().find(|x| x.0 == c).map_or(0, |x| x.2);
    assert!(visits(&on, 1) >= visits(&off, 1));
}

#[test]
fn opt_a_masked_greedy_move_stands_down() {
    let red = Reduce {
        slots: vec![Slot::Masked, Slot::Frame, Slot::Frame, Slot::Frame],
        win: vec![],
    };
    let o = opt_run(4, &[0.5, 0.3, 0.15, 0.05], red, None, true);
    assert_eq!(o.masked, 1);
    assert!(!o.cands.contains(&0), "{:?}", o.cands);
    assert!(o.changed && o.best != 0 && o.greedy == 0);
    assert_eq!(o.errors, 0);
}
