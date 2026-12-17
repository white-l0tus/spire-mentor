//! Whole-run evaluation: A10 runs of the Fool (or another character, `--character`)
//! on the Rust engine, with the AlphaDefect model (v32260) answering every
//! decision greedily, or Spire Mentor's combat search answering the fights of
//! some rooms.
//!
//! The run is the AlphaDefect host's ([`Host`], as in lockstep and the
//! fidelity check: the C# reference host's candidate lists, `stall_turns`
//! 20, `loop_cut`, route summaries). At every decision the model reads the
//! host's frame; `--mode greedy` plays its argmax (the in-game behaviour of
//! the AlphaDefect brain).
//!
//! `--mode mcts --rooms boss|boss,elite|all`: a fight turn (play a card, drink a
//! potion, end the turn; no in-fight card selection open) in those rooms is
//! answered as the live advisor answers it for a character it does not hand
//! to the AlphaDefect brain. The fight goes through the engine wire
//! (`state_to_dict`, then the advisor's `combat_mirror::build_state`, the
//! fidelity check's `--fight wire`), so the search sees the rebuilt board,
//! and its `BeliefDraw` root hides the draw order; the config is the
//! advisor's (`serve::Advisor::new`: 4000 sims, 16000 at a boss, 4 root-
//! parallel trees, `beliefdraw`, `c_puct` by the per-tree budget, draw
//! widening 2.0, seed 0, `fight_search_cfg`'s last-boss carry,
//! `decision_cfg`), and the pick is the search's crowned row
//! (`tags_from_result`'s first). The pick maps back to the host's
//! candidate by what it does (hand index and target, potion slot and
//! target, end turn). Everything else stays the model's argmax.
//!
//! `--game-version v0.115.0|v0.114.0` (the default is v0.115.0): the build the
//! runs are played on. Every baseline before the v0.115.0 port was measured on
//! v0.114.0, which `--game-version v0.114.0` reproduces; a record of a later
//! build carries `game_version`.
//!
//! `--character fool|silent|regent|necrobinder|defect|ironclad` (any case; the default is the Fool): whose
//! runs are played. A record of another character than the Fool carries
//! `character`. The frames are format 27 for all five, so any model of that
//! format reads them; a Fool model plays the others badly but soundly. The rules and
//! the searches walk copies of the run and play the same character.
//!
//! `--ad` (greedy mode): AlphaDefect's tree search in the `--rooms` fights.
//! `--ad-boss-sims` / `--ad-boss-k` give boss fights their own simulations
//! and root candidates, `--ad-hard-boss-sims` / `--ad-hard-boss-k` those of
//! Act 3's bosses and Vantom (0, the default, keeps the value one level up).
//! `--ad-f48-worlds N` (0, the default, is off) gives the two finalists of a
//! first Act 3 boss root N shared worlds and lets a paired t test choose
//! between them: `--ad-f48-z 3.0`, `--ad-f48-mode paired-t|union`,
//! `--ad-f48-skip-z 0` (above 0, a clearly worse rival gets no more worlds).
//! The record's `ad` object counts them (`f48_amp_*`).
//!
//! `--ooc-search`: the out-of-combat scenario lookahead
//! ([`sts2_alphadefect::ooc_search`], which documents it) at the unsure
//! rest-site, card-reward, shop, map and event decisions (the public redraw
//! leaves out events and positions with hidden content it cannot redraw,
//! `ooc_search::can_fork_at`): `--ooc-tau 0.82`,
//! `--ooc-k 3`, `--ooc-worlds 4`, `--ooc-floors 3`, `--ooc-lam 0.06`,
//! `--ooc-cvar 0`, `--ooc-min-z 0`, `--ooc-one-step`,
//! `--ooc-reseed public|legacy` (public), `--ooc-compat` (the original's
//! bugs, for the reproduction arm), `--ooc-no-event` (no search with an
//! event open, which the public redraw never does). Two savings, off by default: `--ooc-halving` (a first stage
//! of `--ooc-stage1-worlds` worlds, 0 for half of them; then it stops if the
//! leader is ahead by `--ooc-early-z 1.5` standard errors or in every world,
//! else the two best play the rest) and `--ooc-dedup-cands` (identical cards
//! of a card select are one candidate). The record's `ooc_search` counts the
//! searches by decision kind. The A/B arms: `--ooc-reseed legacy --ooc-compat` (D),
//! `--ooc-reseed legacy` (L), `--ooc-reseed public` (P), plus
//! `--ooc-reseed legacy --ooc-no-event` (L').
//!
//! `--dread` (`--game-mode dread`): Dread A10 runs; the searches walk copies
//! of the run, so they play the same mode and dominion.
//!
//! `--telemetry`: each run's record gets a `telemetry` object (card and
//! Ancient offers with the picks, smithed, removed and bought items, events,
//! final relics, room counts; see `run_eval/telemetry.rs`).
//!
//! `--record-actions`: each run's record gets its `actions` tape, the
//! candidate index of every step (`Host::step`'s argument), which
//! `sts2-wasm`'s `replay_run_json` replays (a Fool's; it
//! drives the others on the engine's own action lists, not this host's), and
//! the `engine` source hashes it holds for.
//!
//! `--draw-first` (greedy mode): at a fight turn the model's greedy plan
//! for the turn is rolled out (`backend::draw_first_pick`, the advisor's
//! turn plan on the host's own run) and the draw-first rule checks it
//! (`draw_first`): when the plan's draw card is proven to replicate the
//! model's order from the front, it is played now instead of the argmax.
//! The record counts the checks, the moves and the reorders taken, and
//! the check's time.
//!
//! `--lethal`, `--reorder`, `--rules all` (greedy mode): at a fight turn
//! the dominance rules run on the model's greedy plan as the live advisor
//! runs them (`backend::rules_pick`: rule 1 lethal; unless it fires,
//! draw-first, then rule 2 reorder / retarget; one 300 ms budget,
//! `--rules-budget-ms` to change it), and the fired rule's first move is
//! played instead of the argmax. `--swap` turns on rule 2's card swaps
//! (`rules::Cfg::swap`; it implies `--reorder`). `--rules all` turns on
//! every rule, as the live advisor runs them: lethal, draw-first, reorder
//! with its swaps, the next-turn lethal rule, veto and overblock;
//! `--no-swap` takes the swaps out again (the baseline before them), and
//! `--no-next-lethal` the next-turn rule. `--next-lethal` turns on the
//! next-turn lethal rule (`rule_next_lethal`, `rules::Cfg::next_lethal`). The record counts the checks, what fired, the moves
//! changed, the stops, and the rules' time.
//!
//! `--veto` / `--overblock` (greedy mode, with or without `--draw-first`):
//! at a fight turn whose move is still the model's argmax (draw-first did
//! not change it, rules 1 and 2 did not fire), rules 3 and 5 run
//! (`rules35::pick`: veto a move dominated by not making it, else replace
//! an unneeded block card with a dominating attack); a move they take is
//! played instead. The record (`rules35`) counts the positions, the
//! checks, the moves changed, the "not proven" reasons and the rules' time.
//!
//! `--infer remote:SOCKET`: every model call (the greedy pick, the plan
//! rollouts, the draw-first continuation) goes to a batched GPU inference
//! server (`gpu/infer_server.py`, the v32260 PolicyValueNet in fp32)
//! instead of tract on this process's core (`--infer tract`, the default).
//! Many processes share one server, which batches their frames; a lost
//! server ends the process (no fallback). See `gpu/README.md`.
//!
//! `--infer aoti:DIR[:GPU]` (or `aoti:DIR:cpu`): the same model calls run in
//! this process, on the checkpoint compiled ahead of time into `DIR`
//! (`sts2_alphadefect::aoti`, `python -m sts2eval.export_aoti`), through
//! `libsts2_aoti` (`STS2_AOTI_LIB`, else the one in `DIR`, else the
//! system's). No server and no Python. The device is the manifest's kind, GPU
//! 0 by default. A failed call ends the process (no fallback).
//!
//! `--tactical-calc 1|2|3`: the version of the tactical extension block the
//! model was trained on, for one that takes the block and does not say. A
//! compiled checkpoint's manifest and a server's hello name version 2 or 3, and then
//! the frames follow them without the flag (naming another version is an
//! error); an ONNX export, or a server from before version 2, reads as version
//! 1. Version 2 tells a Dread boss fight from a Standard one; version 3 adds the
//! turn search's three candidate columns
//! (`fool_alphadefect_adapter::obs::tac`). The record's `tactical_calc` is the
//! version played.
//!
//! `--tactical-calc-cap N`: the nodes version 3's turn search may expand in a
//! decision, instead of the cap the model was trained with (its manifest's or
//! server's `tactical_calc_cap`; 1024 when it names none). A smaller one is
//! faster and leaves more columns at 0. The record's `tactical_calc_cap` is the
//! cap played.
//!
//! `--obs-format 27|28`: the observation format of the frames the runs are
//! encoded in (`ObsState::set_format`), for a model that does not say. A
//! compiled checkpoint's manifest may name it (`obs_format`), and then the
//! frames follow it without the flag (naming another is an error, exit 2);
//! otherwise (ONNX, a remote server, an export without the key) it is 27
//! unless this flag says 28. Format 28 has 27's widths, with the
//! self-damage and summons in candidate values, Ethereal cards in the
//! end-turn forecast and combat-stat record 3, for every character. A record
//! of a run in another format than 27 has `obs_format`.
//!
//! `--fight-net FILE` (별칭 `--net`)은 지정한 방에서 `boss2_eval`의 정책 C처럼
//! 규칙 적용 후 세그먼트 탐색을 실행한다. 선택된 수순은 합법인 동안 따르고,
//! 탐색이 변경을 제안하지 않으면 규칙 또는 greedy 결정을 유지한다.
//! `--boundary act3-boss2`는 마지막 액트의 두 번째 보스에서만 사용한다.
//!
//! One run at a time per process by default: shard seeds over processes with
//! `--shard K/N`.
//!
//! `--dump-ad-trace FILE` (with `--ad`): per AD search root, every
//! candidate's per-world returns as a JSON line (`run_eval/ad_trace.rs`).
//!
//! `--concurrent N` (greedy mode with `--infer remote:SOCKET` or
//! `aoti:DIR`; 1, the default, is the one-run loop): N runs at a time, each on
//! its own thread, over one connection (or one compiled model) that takes
//! their model calls together (`Model::open_shared`). Every run plays as it does alone. What can differ from one
//! run at a time: the records' order, as each is written when its run ends (so
//! a killed process loses only the runs it was in); timings; `cpu_s`, which is
//! the run's thread's; `model_trips` and `model_cache_hits` (a frame cache per
//! thread); `vocab_missing` and `ad_prof`, which are counted over the process.
//! Two more things depend on the load, as they do with more shards: the rules'
//! time budgets (`--rules-budget-ms`), and the last bits of the model's floats,
//! which depend on the batch a frame was in.
//!
//! ```text
//! cargo +1.99.1 run --release --example run_eval -- --seeds RV1.json \
//!     --start 0 --count 100 --mode greedy --out greedy.jsonl
//! cargo +1.99.1 run --release --example run_eval -- --seeds RV1.json \
//!     --start 0 --count 4 --mode mcts --rooms boss,elite --out mcts.jsonl
//! ```

use std::collections::BTreeMap;
use std::io::Write as _;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fool_alphadefect_adapter::decision::Choice;
use fool_alphadefect_adapter::obs::{tac, ObsState, FORMAT_VERSION};
use fool_alphadefect_adapter::run::RunChoice;
use fool_alphadefect_adapter::{Host, RunConfig};
use serde_json::{json, Value};
use sts2_advisor::instinct::combat_form;
use sts2_advisor::search::RecommendConfig;
use sts2_alphadefect::ad_search::{first_index, frame_keys, F48AmpMode};
use sts2_alphadefect::boundary_utility::BoundaryArg;
use sts2_alphadefect::fight_nnue::Net;
use sts2_alphadefect::model::Model;
use sts2_alphadefect::ooc_search;
use sts2_alphadefect::segment::{self, NetCfg};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::potions::CharacterId;
use sts2_core::GameMode;
use sts2_core::GameVersion;

#[path = "run_eval/ad_trace.rs"]
mod ad_trace;
#[path = "run_eval/telemetry.rs"]
mod telemetry;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Greedy,
    Mcts,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rooms {
    Boss,
    BossElite,
    All,
}

impl Rooms {
    /// The `--rooms` value.
    fn name(self) -> &'static str {
        match self {
            Rooms::Boss => "boss",
            Rooms::BossElite => "boss,elite",
            Rooms::All => "all",
        }
    }
}

struct Args {
    seeds: PathBuf,
    start: usize,
    count: usize,
    shard: (usize, usize),
    mode: Mode,
    rooms: Rooms,
    model: PathBuf,
    infer: String,
    /// `--tactical-calc`: the block's version, for a model that does not say.
    tactical_calc: Option<u32>,
    /// `--tactical-calc-cap`: the turn search's node cap, over the model's.
    tactical_calc_cap: Option<u64>,
    /// `--obs-format`: the frames' format, for a model that does not say.
    obs_format: Option<i32>,
    out: Option<PathBuf>,
    sims: u32,
    boss_sims: u32,
    trees: u32,
    rayon: usize,
    max_steps: usize,
    max_run_secs: f64,
    verbose: bool,
    draw_first: bool,
    lethal: bool,
    reorder: bool,
    swap: bool,
    no_swap: bool,
    next_lethal: bool,
    no_next_lethal: bool,
    rules_budget_ms: f64,
    veto: bool,
    overblock: bool,
    /// `--ad`: AlphaDefect's tree search in the `--rooms` fights.
    ad: bool,
    ad_sims: usize,
    /// AD search's simulations and root candidates in boss fights, and in
    /// the hard ones ([`hard_boss`]); 0 keeps the value one level up.
    ad_boss_sims: usize,
    ad_boss_k: usize,
    ad_hard_boss_sims: usize,
    ad_hard_boss_k: usize,
    ad_width: usize,
    ad_lam: f64,
    ad_k: usize,
    ad_tau: f64,
    /// `--ad-opt`: AD search's sound action-set reductions (S-2, E-1, P-6,
    /// S-7; `ad_search::Cfg::opt`). Off, the measured search.
    ad_opt: bool,
    /// `--ad-defer`: defer lockstep collisions on unexpanded leaves by one wave.
    ad_defer: bool,
    /// `--ad-f48-worlds` / `--ad-f48-z` / `--ad-f48-mode` / `--ad-f48-skip-z`:
    /// paired sample amplification in the first Act 3 boss
    /// (`ad_search::Cfg::f48_amp_worlds`; 0 worlds, the default, is off).
    ad_f48_worlds: usize,
    ad_f48_z: f64,
    ad_f48_mode: F48AmpMode,
    ad_f48_skip_z: f64,
    fight_net: Option<PathBuf>,
    net_cfg: NetCfg,
    /// `--game-version`: the build the runs are played on.
    game_version: GameVersion,
    /// `--game-mode standard|dread` (`--dread`): the runs' game mode. Dread runs are
    /// ascension 10 (as every run here).
    game_mode: GameMode,
    /// `--character fool|silent|regent|necrobinder|defect|ironclad`: whose runs are played.
    character: CharacterId,
    /// `--telemetry`: the record's `telemetry` object.
    telemetry: bool,
    /// `--record-actions`: the record's `actions` tape.
    record_actions: bool,
    /// `--ooc-search`: the out-of-combat lookahead and its settings.
    ooc: Option<ooc_search::Cfg>,
    /// `--concurrent`: runs played at a time, over one batching model.
    concurrent: usize,
    /// `--dump-ad-trace`: the file, and its writer once `main` opened it.
    dump_ad_trace: Option<PathBuf>,
    ad_trace: Option<ad_trace::Sink>,
}

impl Args {
    /// `--infer` names a backend that takes several threads' calls together.
    fn batches(&self) -> bool {
        self.infer.starts_with("remote:") || self.infer.starts_with("aoti:")
    }
}

fn usage() -> ! {
    eprintln!(
        "run_eval --seeds FILE [--start I] [--count N] [--shard K/N] [--mode greedy|mcts] \
         [--rooms boss|boss,elite|all] [--model ONNX] [--infer tract|remote:SOCKET|aoti:DIR[:GPU|:cpu]] [--tactical-calc 1|2|3] [--tactical-calc-cap N] [--obs-format 27|28] [--out JSONL] [--sims 4000] [--boss-sims 16000] \
         [--trees 4] [--rayon 1] [--max-steps 6000] [--max-run-secs 7200] [--draw-first] [--lethal] [--reorder] [--swap] [--next-lethal] [--rules all] \
         [--no-swap] [--no-next-lethal] [--rules-budget-ms 300] [--veto] [--overblock] \
         [--ad] [--ad-sims 32] [--ad-width 7] [--ad-lam 0.06] [--ad-k 4] [--ad-tau 0.9] [--ad-opt] [--ad-defer] \
         [--ad-boss-sims N] [--ad-boss-k N] [--ad-hard-boss-sims N] [--ad-hard-boss-k N] [--fight-net FILE | --net FILE] \
         [--ad-f48-worlds 0] [--ad-f48-z 3.0] [--ad-f48-mode paired-t|union] [--ad-f48-skip-z 0] \
         [--ad-top-k N] [--front legacy|hybrid|exact] [--margin F] [--lcb-beta F] [--hp-weight F] [--boundary legacy|act3-boss2] \
         [--game-version v0.115.0|v0.114.0] [--game-mode standard|dread | --dread] [--character fool|silent|regent|necrobinder|defect|ironclad] [--telemetry] [--record-actions] [--concurrent 1] [--dump-ad-trace JSONL] [-v] \
         [--ooc-search] [--ooc-tau 0.82] [--ooc-k 3] [--ooc-worlds 4] [--ooc-floors 3] [--ooc-lam 0.06] [--ooc-cvar 0] [--ooc-min-z 0] \
         [--ooc-one-step] [--ooc-reseed public|legacy] [--ooc-compat] [--ooc-no-event] \
         [--ooc-halving] [--ooc-stage1-worlds 0] [--ooc-early-z 1.5] [--ooc-dedup-cands]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    parse_from(std::env::args().skip(1).collect())
}

fn parse_from(v: Vec<String>) -> Args {
    let mut a = Args {
        seeds: PathBuf::new(),
        start: 0,
        count: 1,
        shard: (0, 1),
        mode: Mode::Greedy,
        rooms: Rooms::BossElite,
        model: PathBuf::from("fool_v32260.onnx"),
        infer: "tract".into(),
        tactical_calc: None,
        tactical_calc_cap: None,
        obs_format: None,
        out: None,
        // The live advisor's budgets (`serve::Settings`, SimAdvisor's flags).
        sims: 4000,
        boss_sims: 16000,
        trees: 4,
        rayon: 1,
        max_steps: 6000,
        max_run_secs: 7200.0,
        verbose: false,
        draw_first: false,
        lethal: false,
        reorder: false,
        swap: false,
        no_swap: false,
        next_lethal: false,
        no_next_lethal: false,
        rules_budget_ms: 300.0,
        veto: false,
        overblock: false,
        ad: false,
        ad_sims: 32,
        ad_boss_sims: 0,
        ad_boss_k: 0,
        ad_hard_boss_sims: 0,
        ad_hard_boss_k: 0,
        ad_width: 7,
        ad_lam: 0.06,
        ad_k: 4,
        ad_tau: 0.9,
        ad_opt: false,
        ad_defer: false,
        ad_f48_worlds: 0,
        ad_f48_z: 3.0,
        ad_f48_mode: F48AmpMode::PairedT,
        ad_f48_skip_z: 0.0,
        fight_net: None,
        net_cfg: NetCfg {
            screen: 4096,
            pot_cost: 0.0,
            ..NetCfg::default()
        },
        game_version: GameVersion::V0_115_0,
        game_mode: GameMode::Standard,
        character: CharacterId::Fool,
        telemetry: false,
        record_actions: false,
        ooc: None,
        concurrent: 1,
        dump_ad_trace: None,
        ad_trace: None,
    };
    let mut ooc = ooc_search::Cfg::default();
    let (mut ooc_on, mut ooc_options) = (false, false);
    let mut net_options = false;
    let mut i = 0;
    while i < v.len() {
        let next = || v.get(i + 1).cloned().unwrap_or_else(|| usage());
        match v[i].as_str() {
            "--seeds" => a.seeds = PathBuf::from(next()),
            "--start" => a.start = next().parse().unwrap_or_else(|_| usage()),
            "--count" => a.count = next().parse().unwrap_or_else(|_| usage()),
            "--shard" => {
                let s = next();
                let (k, n) = s.split_once('/').unwrap_or_else(|| usage());
                a.shard = (
                    k.parse().unwrap_or_else(|_| usage()),
                    n.parse().unwrap_or_else(|_| usage()),
                );
                if a.shard.1 == 0 || a.shard.0 >= a.shard.1 {
                    usage();
                }
            }
            "--mode" => {
                a.mode = match next().as_str() {
                    "greedy" => Mode::Greedy,
                    "mcts" => Mode::Mcts,
                    "mcts-prior" => {
                        eprintln!(
                            "--mode mcts-prior is not built: the v32260 prior needs the host's \
                             frame at every tree node (see README)"
                        );
                        std::process::exit(2)
                    }
                    _ => usage(),
                }
            }
            "--rooms" => {
                a.rooms = match next().as_str() {
                    "boss" => Rooms::Boss,
                    "boss,elite" | "elite,boss" => Rooms::BossElite,
                    "all" => Rooms::All,
                    _ => usage(),
                }
            }
            "--model" => a.model = PathBuf::from(next()),
            "--infer" => a.infer = next(),
            "--tactical-calc" => {
                a.tactical_calc = match next().as_str() {
                    "1" => Some(1),
                    "2" => Some(2),
                    "3" => Some(3),
                    _ => usage(),
                }
            }
            "--tactical-calc-cap" => a.tactical_calc_cap = Some(next().parse().unwrap_or_else(|_| usage())),
            "--obs-format" => {
                a.obs_format = match next().as_str() {
                    "27" => Some(27),
                    "28" => Some(28),
                    _ => usage(),
                }
            }
            "--out" => a.out = Some(PathBuf::from(next())),
            "--sims" => a.sims = next().parse().unwrap_or_else(|_| usage()),
            "--boss-sims" => a.boss_sims = next().parse().unwrap_or_else(|_| usage()),
            "--trees" => a.trees = next().parse().unwrap_or_else(|_| usage()),
            "--dump-ad-trace" => a.dump_ad_trace = Some(PathBuf::from(next())),
            "--concurrent" => a.concurrent = next().parse().unwrap_or_else(|_| usage()),
            "--rayon" => a.rayon = next().parse().unwrap_or_else(|_| usage()),
            "--max-steps" => a.max_steps = next().parse().unwrap_or_else(|_| usage()),
            "--max-run-secs" => a.max_run_secs = next().parse().unwrap_or_else(|_| usage()),
            "--draw-first" => {
                a.draw_first = true;
                i += 1;
                continue;
            }
            "--lethal" => {
                a.lethal = true;
                i += 1;
                continue;
            }
            "--reorder" => {
                a.reorder = true;
                i += 1;
                continue;
            }
            "--swap" => {
                a.reorder = true;
                a.swap = true;
                i += 1;
                continue;
            }
            "--no-swap" => {
                a.no_swap = true;
                i += 1;
                continue;
            }
            "--next-lethal" => {
                a.next_lethal = true;
                i += 1;
                continue;
            }
            "--no-next-lethal" => {
                a.no_next_lethal = true;
                i += 1;
                continue;
            }
            "--rules" => {
                if next() != "all" {
                    usage();
                }
                a.lethal = true;
                a.reorder = true;
                a.swap = true;
                a.next_lethal = true;
                a.draw_first = true;
                a.veto = true;
                a.overblock = true;
            }
            "--rules-budget-ms" => a.rules_budget_ms = next().parse().unwrap_or_else(|_| usage()),
            "--veto" => {
                a.veto = true;
                i += 1;
                continue;
            }
            "--overblock" => {
                a.overblock = true;
                i += 1;
                continue;
            }
            "--ad" => {
                a.ad = true;
                i += 1;
                continue;
            }
            "--fight-net" | "--net" => a.fight_net = Some(next().into()),
            flag @ ("--ad-top-k" | "--front" | "--margin" | "--lcb-beta" | "--hp-weight"
            | "--boundary") => {
                net_options = true;
                let value = next();
                match flag {
                    "--front" => {
                        a.net_cfg.front = sts2_alphadefect::front::FrontMode::parse(&value)
                            .unwrap_or_else(|_| usage())
                    }
                    "--ad-top-k" => a.net_cfg.ad_top_k = value.parse().unwrap_or_else(|_| usage()),
                    "--margin" => a.net_cfg.margin = value.parse().unwrap_or_else(|_| usage()),
                    "--lcb-beta" => a.net_cfg.lcb_beta = value.parse().unwrap_or_else(|_| usage()),
                    "--hp-weight" => {
                        a.net_cfg.hp_weight = value.parse().unwrap_or_else(|_| usage())
                    }
                    _ => {
                        a.net_cfg.boundary = match value.as_str() {
                            "legacy" => None,
                            "act3-boss2" => {
                                BoundaryArg::Act3Boss2.resolve().expect("built-in boundary")
                            }
                            _ => usage(),
                        }
                    }
                }
            }
            "--ad-sims" => a.ad_sims = next().parse().unwrap_or_else(|_| usage()),
            "--ad-boss-sims" => a.ad_boss_sims = next().parse().unwrap_or_else(|_| usage()),
            "--ad-boss-k" => a.ad_boss_k = next().parse().unwrap_or_else(|_| usage()),
            "--ad-hard-boss-sims" => {
                a.ad_hard_boss_sims = next().parse().unwrap_or_else(|_| usage())
            }
            "--ad-hard-boss-k" => a.ad_hard_boss_k = next().parse().unwrap_or_else(|_| usage()),
            "--ad-width" => a.ad_width = next().parse().unwrap_or_else(|_| usage()),
            "--ad-lam" => a.ad_lam = next().parse().unwrap_or_else(|_| usage()),
            "--ad-k" => a.ad_k = next().parse().unwrap_or_else(|_| usage()),
            "--ad-tau" => a.ad_tau = next().parse().unwrap_or_else(|_| usage()),
            "--ad-f48-worlds" => a.ad_f48_worlds = next().parse().unwrap_or_else(|_| usage()),
            "--ad-f48-z" => a.ad_f48_z = next().parse().unwrap_or_else(|_| usage()),
            "--ad-f48-skip-z" => a.ad_f48_skip_z = next().parse().unwrap_or_else(|_| usage()),
            "--ad-f48-mode" => {
                a.ad_f48_mode = match next().as_str() {
                    "paired-t" => F48AmpMode::PairedT,
                    "union" => F48AmpMode::Union,
                    _ => usage(),
                }
            }
            "--ooc-search" => {
                ooc_on = true;
                i += 1;
                continue;
            }
            flag @ ("--ooc-one-step" | "--ooc-compat" | "--ooc-no-event" | "--ooc-halving"
            | "--ooc-dedup-cands") => {
                ooc_options = true;
                match flag {
                    "--ooc-one-step" => ooc.one_step = true,
                    "--ooc-compat" => ooc.compat = true,
                    "--ooc-no-event" => ooc.no_event = true,
                    "--ooc-halving" => ooc.halving = true,
                    _ => ooc.dedup_cands = true,
                }
                i += 1;
                continue;
            }
            flag @ ("--ooc-tau"
            | "--ooc-k"
            | "--ooc-worlds"
            | "--ooc-floors"
            | "--ooc-lam"
            | "--ooc-cvar"
            | "--ooc-min-z"
            | "--ooc-reseed"
            | "--ooc-stage1-worlds"
            | "--ooc-early-z") => {
                ooc_options = true;
                let value = next();
                let num = || value.parse::<f64>().unwrap_or_else(|_| usage());
                let int = || value.parse::<usize>().unwrap_or_else(|_| usage());
                match flag {
                    "--ooc-tau" => ooc.tau = num(),
                    "--ooc-k" => ooc.k = int(),
                    "--ooc-worlds" => ooc.worlds = int(),
                    "--ooc-floors" => ooc.floors = value.parse().unwrap_or_else(|_| usage()),
                    "--ooc-lam" => ooc.lam = num(),
                    "--ooc-cvar" => ooc.cvar = num(),
                    "--ooc-min-z" => ooc.min_z = num(),
                    "--ooc-stage1-worlds" => ooc.stage1_worlds = int(),
                    "--ooc-early-z" => ooc.early_z = num(),
                    _ => {
                        ooc.reseed =
                            ooc_search::Reseed::parse(&value).unwrap_or_else(|| usage())
                    }
                }
            }
            "-v" | "--verbose" => {
                a.verbose = true;
                i += 1;
                continue;
            }
            "--ad-opt" => {
                a.ad_opt = true;
                i += 1;
                continue;
            }
            "--game-version" => {
                a.game_version = match next().parse() {
                    Ok(v @ (GameVersion::V0_114_0 | GameVersion::V0_115_0)) => v,
                    _ => usage(),
                }
            }
            "--game-mode" => {
                a.game_mode = match GameMode::parse(&next()) {
                    Some(m @ (GameMode::Standard | GameMode::Dread)) => m,
                    _ => usage(),
                }
            }
            "--character" => {
                a.character = character(&next()).unwrap_or_else(|| usage());
            }
            "--dread" => {
                a.game_mode = GameMode::Dread;
                i += 1;
                continue;
            }
            "--telemetry" => {
                a.telemetry = true;
                i += 1;
                continue;
            }
            "--record-actions" => {
                a.record_actions = true;
                i += 1;
                continue;
            }
            "--ad-defer" => {
                a.ad_defer = true;
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    if (ooc_options && !ooc_on)
        || !ooc.tau.is_finite()
        || ooc.worlds == 0
        || ooc.floors < 1
        || !(ooc.lam.is_finite() && ooc.lam > 0.0)
        || !(0.0..=1.0).contains(&ooc.cvar)
        || !(ooc.min_z.is_finite() && ooc.min_z >= 0.0)
        || !(ooc.early_z.is_finite() && ooc.early_z >= 0.0)
    {
        usage();
    }
    a.ooc = ooc_on.then_some(ooc);
    if a.no_swap {
        a.swap = false;
    }
    if a.no_next_lethal {
        a.next_lethal = false;
    }
    if (net_options && a.fight_net.is_none())
        || (a.fight_net.is_some() && (a.ad || a.mode != Mode::Greedy))
        || !a.net_cfg.margin.is_finite()
        || !(a.net_cfg.lcb_beta.is_finite() && a.net_cfg.lcb_beta >= 0.0)
        || !(0.0..=1.0).contains(&a.net_cfg.hp_weight)
    {
        usage();
    }
    if a.concurrent == 0 || (a.dump_ad_trace.is_some() && !a.ad) {
        usage();
    }
    // Amplification is part of the AD search; its thresholds are not negative.
    if (a.ad_f48_worlds > 0 && !a.ad)
        || !(a.ad_f48_z.is_finite() && a.ad_f48_z >= 0.0)
        || !(a.ad_f48_skip_z.is_finite() && a.ad_f48_skip_z >= 0.0)
    {
        usage();
    }
    if a.concurrent > 1 && (a.mode != Mode::Greedy || !a.batches()) {
        eprintln!("--concurrent needs --mode greedy and --infer remote:SOCKET or aoti:DIR");
        std::process::exit(2)
    }
    let rules = a.draw_first || a.lethal || a.reorder || a.next_lethal || a.veto || a.overblock;
    if a.seeds.as_os_str().is_empty() || ((rules || a.ad) && a.mode != Mode::Greedy) {
        usage();
    }
    a
}

/// The `--character` value, in any case: the characters the host plays.
fn character(name: &str) -> Option<CharacterId> {
    fool_alphadefect_adapter::host::character(&name.to_uppercase())
}

/// The protocol's name of a `--character`.
fn character_key(c: CharacterId) -> &'static str {
    match c {
        CharacterId::Silent => "SILENT",
        CharacterId::Regent => "REGENT",
        CharacterId::Necrobinder => "NECROBINDER",
        CharacterId::Defect => "DEFECT",
        CharacterId::Ironclad => "IRONCLAD",
        _ => "FOOL",
    }
}

/// A combat action as `(kind, index, target)`: the host's candidates and
/// the search's rows in one form.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Move {
    Play(i64, Option<i64>),
    Potion(i64, Option<i64>),
    EndTurn,
    Other(String),
}

fn move_of(v: &Value) -> Move {
    let int = |k: &str| v.get(k).and_then(Value::as_i64);
    match v.get("action").and_then(Value::as_str) {
        Some("play") => Move::Play(int("card_index").unwrap_or(-1), int("target_index")),
        Some("potion" | "drink_potion") => Move::Potion(
            int("slot").or_else(|| int("potion_slot")).unwrap_or(-1),
            int("target_index"),
        ),
        Some("end_turn") => Move::EndTurn,
        _ => Move::Other(v.to_string()),
    }
}

fn host_move(a: &RunAction) -> Move {
    move_of(&combat_form(&sts2_wire::emit::run_action_to_value(a)))
}

/// The search's pick: the row it crowned (`tags_from_result` puts it first;
/// the advisor's veto only drops cards the game calls unplayable, which the
/// engine's legal actions already leave out).
fn crowned(result: &Value) -> Option<Value> {
    let rows = result.get("actions")?.as_array()?;
    let truthy = |r: &Value, k: &str| r.get(k).and_then(Value::as_bool).unwrap_or(false);
    if let Some(r) = rows.iter().find(|r| truthy(r, "is_best")) {
        return r.get("action").cloned();
    }
    // `crown_engine_heir`: the engine's next preference, else the top row.
    rows.iter()
        .filter_map(|r| r.get("pick_rank").and_then(Value::as_i64).map(|k| (k, r)))
        .min_by_key(|(k, _)| *k)
        .map(|(_, r)| r)
        .or_else(|| rows.first())
        .and_then(|r| r.get("action").cloned())
}

/// A card's identity in hand (for a host list that names one of equal cards).
fn hand_card(c: &sts2_core::CombatState, i: i64) -> Option<String> {
    let uid = *c.player.hand.get(usize::try_from(i).ok()?)?;
    let card = sts2_core::card_by_uid(&c.cards, uid)?;
    Some(format!(
        "{:?}/{}/{}/{:?}",
        card.card_id, card.upgraded, card.extra_upgrades, card.enchantments
    ))
}

#[derive(Default)]
struct Fight {
    room: String,
    act: i64,
    floor: i64,
    enc: Option<String>,
    hp0: i64,
    hp1: Option<i64>,
    decisions: usize,
    searches: usize,
    changed: usize,
    search_ms: f64,
}

impl Fight {
    fn to_value(&self) -> Value {
        json!({"room": self.room, "act": self.act, "floor": self.floor, "enc": self.enc,
               "hp0": self.hp0, "hp1": self.hp1,
               "hp_lost": self.hp1.map(|h| self.hp0 - h),
               "decisions": self.decisions, "searches": self.searches, "changed": self.changed,
               "search_ms": (self.search_ms * 10.0).round() / 10.0})
    }
}

/// One fight turn answered by the advisor's search: the host candidate it
/// maps to, or why there is none.
#[allow(clippy::too_many_arguments)]
fn search_pick(
    rm: &RunManager,
    host: &Host,
    args: &Args,
    room: &str,
    errors: &mut BTreeMap<String, usize>,
) -> Option<usize> {
    let c = rm.combat.as_ref()?;
    let rs = &rm.run_state;
    // What the mod's board carries that the config reads
    // (`fight_search_cfg`, `decision_cfg`).
    let state = json!({
        "room_type": room,
        "act": rs.act_index,
        "run_state": {
            "character": character_key(args.character),
            "ascension": rs.ascension_level,
            "is_last_act": rs.is_last_act(),
            "awaiting_second_boss": rs.awaiting_second_boss(),
        },
    });
    let sims = if room == "Boss" {
        args.boss_sims
    } else {
        args.sims
    };
    // `serve::Advisor::new`'s config.
    let base = RecommendConfig {
        sims,
        threads: args.trees,
        hidden_info: sts2_advisor::serve::HONEST_HIDDEN_INFO.into(),
        c_puct: Some(sts2_advisor::serve::HONEST_C_PUCT),
        draw_widening_c: Some(sts2_advisor::serve::HONEST_DRAW_WIDENING_C),
        ..RecommendConfig::default()
    };
    let fight_cfg = sts2_advisor::serve::fight_search_cfg(&base, &state);
    let cfg = sts2_advisor::advise_combat::decision_cfg(&state, &fight_cfg, sims);
    let mut note = |e: String| {
        let e: String = e.chars().take(100).collect();
        *errors.entry(e).or_default() += 1;
    };
    let wire = match sts2_wire::emit::combat_state_to_value(c) {
        Ok(w) => w,
        Err(e) => {
            note(format!("wire: {e}"));
            return None;
        }
    };
    let fight = match sts2_advisor::combat_mirror::build_state(&wire) {
        Ok(f) => f,
        Err(e) => {
            note(format!("rebuild: {e}"));
            return None;
        }
    };
    // The rebuild's board against the fight's (counted, not acted on): the
    // moves on offer, the hand, the enemies in order (their ids are renumbered).
    {
        let la: Vec<String> = sts2_core::legal_actions(c)
            .iter()
            .map(|a| format!("{a:?}"))
            .collect();
        let lb: Vec<String> = sts2_core::legal_actions(&fight.state)
            .iter()
            .map(|a| format!("{a:?}"))
            .collect();
        let hand = |s: &sts2_core::CombatState| -> Vec<Option<String>> {
            (0..s.player.hand.len())
                .map(|i| hand_card(s, i as i64))
                .collect()
        };
        let foes = |s: &sts2_core::CombatState| -> Vec<(String, i32, i32)> {
            s.enemy_uids
                .iter()
                .filter_map(|u| s.creatures.iter().find(|c| c.id == u.0))
                .map(|c| (c.monster_id.0.to_string(), c.current_hp, c.block))
                .collect()
        };
        if la != lb {
            *errors
                .entry("rebuild differs: legal actions".into())
                .or_default() += 1;
            if std::env::var_os("RUN_EVAL_DEBUG").is_some() {
                eprintln!("LEGAL true {la:?}\n      rebuilt {lb:?}");
            }
        }
        if hand(c) != hand(&fight.state) {
            *errors.entry("rebuild differs: hand".into()).or_default() += 1;
        }
        if foes(c) != foes(&fight.state) {
            *errors.entry("rebuild differs: enemies".into()).or_default() += 1;
            if std::env::var_os("RUN_EVAL_DEBUG").is_some() {
                eprintln!("FOES true {:?} rebuilt {:?}", foes(c), foes(&fight.state));
            }
        }
    }
    let mut note = |e: String| {
        let e: String = e.chars().take(100).collect();
        *errors.entry(e).or_default() += 1;
    };
    let result = match std::panic::catch_unwind(AssertUnwindSafe(|| {
        // Diagnostic: search the engine's own fight instead of the rebuild.
        if std::env::var_os("RUN_EVAL_TRUE_STATE").is_some() {
            sts2_advisor::search::recommend(c, fight.intent_damage_known, &cfg)
        } else {
            sts2_advisor::search::recommend(&fight.state, fight.intent_damage_known, &cfg)
        }
    })) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            note(format!("search: {e}"));
            return None;
        }
        Err(_) => {
            note("search panicked".into());
            return None;
        }
    };
    let Some(best) = crowned(&result) else {
        note("search: no rows".into());
        return None;
    };
    let want = move_of(&best);
    let moves: Vec<Move> = host.actions().iter().map(host_move).collect();
    if std::env::var_os("RUN_EVAL_DEBUG").is_some() {
        let rows: Vec<String> = result["actions"]
            .as_array()
            .map(|r| {
                r.iter()
                    .map(|x| {
                        format!(
                            "{} v{} p{} best{}",
                            x["action"], x["visits"], x["p_win"], x["is_best"]
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        eprintln!(
            "SEARCH turn {} hp {} want {want:?} host {moves:?}\n  rows {}\n  keys {:?}",
            0,
            c.player.current_hp,
            rows.join(" | "),
            result
                .as_object()
                .map(|o| o.keys().cloned().collect::<Vec<_>>())
        );
    }
    if let Some(i) = moves.iter().position(|m| *m == want) {
        return Some(i);
    }
    // The host names one of equal cards: the same card, the same target.
    if let Move::Play(ci, t) = &want {
        let card = hand_card(&fight.state, *ci);
        if card.is_some() {
            if let Some(i) = moves.iter().position(|m| match m {
                Move::Play(hi, ht) => ht == t && hand_card(c, *hi) == card,
                _ => false,
            }) {
                return Some(i);
            }
        }
    }
    note(format!("unmapped pick {want:?}"));
    if args.verbose {
        eprintln!("unmapped {want:?} among {moves:?}");
    }
    None
}

/// The bosses `--ad-hard-boss-*` covers: Act 3's (`act` is the frame
/// header's, from 0) and Vantom.
fn hard_boss(act: i32, enc: Option<&str>) -> bool {
    act == 2 || enc.is_some_and(|e| e.contains("VANTOM"))
}

/// AD search's `(sims, k)` in a boss fight.
fn boss_budget(args: &Args, hard: bool) -> (usize, usize) {
    let over = |base: usize, x: usize| if x > 0 { x } else { base };
    let mut sims = over(args.ad_sims, args.ad_boss_sims);
    let mut k = over(args.ad_k, args.ad_boss_k);
    if hard {
        sims = over(sims, args.ad_hard_boss_sims);
        k = over(k, args.ad_hard_boss_k);
    }
    (sims, k)
}

#[allow(clippy::too_many_lines)]
fn play_run(
    seed: &str,
    idx: usize,
    args: &Args,
    model: &Model,
    net: Option<&Net>,
    carry: &mut ObsState,
) -> Value {
    let t0 = Instant::now();
    let calls0 = model.calls();
    let trips0 = model.trips();
    let hits0 = model.cache_hits();
    let mut errors: BTreeMap<String, usize> = BTreeMap::new();
    let mut fights: Vec<Fight> = Vec::new();
    let cfg = RunConfig {
        seed: seed.to_string(),
        ascension: 10,
        stall_turns: 20,
        loop_cut: true,
        route_summary: true,
    };
    let (mut host, mut rm) = match Host::new_run_as(carry.clone(), &cfg, args.game_mode, args.character) {
        Ok(x) => x,
        Err(e) => return json!({"seed": seed, "idx": idx, "win": 0, "stuck": 1, "err": e}),
    };
    let mut stepped = false;
    let mut steps = 0usize;
    let mut in_fight = false;
    let mut search_ms = 0.0;
    let mut searched: Vec<f64> = Vec::new();
    let mut header = [0i32; 64];
    let mut err: Option<String> = None;
    // `--draw-first`: plans checked, draw cards moved any slot, plays
    // changed (the draw card reached the front), and the checks' times.
    let mut df_checks = 0usize;
    let mut df_moved = 0usize;
    let mut df_taken = 0usize;
    let mut df_ms: Vec<f64> = Vec::new();
    let mut df_stops: BTreeMap<String, usize> = BTreeMap::new();
    // `--lethal` / `--reorder`: decisions the rules ran on, what fired, the
    // plays changed, the stops, the lethal lines skipped for a potion.
    let mut rs_checks = 0usize;
    let mut rs_lethal = 0usize;
    let mut rs_reorder = 0usize;
    let mut rs_retargets = 0usize;
    let mut rs_swaps = 0usize;
    let mut rs_next_lethal = 0usize;
    let mut rs_taken = 0usize;
    let mut rs_potion_only = 0usize;
    // Rule 1b: a search's move checked against the held lethal line, and
    // overruled.
    let mut rs_hold_checks = 0usize;
    let mut rs_held = 0usize;
    let mut rs_hold_skips: BTreeMap<String, usize> = BTreeMap::new();
    let mut rs_ms: Vec<f64> = Vec::new();
    let mut rs_skips: BTreeMap<String, usize> = BTreeMap::new();
    // `--veto` / `--overblock`: positions checked, the rules' checks, the
    // plays changed, why a check was not proven, and the time.
    let mut r35 = Rules35::default();
    let mut line = std::collections::VecDeque::<segment::Move>::new();
    let mut ad = AdStats::default();
    let mut tm = Laps::new(model, args.concurrent);
    let mut ooc_tally = ooc_search::Tally::default();
    let mut tel = args.telemetry.then(telemetry::Telemetry::default);
    let mut tape: Vec<usize> = Vec::new();
    let ad_cfg = sts2_alphadefect::ad_search::Cfg {
        sims: args.ad_sims,
        width: args.ad_width,
        lam: args.ad_lam,
        k: args.ad_k,
        tau: args.ad_tau,
        opt: args.ad_opt,
        defer_pending: args.ad_defer,
        f48_amp_worlds: args.ad_f48_worlds,
        f48_amp_z: args.ad_f48_z,
        f48_amp_mode: args.ad_f48_mode,
        f48_amp_skip_z: args.ad_f48_skip_z,
        ..Default::default()
    };
    loop {
        tm.lap(model, "other");
        let f = match host.observe(&mut rm, stepped) {
            Ok(f) => f,
            Err(e) => {
                err = Some(format!("observe failed: {e}"));
                break;
            }
        };
        tm.lap(model, "observe");
        if let Some(t) = &mut tel {
            t.at_decision(&rm);
        }
        let n = f.frame.header.len().min(header.len());
        header[..n].copy_from_slice(&f.frame.header[..n]);
        // The host walks the ending screens after the last boss (C# does):
        // the run is over at its game-over frame.
        if f.choices.is_empty() || header[4] != 0 {
            break;
        }
        let combat = f.kind == "Combat" && rm.combat.is_some();
        // A fight lasts while the engine is in one (its in-fight screens too).
        let fighting =
            rm.phase() == Phase::Combat && rm.combat.as_ref().is_some_and(|c| !c.is_over);
        let rs = &rm.run_state;
        if fighting && !in_fight {
            let c = rm.combat.as_ref().expect("fight");
            fights.push(Fight {
                room: if c.is_boss {
                    "Boss"
                } else if c.is_elite {
                    "Elite"
                } else {
                    "Monster"
                }
                .into(),
                act: i64::from(header[6]),
                floor: i64::from(header[7]),
                enc: sts2_wire::emit::run_manager::combat_encounter_id(&rm).map(str::to_string),
                hp0: i64::from(rs.current_hp),
                ..Fight::default()
            });
        } else if !fighting && in_fight {
            if let Some(fl) = fights.last_mut() {
                fl.hp1 = Some(i64::from(rs.current_hp));
            }
        }
        in_fight = fighting;
        let nc = f.choices.len();
        let mut probs: Vec<f64> = Vec::new();
        let greedy = if nc > 1 {
            match model.eval(&f.frame) {
                Ok(o) => {
                    probs = o.probs();
                    o.argmax()
                }
                Err(e) => {
                    err = Some(format!("model: {e}"));
                    break;
                }
            }
        } else {
            0
        };
        tm.lap(model, "greedy");
        let mut act = greedy;
        if combat {
            if let Some(fl) = fights.last_mut() {
                fl.decisions += 1;
            }
        }
        let fight_turn = combat
            && rm
                .combat
                .as_ref()
                .is_some_and(|c| c.pending_choice.is_none())
            && f.choices
                .iter()
                .all(|c| matches!(c, RunChoice::Combat(Choice::Core(_))));
        let room = fights.last().map(|x| x.room.clone()).unwrap_or_default();
        let wanted = match args.rooms {
            Rooms::All => true,
            Rooms::Boss => room == "Boss",
            Rooms::BossElite => room == "Boss" || room == "Elite",
        };
        if args.mode == Mode::Mcts && fight_turn && wanted && nc > 1 {
            let ts = Instant::now();
            let pick = search_pick(&rm, &host, args, &room, &mut errors);
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            search_ms += ms;
            searched.push(ms);
            if let Some(fl) = fights.last_mut() {
                fl.searches += 1;
                fl.search_ms += ms;
                if let Some(p) = pick {
                    if p != greedy {
                        fl.changed += 1;
                    }
                }
            }
            if let Some(p) = pick {
                act = p;
            }
        }
        // Rule 1 or 2 fired: rules 3 and 5 read the model's own move only.
        let mut rule_fired = false;
        let trace_on = fight_turn
            && nc > 1
            && std::env::var("STS2_TRACE_LETHAL").is_ok_and(|v| v == "1")
            && wanted;
        let mut trace_rules = String::new();
        // Rule 1b: the model's own line wins this turn (`rules::hold_against`).
        let mut hold: Option<Vec<sts2_alphadefect::replay::Taken>> = None;
        let rules_on = args.lethal || args.reorder || args.next_lethal;
        tm.lap(model, "other");
        if rules_on && fight_turn && nc > 1 {
            let cfg = sts2_alphadefect::rules::Cfg {
                lethal: args.lethal,
                reorder: args.reorder,
                swap: args.swap,
                next_lethal: args.next_lethal,
                draw_first: args.draw_first,
                budget_ms: args.rules_budget_ms,
                ..sts2_alphadefect::rules::Cfg::default()
            };
            let ts = Instant::now();
            let got = sts2_alphadefect::backend::rules_pick(model, &host, &rm, greedy, &cfg);
            if trace_on {
                if let Some((p, r)) = &got {
                    trace_rules = format!(
                        "pick={p:?} lethal={:?} reorder_fired={:?} next={:?}",
                        r.lethal.as_ref().map(|l| (
                            l.found,
                            l.fired,
                            l.skip.clone(),
                            l.line.clone(),
                            l.complete
                        )),
                        r.reorder.as_ref().map(|x| (x.fired, x.stop.clone())),
                        r.next_lethal.as_ref().map(|x| (x.fired, x.stop.clone())),
                    );
                } else {
                    trace_rules = "rules_pick None".into();
                }
            }
            rs_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
            rs_checks += 1;
            if let Some((pick, r)) = got {
                let short = |s: &str| {
                    s.split(':')
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(60)
                        .collect::<String>()
                };
                if let Some(l) = &r.lethal {
                    hold.clone_from(&l.hold);
                    if l.fired {
                        rule_fired = true;
                        rs_lethal += 1;
                    } else if let Some(k) = &l.skip {
                        *rs_skips.entry(format!("lethal: {}", short(k))).or_default() += 1;
                    }
                    if l.potion_only {
                        rs_potion_only += 1;
                    }
                }
                if let Some(x) = &r.reorder {
                    if x.fired {
                        rule_fired = true;
                        rs_reorder += 1;
                        rs_retargets += usize::from(x.retargets > 0);
                        rs_swaps += usize::from(x.swap.is_some());
                    } else if let Some(k) = &x.stop {
                        *rs_skips
                            .entry(format!("reorder: {}", short(k)))
                            .or_default() += 1;
                    }
                }
                if let Some(x) = &r.next_lethal {
                    if x.fired {
                        rule_fired = true;
                        rs_next_lethal += 1;
                    } else if let Some(k) = &x.stop {
                        *rs_skips
                            .entry(format!("next_lethal: {}", short(k)))
                            .or_default() += 1;
                    }
                }
                if r.draw_first.as_ref().is_some_and(|v| v.moved_by > 0) {
                    df_moved += 1;
                }
                if let Some(p) = pick {
                    if p != greedy {
                        rs_taken += 1;
                        act = p;
                    }
                }
            }
        } else if args.draw_first && fight_turn && nc > 1 {
            if let Some((pick, v)) =
                sts2_alphadefect::backend::draw_first_pick(model, &host, &rm, greedy)
            {
                df_checks += 1;
                df_ms.push(v.ms);
                if v.moved_by > 0 {
                    df_moved += 1;
                }
                let stop = v.stop.as_deref().unwrap_or("front");
                let stop = stop.split(':').take(2).collect::<Vec<_>>().join(":");
                *df_stops.entry(stop).or_default() += 1;
                if let Some(p) = pick {
                    if p != greedy {
                        df_taken += 1;
                        act = p;
                    }
                }
            }
        }
        tm.lap(model, "rules");
        if (args.veto || args.overblock) && fight_turn && nc > 1 && act == greedy && !rule_fired {
            let cfg = sts2_alphadefect::rules35::Cfg {
                veto: args.veto,
                overblock: args.overblock,
                ..Default::default()
            };
            let (pick, out) =
                sts2_alphadefect::rules35::pick(model, &host, &rm, &probs, greedy, &cfg);
            r35.note(&out);
            if let Some(p) = pick {
                if p != greedy {
                    act = p;
                }
            }
        }
        tm.lap(model, "rules35");
        let act_pre_ad = act;
        // AD search: a decision in a `--rooms` fight (its in-fight selects
        // too, as the original searched every in-combat frame) that no rule
        // changed or settled.
        if let Some(net) = net {
            if !fighting || !wanted {
                line.clear();
            } else if nc > 1 {
                if let Some(pick) = line
                    .pop_front()
                    .and_then(|m| segment::host_move(&host, &rm, &m))
                {
                    act = pick;
                } else {
                    line.clear();
                    if fight_turn
                        && sts2_alphadefect::ad_search::gated(&probs, &ad_cfg)
                        && first_index(&frame_keys(&f.frame)).len() > 1
                    {
                        let mut cfg = args.net_cfg.clone();
                        if !(rs.act_index == 3 && room == "Boss" && rs.at_second_boss_point()) {
                            cfg.boundary = None;
                        }
                        let dec = sts2_alphadefect::ad_search::decision_seed(seed, steps);
                        let ts = Instant::now();
                        let result = segment::search_net(&host, &rm, &probs, model, net, dec, &cfg);
                        let ms = ts.elapsed().as_secs_f64() * 1000.0;
                        search_ms += ms;
                        searched.push(ms);
                        let fl = fights.last_mut().expect("active fight");
                        fl.searches += 1;
                        fl.search_ms += ms;
                        match result {
                            Ok((out, _)) if out.changed => {
                                fl.changed += 1;
                                act = out.best;
                                line.extend(out.line.into_iter().skip(1));
                            }
                            Ok(_) => {}
                            Err(e) => *errors.entry(format!("fight-net: {e}")).or_default() += 1,
                        }
                    }
                }
            } else if line
                .front()
                .is_some_and(|m| segment::host_move(&host, &rm, m) == Some(0))
            {
                line.pop_front();
            }
            tm.lap(model, "fight_net");
        }
        // The boss budgets change `k`, which the gate reads.
        let mut step_cfg = ad_cfg.clone();
        if args.ad && room == "Boss" {
            let enc = fights.last().and_then(|x| x.enc.as_deref());
            (step_cfg.sims, step_cfg.k) = boss_budget(args, hard_boss(header[6], enc));
        }
        if args.ad
            && header[11] != 0
            && wanted
            && nc > 1
            && act == greedy
            && !rule_fired
            && sts2_alphadefect::ad_search::gated(&probs, &step_cfg)
        {
            let fl = fights.last();
            let act3 = fights
                .iter()
                .filter(|x| x.room == "Boss" && x.act == 2)
                .count();
            let ctx = sts2_alphadefect::ad_search::FightCtx {
                boss3_first: fl.is_some_and(|x| x.room == "Boss" && x.act == 2) && act3 == 1,
                floor0: fl.map_or(0, |x| x.floor as i32),
            };
            let ts = Instant::now();
            let dec = sts2_alphadefect::ad_search::decision_seed(seed, steps);
            let got = {
                let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(&rm, &host);
                let at = || {
                    let player = &rm.combat.as_ref().expect("a fight").player;
                    ad_trace::Root {
                        seed,
                        step: steps,
                        floor: header[7],
                        act: header[6],
                        room_type: &room,
                        hp: player.current_hp,
                        max_hp: player.max_hp,
                        n_potions: player.potions.len(),
                    }
                };
                ad_trace::traced_search(
                    args.ad_trace.as_ref(),
                    at,
                    &mut ws,
                    model,
                    &f.frame,
                    &probs,
                    dec,
                    ctx,
                    &step_cfg,
                )
            };
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            search_ms += ms;
            searched.push(ms);
            match got {
                Ok(o) => {
                    ad.note(&o);
                    if let Some(fl) = fights.last_mut() {
                        fl.searches += 1;
                        fl.search_ms += ms;
                        fl.changed += usize::from(o.changed);
                    }
                    if o.changed {
                        act = o.best;
                    }
                }
                Err(e) => {
                    *errors
                        .entry(format!("ad: {}", e.chars().take(60).collect::<String>()))
                        .or_default() += 1;
                }
            }
        }
        tm.lap(model, "ad");
        if let Some(cfg) = &args.ooc {
            if ooc_search::gated(&host, &rm, &f, &probs, greedy, cfg) {
                let dec = sts2_alphadefect::ad_search::decision_seed(seed, steps);
                let ts = Instant::now();
                let got = ooc_search::search(model, &host, &rm, &f, &probs, greedy, dec, cfg);
                ooc_tally.note(&f.kind, &got, ts.elapsed().as_secs_f64() * 1000.0);
                match got {
                    Ok(o) => act = o.pick,
                    Err(a) => {
                        let why: String = a.why.chars().take(60).collect();
                        *errors.entry(format!("ooc: {why}")).or_default() += 1;
                    }
                }
                tm.lap(model, "ooc_search");
            }
        }
        if act != act_pre_ad {
            if let Some(h) = &hold {
                rs_hold_checks += 1;
                match sts2_alphadefect::backend::hold_pick(
                    model,
                    &host,
                    &rm,
                    h,
                    act,
                    sts2_alphadefect::ad_live::HOLD_BUDGET_MS,
                ) {
                    Err(why) => {
                        let why: String = why
                            .split(':')
                            .next()
                            .unwrap_or("")
                            .chars()
                            .take(60)
                            .collect();
                        *rs_hold_skips.entry(why).or_default() += 1;
                    }
                    Ok(_) => {
                        rs_held += 1;
                        if let Some(fl) = fights.last_mut() {
                            fl.changed = fl.changed.saturating_sub(1);
                        }
                        act = act_pre_ad;
                    }
                }
            }
        }
        if trace_on {
            let c = rm.combat.as_ref().expect("fight");
            let cfg = sts2_alphadefect::rules::Cfg::default();
            let dl = Instant::now() + std::time::Duration::from_millis(2000);
            let ls = sts2_alphadefect::rules::search_lethal(c, &cfg, dl);
            let free = ls.found.iter().any(|f| f.potions == 0);
            let one = ls
                .found
                .iter()
                .any(|f| f.potions == 0 && f.moves.len() == 1);
            // Does the move played keep a potion-free lethal (or win)?
            let keeps = free.then(|| {
                let mut h = host.clone();
                let mut r2 = rm.clone();
                if h.step(&mut r2, act).is_err() {
                    return false;
                }
                match r2.combat.as_ref() {
                    Some(c2) if c2.is_over => c2.player_won,
                    Some(c2) => sts2_alphadefect::rules::search_lethal(c2, &cfg, dl)
                        .found
                        .iter()
                        .any(|f| f.potions == 0),
                    None => true,
                }
            });
            let acts = host.actions();
            eprintln!(
                "TRACE {}",
                json!({"idx": idx, "floor": fights.last().map(|x| x.floor), "room": room,
                       "round": c.round, "free": free, "one": one, "complete": ls.complete,
                       "greedy": format!("{:?}", acts.get(greedy)), "act": format!("{:?}", acts.get(act)),
                       "changed": act != greedy, "rule_fired": rule_fired, "pre_ad": act_pre_ad, "hold": hold.is_some(),
                       "keeps": keeps, "rules": trace_rules})
            );
        }
        if let (Some(t), Some(choice)) = (&mut tel, f.choices.get(act)) {
            t.before(&rm, choice, host.actions().get(act));
        }
        if let Err(e) = host.step(&mut rm, act) {
            err = Some(format!("step failed: {e}"));
            break;
        }
        if let Some(t) = &mut tel {
            t.after(&rm);
        }
        stepped = true;
        tape.push(act);
        tm.lap(model, "step");
        steps += 1;
        if steps >= args.max_steps {
            err = Some("step cap".into());
            break;
        }
        if t0.elapsed().as_secs_f64() > args.max_run_secs {
            err = Some("time cap".into());
            break;
        }
    }
    let rs = &rm.run_state;
    if std::env::var_os("RUN_EVAL_DEBUG").is_some() {
        eprintln!(
            "END phase {:?} ending {} is_over {} won {} hdr4 {} hdr5 {} hdr15 {} kind? combat_over {:?}",
            rm.phase(), host.ending() == Default::default(), rs.is_over, rs.player_won, header[4], header[5], header[15],
            rm.combat.as_ref().map(|c| (c.is_over, c.player_won))
        );
    }
    if in_fight {
        if let Some(fl) = fights.last_mut() {
            if fl.hp1.is_none() && !rs.player_won {
                fl.hp1 = Some(i64::from(rs.current_hp.max(0)));
            }
        }
    }
    let stuck = err.is_some() || header[15] != 0;
    let win = err.is_none() && header[5] != 0 && header[15] == 0;
    let floor = i64::from(header[7]);
    let act = i64::from(header[6]);
    // The C# summary's `death`: the last fight's room and act when the run
    // ended on its floor, else "non-combat".
    let death = if win || err.is_some() {
        Value::Null
    } else {
        match fights.last() {
            Some(l) if l.floor == floor => {
                json!({"room": l.room, "act": l.act, "floor": l.floor, "enc": l.enc,
                       "tag": format!("{}:{}", l.room, l.act)})
            }
            _ => json!({"tag": "non-combat", "floor": floor}),
        }
    };
    let mut by_room: BTreeMap<String, Value> = BTreeMap::new();
    for fl in &fights {
        let b = by_room.entry(fl.room.clone()).or_insert_with(
            || json!({"n": 0, "searches": 0, "changed": 0, "hp_lost": 0, "n_done": 0}),
        );
        b["n"] = json!(b["n"].as_i64().unwrap_or(0) + 1);
        b["searches"] = json!(b["searches"].as_u64().unwrap_or(0) + fl.searches as u64);
        b["changed"] = json!(b["changed"].as_u64().unwrap_or(0) + fl.changed as u64);
        if let Some(h1) = fl.hp1 {
            b["hp_lost"] = json!(b["hp_lost"].as_i64().unwrap_or(0) + fl.hp0 - h1);
            b["n_done"] = json!(b["n_done"].as_i64().unwrap_or(0) + 1);
        }
    }
    let bosses: Vec<Value> = fights
        .iter()
        .filter(|f| f.room == "Boss")
        .map(|f| json!({"act": f.act, "floor": f.floor, "enc": f.enc, "hp0": f.hp0, "hp1": f.hp1}))
        .collect();
    searched.sort_by(f64::total_cmp);
    df_ms.sort_by(f64::total_cmp);
    let df_pct = |q: f64| -> Value {
        if df_ms.is_empty() {
            Value::Null
        } else {
            let i = ((df_ms.len() - 1) as f64 * q).round() as usize;
            json!((df_ms[i] * 100.0).round() / 100.0)
        }
    };
    let draw_first = if args.draw_first {
        json!({"checks": df_checks, "moved": df_moved, "taken": df_taken,
               "ms_p50": df_pct(0.5), "ms_p90": df_pct(0.9), "ms_max": df_pct(1.0),
               "stops": df_stops})
    } else {
        Value::Null
    };
    rs_ms.sort_by(f64::total_cmp);
    let rs_pct = |q: f64| -> Value {
        if rs_ms.is_empty() {
            Value::Null
        } else {
            let i = ((rs_ms.len() - 1) as f64 * q).round() as usize;
            json!((rs_ms[i] * 10.0).round() / 10.0)
        }
    };
    let rules = if args.lethal || args.reorder || args.next_lethal {
        json!({"checks": rs_checks, "lethal": rs_lethal, "reorder": rs_reorder,
               "retargets": rs_retargets, "swaps": rs_swaps, "swap": args.swap,
               "next_lethal": rs_next_lethal, "next_lethal_on": args.next_lethal,
               "hold_checks": rs_hold_checks, "held": rs_held, "hold_skips": rs_hold_skips, "taken": rs_taken, "draw_first_moved": df_moved,
               "potion_only_skipped": rs_potion_only,
               "budget": rs_skips.iter().filter(|(k, _)| k.ends_with("budget")).map(|(_, v)| v).sum::<usize>(),
               "ms_p50": rs_pct(0.5), "ms_p90": rs_pct(0.9), "ms_p99": rs_pct(0.99), "ms_max": rs_pct(1.0),
               "skips": rs_skips})
    } else {
        Value::Null
    };
    let pct = |q: f64| -> Value {
        if searched.is_empty() {
            Value::Null
        } else {
            let i = ((searched.len() - 1) as f64 * q).round() as usize;
            json!((searched[i] * 10.0).round() / 10.0)
        }
    };
    // The next run of this process continues from this one's encoder latches
    // (the won-combat count of header 12 is process-wide, as in the reference host).
    *carry = host.obs_state().clone();
    let mut record = json!({
        "seed": seed,
        "idx": idx,
        "mode": match args.mode { Mode::Greedy => "greedy", Mode::Mcts => "mcts" },
        "rooms": if args.mode == Mode::Mcts {
            json!(args.rooms.name())
        } else { Value::Null },
        "sims": if args.mode == Mode::Mcts { json!([args.sims, args.boss_sims, args.trees]) } else { Value::Null },
        "win": i32::from(win),
        "stuck": i32::from(stuck),
        "err": err,
        "floor": floor,
        "act": act,
        "steps": steps,
        "searches": fights.iter().map(|f| f.searches).sum::<usize>(),
        "changed": fights.iter().map(|f| f.changed).sum::<usize>(),
        // Searches that fell back to the model (the rebuild diffs are notes).
        "search_errors": errors
            .iter()
            .filter(|(k, _)| !k.starts_with("rebuild differs"))
            .map(|(_, v)| v)
            .sum::<usize>(),
        "errors": errors,
        "s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "infer": model.backend(),
        "model_calls": model.calls() - calls0,
        "model_trips": model.trips() - trips0,
        "model_cache_hits": model.cache_hits() - hits0,
        "s_search": (search_ms / 100.0).round() / 10.0,
        "search_ms_p50": pct(0.5),
        "search_ms_p90": pct(0.9),
        "search_ms_max": pct(1.0),
        "draw_first": draw_first,
        "rules": rules,
        "rules35": if args.veto || args.overblock { r35.to_value() } else { Value::Null },
        "ad": if args.ad { ad.to_value() } else { Value::Null },
        "ad_prof": if sts2_alphadefect::ad_world::prof::on() {
            json!(sts2_alphadefect::ad_world::prof::take()
                .into_iter()
                .map(|(p, ns, n)| (p.to_string(), json!([ns, n])))
                .collect::<serde_json::Map<_, _>>())
        } else {
            Value::Null
        },
        "time": tm.to_value(),
        "death": death,
        "bosses": bosses,
        "by_room": by_room,
        "fights": fights.iter().map(Fight::to_value).collect::<Vec<_>>(),
    });
    // Only with the flag: without it the record is as it was.
    if let Some(cfg) = &args.ooc {
        record["ooc_search"] = ooc_tally.to_value(cfg);
    }
    if let Some(t) = &tel {
        let elites = fights.iter().filter(|f| f.room == "Elite").count();
        record["telemetry"] = t.to_value(&rm, elites);
    }
    if args.record_actions {
        record["actions"] = json!(tape);
        record["engine"] =
            json!({"core": sts2_core::SRC_HASH, "content": sts2_content::SRC_HASH});
    }
    record
}

/// Where a run's wall time went, by phase of the decision loop: wall
/// seconds, the model's share of them (inside `Model::eval`: the remote
/// round trips), and the CPU seconds of the run (the process's; with
/// `--concurrent`, the run's thread's).
struct Laps {
    t: Instant,
    e: u64,
    /// The `/proc` file the CPU seconds are read from.
    stat: &'static str,
    cpu0: f64,
    wall: BTreeMap<&'static str, f64>,
    model: BTreeMap<&'static str, f64>,
}

/// User + system CPU seconds in `stat`: of this process (`/proc/self/stat`) or
/// of this thread (`/proc/thread-self/stat`).
fn cpu_s(stat: &str) -> f64 {
    std::fs::read_to_string(stat)
        .ok()
        .and_then(|s| {
            let rest = s.rsplit_once(')')?.1.split_whitespace().collect::<Vec<_>>();
            let u: f64 = rest.get(11)?.parse().ok()?;
            let k: f64 = rest.get(12)?.parse().ok()?;
            Some((u + k) / 100.0)
        })
        .unwrap_or(0.0)
}

impl Laps {
    fn new(model: &Model, concurrent: usize) -> Self {
        let stat = if concurrent > 1 {
            "/proc/thread-self/stat"
        } else {
            "/proc/self/stat"
        };
        Self {
            t: Instant::now(),
            e: model.eval_ns(),
            stat,
            cpu0: cpu_s(stat),
            wall: BTreeMap::new(),
            model: BTreeMap::new(),
        }
    }

    fn lap(&mut self, model: &Model, name: &'static str) {
        let e = model.eval_ns();
        *self.wall.entry(name).or_default() += self.t.elapsed().as_secs_f64();
        *self.model.entry(name).or_default() += (e - self.e) as f64 / 1e9;
        self.t = Instant::now();
        self.e = e;
    }

    fn to_value(&self) -> Value {
        let r = |m: &BTreeMap<&str, f64>| -> Value {
            json!(m
                .iter()
                .map(|(k, v)| ((*k).to_string(), json!((v * 1000.0).round() / 1000.0)))
                .collect::<serde_json::Map<_, _>>())
        };
        json!({"wall": r(&self.wall), "model": r(&self.model), "cpu_s": ((cpu_s(self.stat) - self.cpu0) * 100.0).round() / 100.0})
    }
}

/// The `--ad` record of a run: per-search sums, as the original's `tree`.
#[derive(Default)]
struct AdStats {
    searches: usize,
    changed: usize,
    sims: usize,
    evals: usize,
    leaf_evals: usize,
    dup_later: usize,
    dup_same_wave_xparent: usize,
    collide_same_edge: usize,
    dup_info_extra: usize,
    dup_frame_eq: usize,
    dup_frame_ne: usize,

    nodes: usize,
    chance: usize,
    term: usize,
    post: usize,
    errors: usize,
    depth: usize,
    max_depth: usize,
    batches: usize,
    ms: f64,
    ms_worlds: f64,
    ms_eval: f64,
    kills: usize,
    merged: usize,
    masked: usize,
    f48_amp_roots: usize,
    f48_amp_extra_sims: usize,
    f48_amp_changed_vs_std: usize,
}

impl AdStats {
    fn note(&mut self, o: &sts2_alphadefect::ad_search::Out) {
        self.searches += 1;
        self.changed += usize::from(o.changed);
        self.sims += o.sims;
        self.evals += o.evals;
        self.leaf_evals += o.leaf_evals;
        self.dup_later += o.dup_later;
        self.dup_same_wave_xparent += o.dup_same_wave_xparent;
        self.collide_same_edge += o.collide_same_edge;
        self.dup_info_extra += o.dup_info_extra;
        self.dup_frame_eq += o.dup_frame_eq;
        self.dup_frame_ne += o.dup_frame_ne;

        self.nodes += o.nodes;
        self.chance += o.chance;
        self.term += o.term;
        self.post += o.post;
        self.errors += o.errors;
        self.depth += o.depth;
        self.max_depth = self.max_depth.max(o.max_depth);
        self.batches += o.batches;
        self.ms += o.ms;
        self.ms_worlds += o.ms_worlds;
        self.ms_eval += o.ms_eval;
        self.kills += usize::from(o.kill);
        self.merged += o.merged;
        self.masked += o.masked;
        self.f48_amp_roots += usize::from(o.f48_amp_applied);
        self.f48_amp_extra_sims += o.f48_amp_extra_sims;
        self.f48_amp_changed_vs_std += usize::from(o.f48_amp_changed_vs_std);
    }

    fn to_value(&self) -> Value {
        json!({"searches": self.searches, "changed": self.changed, "sims": self.sims, "evals": self.evals,
               "leaf_evals": self.leaf_evals,
               "dup_later": self.dup_later,
               "dup_same_wave_xparent": self.dup_same_wave_xparent,
               "collide_same_edge": self.collide_same_edge,
               "dup_info_extra": self.dup_info_extra,
               "dup_frame_eq": self.dup_frame_eq,
               "dup_frame_ne": self.dup_frame_ne,
               "nodes": self.nodes, "chance": self.chance, "term": self.term, "post": self.post,
               "errors": self.errors, "depth": self.depth, "max_depth": self.max_depth,
               "batches": self.batches, "ms": self.ms.round(), "ms_worlds": self.ms_worlds.round(), "ms_eval": self.ms_eval.round(),
               "kills": self.kills, "merged": self.merged, "masked": self.masked,
               "f48_amp_roots": self.f48_amp_roots, "f48_amp_extra_sims": self.f48_amp_extra_sims,
               "f48_amp_changed_vs_std": self.f48_amp_changed_vs_std})
    }
}

/// The `--veto` / `--overblock` record of a run.
#[derive(Default)]
struct Rules35 {
    positions: usize,
    veto_screens: usize,
    veto_full: usize,
    vetoed: usize,
    veto_fired: usize,
    ob_gated: usize,
    ob_tried: usize,
    ob_fired: usize,
    /// Verdicts that were "not proven", by reason (first two `:` parts).
    not_proven: BTreeMap<String, usize>,
    ms: Vec<f64>,
}

impl Rules35 {
    fn note(&mut self, out: &sts2_alphadefect::rules35::Out) {
        use sts2_alphadefect::dominance::Verdict;
        let mut np = |v: &Verdict| {
            if let Verdict::NotProven { reason } = v {
                let r = reason.split(':').take(2).collect::<Vec<_>>().join(":");
                *self.not_proven.entry(r).or_default() += 1;
            }
        };
        if let Some(v) = &out.veto {
            for c in &v.checked {
                np(&c.screen);
                if let Some(f) = &c.full {
                    np(f);
                }
            }
        }
        if let Some(o) = &out.overblock {
            for t in &o.tried {
                np(&t.verdict);
            }
        }
        self.positions += 1;
        if let Some(v) = &out.veto {
            self.veto_screens += v.checked.len();
            self.veto_full += v.checked.iter().filter(|c| c.full.is_some()).count();
            self.vetoed += v.vetoed.len();
            self.veto_fired += usize::from(v.pick.is_some());
        }
        if let Some(o) = &out.overblock {
            self.ob_gated += usize::from(o.gated);
            self.ob_tried += o.tried.len();
            self.ob_fired += usize::from(o.pick.is_some());
        }
        self.ms.push(out.ms());
    }

    fn to_value(&self) -> Value {
        let mut ms = self.ms.clone();
        ms.sort_by(f64::total_cmp);
        let pct = |q: f64| -> Value {
            if ms.is_empty() {
                Value::Null
            } else {
                let i = ((ms.len() - 1) as f64 * q).round() as usize;
                json!((ms[i] * 10.0).round() / 10.0)
            }
        };
        json!({
            "positions": self.positions,
            "veto": {"screens": self.veto_screens, "full": self.veto_full,
                     "vetoed": self.vetoed, "fired": self.veto_fired},
            "overblock": {"gated": self.ob_gated, "tried": self.ob_tried, "fired": self.ob_fired},
            "not_proven": self.not_proven,
            "ms_sum": (ms.iter().sum::<f64>()).round(),
            "ms_p50": pct(0.5), "ms_p90": pct(0.9), "ms_p99": pct(0.99), "ms_max": pct(1.0),
        })
    }
}

fn main() {
    let mut args = parse_args();
    args.ad_trace = args.dump_ad_trace.as_ref().map(|p| {
        ad_trace::Sink::open(p).unwrap_or_else(|e| {
            eprintln!("run_eval: ad trace: {e}");
            std::process::exit(2)
        })
    });
    // The search's root-parallel trees run on rayon; one process plays one
    // run, so by default each process keeps to one core (the trees' seeds
    // fix the result whatever the pool size).
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", args.rayon.max(1).to_string());
    }
    let _scope = sts2_e2e::build::Scope::enter(args.game_version);
    sts2_core::event_log::arm_new_combats(true);
    sts2_advisor::serve::install_engine();
    let raw = std::fs::read_to_string(&args.seeds).expect("seed file");
    let seeds: Vec<String> = match serde_json::from_str::<Value>(&raw) {
        Ok(v) => v
            .get("seeds")
            .unwrap_or(&v)
            .as_array()
            .expect("a seeds array")
            .iter()
            .map(|s| s.as_str().expect("seed string").to_string())
            .collect(),
        // One seed per line.
        Err(_) => raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
    };
    let net = args.fight_net.as_ref().map(|p| {
        Net::load(p).unwrap_or_else(|e| {
            eprintln!("run_eval: fight-net: {e}");
            std::process::exit(2)
        })
    });
    // One model, or one per run played at a time.
    let mut models = if args.concurrent > 1 {
        Model::open_shared(&args.infer, args.concurrent)
    } else {
        Model::open(&args.infer, &args.model).map(|m| vec![m])
    }
    .unwrap_or_else(|e| {
        eprintln!("run_eval: model: {e}");
        std::process::exit(2)
    });
    if let Some(ver) = args.tactical_calc {
        for m in &mut models {
            m.ask_tactical(ver).unwrap_or_else(|e| {
                eprintln!("run_eval: --tactical-calc {ver}: {e}");
                std::process::exit(2)
            });
        }
    }
    let trained = models[0].tactical();
    if let Some(cap) = args.tactical_calc_cap {
        for m in &mut models {
            m.ask_turn_cap(cap).unwrap_or_else(|e| {
                eprintln!("run_eval: --tactical-calc-cap {cap}: {e}");
                std::process::exit(2)
            });
        }
    }
    let tactical = models[0].tactical();
    if tactical.ver != 0 {
        let from = match (tactical.stated, args.tactical_calc) {
            (true, _) => "the model's",
            (false, Some(_)) => "--tactical-calc; the model does not say",
            (false, None) => "assumed; the model does not say",
        };
        eprintln!("run_eval: tactical block version {} ({from})", tactical.ver);
    }
    if tactical.ver >= tac::TAC_VER_TURN {
        let from = match (args.tactical_calc_cap, trained.cap) {
            (Some(n), Some(t)) if n != t as u64 => format!("--tactical-calc-cap; the model names {t}"),
            (_, Some(_)) => "the model's".into(),
            (Some(_), None) => "--tactical-calc-cap; the model does not say".into(),
            (None, None) => "the default; the model does not say".into(),
        };
        eprintln!("run_eval: turn search cap {} ({from})", tactical.turn_cap());
    }
    if let Some(ver) = args.obs_format {
        for m in &mut models {
            m.ask_obs_format(ver).unwrap_or_else(|e| {
                eprintln!("run_eval: --obs-format {ver}: {e}");
                std::process::exit(2)
            });
        }
    }
    let format = models[0].obs_format();
    if format.ver != FORMAT_VERSION {
        let from = if format.stated { "the model's" } else { "--obs-format; the model does not say" };
        eprintln!("run_eval: observation format {} ({from})", format.ver);
    }
    // A restarted shard resumes: the seeds its output already holds are done.
    let done: std::collections::BTreeSet<String> = args
        .out
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| {
            t.lines()
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .filter_map(|v| v["seed"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let mut out: Box<dyn std::io::Write + Send> = match &args.out {
        Some(p) => Box::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .expect("output file"),
        ),
        None => Box::new(std::io::stdout()),
    };
    // A line cut off by a killed process ends here, not inside the next record.
    if let Some(p) = &args.out {
        if std::fs::read(p).is_ok_and(|b| b.last().is_some_and(|&c| c != b'\n')) {
            writeln!(out).expect("write");
        }
    }
    let end = (args.start + args.count).min(seeds.len());
    let todo: Vec<(usize, &str)> = seeds
        .iter()
        .enumerate()
        .take(end)
        .skip(args.start)
        .filter(|(idx, seed)| idx % args.shard.1 == args.shard.0 && !done.contains(*seed))
        .map(|(idx, seed)| (idx, seed.as_str()))
        .collect();
    if args.concurrent > 1 {
        play_concurrent(&todo, &args, models, net.as_ref(), out);
        return;
    }
    let model = &models[0];
    let mut carry = first_latches(model);
    for (idx, seed) in todo {
        let rec = run_record(seed, idx, &args, model, net.as_ref(), &mut carry);
        write_record(&mut out, idx, seed, &rec, &args);
    }
}

/// The encoder latches of a fresh process, set for `model`: its observation
/// format, and the tactical block if it takes one. Every run's host, and so
/// every search world copied from it, encodes with them.
fn first_latches(model: &Model) -> ObsState {
    let mut carry = ObsState::default();
    carry.set_format(model.obs_format().ver);
    model.tactical().arm(&mut carry);
    carry
}

/// One run's record: [`play_run`]'s, or a panic's, with the settings it was
/// played under.
fn run_record(
    seed: &str,
    idx: usize,
    args: &Args,
    model: &Model,
    net: Option<&Net>,
    carry: &mut ObsState,
) -> Value {
    let mut rec = std::panic::catch_unwind(AssertUnwindSafe(|| {
        play_run(seed, idx, args, model, net, carry)
    }))
    .unwrap_or_else(|p| {
        let why = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        json!({"seed": seed, "idx": idx, "win": 0, "stuck": 1,
                   "err": format!("panic: {}", why.chars().take(200).collect::<String>())})
    });
    rec["ad_top_k"] = json!(args.net_cfg.ad_top_k);
    // The model read the tactical block, in this version.
    if model.tactical_calc() {
        rec["tactical_calc"] = json!(model.tactical().ver);
    }
    if model.tactical().ver >= tac::TAC_VER_TURN {
        rec["tactical_calc_cap"] = json!(model.tactical().turn_cap());
    }
    // A format after 27 is recorded; format 27 rows are unchanged.
    if model.obs_format().ver != FORMAT_VERSION {
        rec["obs_format"] = json!(model.obs_format().ver);
    }
    // A build after the baselines' is recorded; v0.114.0 rows are unchanged.
    if args.game_version != GameVersion::V0_114_0 {
        rec["game_version"] = json!(args.game_version.as_str());
    }
    // Whose run it was, if not the Fool's; the Fool's rows are unchanged.
    if args.character != CharacterId::Fool {
        rec["character"] = json!(character_key(args.character));
    }
    // A non-default mode is recorded with the vocabulary keys the encoder has missed
    // so far in this process (header 14 counts them); standard rows are unchanged.
    if !args.game_mode.is_default() {
        rec["game_mode"] = json!(args.game_mode.as_str());
        rec["vocab_missing"] = json!(fool_alphadefect_adapter::obs::vocab::missing_keys());
    }
    if let Some(path) = &args.fight_net {
        let cfg = &args.net_cfg;
        rec["fight_net"] = json!({
            "path": path, "front": format!("{:?}", cfg.front).to_lowercase(),
            "margin": cfg.margin, "lcb_beta": cfg.lcb_beta, "hp_weight": cfg.hp_weight,
            "boundary": if cfg.boundary.is_some() { "act3-boss2" } else { "legacy" },
            "rooms": args.rooms.name()
        });
    }
    rec
}

fn write_record(out: &mut dyn std::io::Write, idx: usize, seed: &str, rec: &Value, args: &Args) {
    writeln!(out, "{rec}").expect("write");
    out.flush().expect("flush");
    if args.verbose {
        eprintln!(
            "{idx} {seed}: win {} floor {} {}s searches {} changed {} err {}",
            rec["win"], rec["floor"], rec["s"], rec["searches"], rec["changed"], rec["err"]
        );
    }
}

/// `--concurrent`: the runs of `todo`, one thread per model, each thread
/// taking the next run when it finishes one. The models share a connection
/// or a compiled model ([`Model::open_shared`]); a thread with no run left drops its model, so
/// the others' calls no longer wait for it.
///
/// Every run starts from the latches of a fresh process. The ones a run
/// inherits in the one-run loop count won combats for frame header 12, which
/// the model does not read; here they would depend on the threads' timing.
fn play_concurrent(
    todo: &[(usize, &str)],
    args: &Args,
    mut models: Vec<Model>,
    net: Option<&Net>,
    out: Box<dyn std::io::Write + Send>,
) {
    models.truncate(todo.len().max(1));
    let next = AtomicUsize::new(0);
    let out = Mutex::new(out);
    let trips = Mutex::new((0u64, 0u64));
    std::thread::scope(|s| {
        for model in models {
            let (next, out, trips) = (&next, &out, &trips);
            std::thread::Builder::new()
                .name("run".into())
                // The main thread's usual 8 MB, with room to spare.
                .stack_size(16 << 20)
                .spawn_scoped(s, move || {
                    // The table build is set per thread.
                    let _scope = sts2_e2e::build::Scope::enter(args.game_version);
                    loop {
                        let Some(&(idx, seed)) = todo.get(next.fetch_add(1, Ordering::Relaxed))
                        else {
                            break;
                        };
                        let mut carry = first_latches(&model);
                        let rec = run_record(seed, idx, args, &model, net, &mut carry);
                        let mut out = out.lock().expect("a worker failed to write");
                        write_record(&mut *out, idx, seed, &rec, args);
                    }
                    if let Some(t) = model.shared_trips() {
                        let mut trips = trips.lock().expect("a worker panicked");
                        *trips = (*trips).max(t);
                    }
                })
                .expect("a worker thread");
        }
    });
    let (trips, frames) = trips.into_inner().expect("a worker panicked");
    eprintln!(
        "run_eval: {} runs, {} at a time: {frames} frames in {trips} round trips ({:.2} per trip)",
        todo.len(),
        args.concurrent,
        frames as f64 / trips.max(1) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(flags: &str) -> Args {
        let line = format!("--seeds s.json {flags}");
        parse_from(line.split_whitespace().map(str::to_string).collect())
    }

    /// T5: without `--ooc-search` there is no out-of-combat search (and no
    /// `ooc_search` in the record); with it, the arms' flags.
    #[test]
    fn t5_ooc_flags() {
        assert!(parse("").ooc.is_none());
        assert!(parse("--ad --rooms boss").ooc.is_none());
        let p = parse("--ooc-search").ooc.expect("on");
        assert_eq!(p.reseed, ooc_search::Reseed::Public);
        assert!(!p.compat && !p.no_event && !p.one_step);
        assert!(!p.halving && !p.dedup_cands);
        assert_eq!((p.stage1_worlds, p.early_z, p.stage1()), (0, 1.5, 2));
        assert_eq!((p.tau, p.k, p.worlds, p.floors), (0.82, 3, 4, 3));
        assert_eq!((p.lam, p.cvar, p.min_z), (0.06, 0.0, 0.0));
        let d = parse("--ooc-compat --ooc-search --ooc-reseed legacy").ooc.expect("on");
        assert!(d.compat && d.reseed == ooc_search::Reseed::Legacy);
        let all = parse(
            "--ooc-search --ooc-tau 0.5 --ooc-k 4 --ooc-worlds 8 --ooc-floors 2 --ooc-lam 0.1 \
             --ooc-cvar 0.5 --ooc-min-z 2 --ooc-one-step --ooc-no-event -v",
        );
        assert!(all.verbose);
        let c = all.ooc.expect("on");
        assert_eq!((c.tau, c.k, c.worlds, c.floors), (0.5, 4, 8, 2));
        assert_eq!((c.lam, c.cvar, c.min_z), (0.1, 0.5, 2.0));
        assert!(c.one_step && c.no_event);
        let saving = parse(
            "--ooc-halving --ooc-search --ooc-worlds 8 --ooc-stage1-worlds 3 --ooc-early-z 2 \
             --ooc-dedup-cands -v",
        );
        assert!(saving.verbose);
        let c = saving.ooc.expect("on");
        assert!(c.halving && c.dedup_cands);
        assert_eq!((c.stage1_worlds, c.early_z, c.stage1()), (3, 2.0, 3));
    }

    /// The merge of `--game-mode` and `--ooc-search`: each flag keeps its own
    /// default, and both can be on.
    #[test]
    fn game_mode_and_ooc_flags_together() {
        let p = parse("");
        assert!(p.game_mode == GameMode::Standard && p.ooc.is_none());
        let p = parse("--dread --ooc-search --ooc-worlds 8");
        assert!(p.game_mode == GameMode::Dread);
        assert_eq!(p.ooc.expect("on").worlds, 8);
        let p = parse("--ooc-search --game-mode standard");
        assert!(p.game_mode == GameMode::Standard && p.ooc.is_some());
        assert!(parse("--game-mode dread").ooc.is_none());
    }

    #[test]
    fn the_tactical_version_is_the_models_unless_asked() {
        assert_eq!(parse("--dread").tactical_calc, None);
        let p = parse("--tactical-calc 3 --tactical-calc-cap 256");
        assert_eq!((p.tactical_calc, p.tactical_calc_cap), (Some(3), Some(256)));
        for ver in [1, 2, 3] {
            let p = parse(&format!("--tactical-calc {ver} --dread --character silent"));
            assert_eq!(p.tactical_calc_cap, None);
            assert_eq!(p.tactical_calc, Some(ver));
            assert!(p.game_mode == GameMode::Dread && p.character == CharacterId::Silent);
        }
    }

    #[test]
    fn the_observation_format_is_the_models_unless_asked() {
        use sts2_alphadefect::model::ObsFormat;
        assert_eq!(parse("--dread").obs_format, None);
        for ver in [27, 28] {
            let p = parse(&format!("--obs-format {ver} --character ironclad --tactical-calc 2"));
            assert_eq!(p.obs_format, Some(ver));
            assert!(p.tactical_calc == Some(2) && p.character == CharacterId::Ironclad);
        }
        // What `main` asks of the models: a manifest's format is held to.
        let stated = ObsFormat::stated(28).unwrap();
        assert_eq!(stated.asked(28), Ok(stated));
        assert_eq!(
            stated.asked(27),
            Err("observation format 27 for a model of format 28".into())
        );
        let unstated = ObsFormat::default();
        assert_eq!((unstated.ver, unstated.stated), (27, false));
        assert_eq!(unstated.asked(28).map(|f| f.ver), Ok(28));
    }

    /// With format 28 on the run's latches every frame is of format 28, in a
    /// fight and out of one, its fights have combat-stat record 3, and so do
    /// those of the next run and of the search worlds; format 27 has neither.
    #[test]
    fn format_28_runs_and_their_ad_worlds_carry_it() {
        use fool_alphadefect_adapter::obs::{Frame, Tok, TOK_FEATS, TOK_INTS};
        use sts2_alphadefect::ad_search::Worlds as _;
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_115_0);
        sts2_core::event_log::arm_new_combats(true);
        let cfg = RunConfig {
            seed: "FORMATRUNS".into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let record_3 = |f: &Frame| {
            f.ti.chunks(TOK_INTS)
                .zip(f.tf.chunks(TOK_FEATS))
                .any(|(t, x)| t[0] == Tok::CombatStat as i32 && x[0] == 3.0)
        };
        let cases = [CharacterId::Fool, CharacterId::Silent, CharacterId::Ironclad];
        for (who, format) in cases.into_iter().flat_map(|c| [27, 28].map(|f| (c, f))) {
            let mut carry = ObsState::default();
            carry.set_format(format);
            for _run in 0..2 {
                let (mut host, mut rm) =
                    Host::new_run_as(carry.clone(), &cfg, GameMode::Standard, who).expect("a run");
                let mut stepped = false;
                let mut out_of_fight = 0;
                for _ in 0..200 {
                    let f = host.observe(&mut rm, stepped).expect("a frame").frame;
                    assert_eq!(f.header[0], format, "{who:?}");
                    if rm.phase() == Phase::Combat {
                        assert_eq!(record_3(&f), format == 28, "{who:?} {format}");
                        break;
                    }
                    out_of_fight += 1;
                    host.step(&mut rm, 0).expect("a step");
                    stepped = true;
                }
                assert!(out_of_fight > 0 && rm.phase() == Phase::Combat);
                let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(&rm, &host);
                let w = ws.start(1, 0).expect("a world");
                let f = ws.frame(&w);
                assert_eq!(f.header[0], format, "a world's {who:?}");
                assert_eq!(record_3(f), format == 28, "a world's {who:?} {format}");
                carry = host.obs_state().clone();
            }
        }
    }

    #[test]
    fn telemetry_is_off_unless_asked() {
        assert!(!parse("--ad --dread").telemetry);
        let p = parse("--telemetry --dread --ad");
        assert!(p.telemetry && p.ad && p.game_mode == GameMode::Dread);
    }

    #[test]
    fn the_character_is_the_fool_unless_asked() {
        assert_eq!(parse("--ad --dread").character, CharacterId::Fool);
        for (name, want) in [
            ("fool", CharacterId::Fool),
            ("FOOL", CharacterId::Fool),
            ("silent", CharacterId::Silent),
            ("Silent", CharacterId::Silent),
            ("regent", CharacterId::Regent),
            ("REGENT", CharacterId::Regent),
            ("necrobinder", CharacterId::Necrobinder),
            ("NecroBinder", CharacterId::Necrobinder),
            ("defect", CharacterId::Defect),
            ("Defect", CharacterId::Defect),
            ("ironclad", CharacterId::Ironclad),
            ("Ironclad", CharacterId::Ironclad),
        ] {
            let p = parse(&format!("--character {name} --dread --telemetry"));
            assert_eq!(p.character, want, "{name}");
            assert!(p.telemetry && p.game_mode == GameMode::Dread);
            assert!(character_key(p.character).eq_ignore_ascii_case(name));
        }
        for name in ["iron_clad", "osty", ""] {
            assert!(character(name).is_none(), "{name}");
        }
    }

    /// The AD search's worlds are copies of the run: a Dread run's worlds are
    /// Dread, with the fight's dominion.
    #[test]
    fn ad_worlds_of_a_dread_run_are_dread() {
        use sts2_alphadefect::ad_search::Worlds as _;
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_core::event_log::arm_new_combats(true);
        let cfg = RunConfig {
            seed: "DREADWORLDS".into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let (mut host, mut rm) =
            Host::new_run_after_mode(Default::default(), &cfg, GameMode::Dread).expect("a run");
        let mut stepped = false;
        for _ in 0..200 {
            host.observe(&mut rm, stepped).expect("a frame");
            if rm.phase() == Phase::Combat {
                break;
            }
            host.step(&mut rm, 0).expect("a step");
            stepped = true;
        }
        let dominion = rm.combat.as_ref().expect("a fight").dominion;
        assert!(dominion.is_some());
        let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(&rm, &host);
        for seed in [1, 2] {
            let w = ws.start(seed, 0).expect("a world");
            let (_, world) = ws.host_rm(&w);
            assert!(world.run_state.game_mode.is_dread());
            assert_eq!(world.combat.as_ref().expect("a fight").dominion, dominion);
        }
    }

    /// With the tactical switch on the run's latches, every observed frame
    /// carries the block, in a fight and out of one, and so do the frames of
    /// the search worlds copied from the host, in the same version. Every
    /// character.
    #[test]
    fn tactical_runs_and_their_ad_worlds_carry_the_block() {
        use sts2_alphadefect::ad_search::Worlds as _;
        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_core::event_log::arm_new_combats(true);
        let cfg = RunConfig {
            seed: "TACWORLDS".into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let whole = |f: &fool_alphadefect_adapter::obs::Frame, ver: u32| {
            f.xg.len() == tac::GLOB && f.xc.len() == f.num_cands() * tac::cand_width(ver)
        };
        let cases = [
            CharacterId::Fool,
            CharacterId::Silent,
            CharacterId::Regent,
            CharacterId::Necrobinder,
            CharacterId::Defect,
            CharacterId::Ironclad,
        ];
        let modes = [GameMode::Dread, GameMode::Standard];
        let arms = modes.into_iter().flat_map(|m| [0, 1, 2, 3].map(|v| (m, v)));
        for (who, (mode, ver)) in cases.into_iter().flat_map(|c| arms.clone().map(move |a| (c, a))) {
            let on = ver != 0;
            let mut carry = ObsState::default();
            carry.set_tactical(ver);
            carry.set_turn_cap(64);
            let (mut host, mut rm) = Host::new_run_as(carry, &cfg, mode, who).expect("a run");
            assert_eq!(rm.run_state.character_id, who);
            let mut stepped = false;
            let mut out_of_fight = 0;
            for _ in 0..200 {
                let f = host.observe(&mut rm, stepped).expect("a frame");
                if on {
                    assert!(whole(&f.frame, ver), "a frame without the block");
                } else {
                    assert!(f.frame.xg.is_empty() && f.frame.xc.is_empty());
                }
                if rm.phase() == Phase::Combat {
                    break;
                }
                out_of_fight += 1;
                host.step(&mut rm, 0).expect("a step");
                stepped = true;
            }
            assert!(out_of_fight > 0 && rm.phase() == Phase::Combat);
            assert_eq!((host.obs_state().tactical_ver(), host.obs_state().turn_cap()), (ver, 64));
            // A fight whose dominion is gone, as a boss's: version 1 does not tell
            // it from a Standard one.
            rm.combat.as_mut().expect("a fight").dominion = None;
            let bare = host.observe(&mut rm, true).expect("a frame").frame;
            let dom_id = if mode.is_dread() && ver >= 2 { 13.0 } else { 0.0 };
            if on {
                assert_eq!(bare.xg[tac::g::DOM_ID], dom_id, "{who:?} {mode:?} {ver}");
            }
            let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(&rm, &host);
            let mut w = ws.start(1, 0).expect("a world");
            for _ in 0..6 {
                let (_, world) = ws.host_rm(&w);
                assert_eq!(world.run_state.character_id, who);
                let f = ws.frame(&w);
                if on {
                    assert!(whole(f, ver), "a search frame without the block");
                    if f.header[sts2_alphadefect::ad_search::hdr::DONE] == 0 {
                        // A card selection's block is the dominion alone.
                        let turn = f.header[sts2_alphadefect::ad_search::hdr::DECISION] == 1;
                        assert!(!turn || f.xg.iter().any(|&x| x != 0.0));
                        assert_eq!(f.xg[tac::g::DOM_ID], dom_id, "a world's {who:?} {mode:?}");
                    }
                } else {
                    assert!(f.xg.is_empty() && f.xc.is_empty());
                }
                if f.header[sts2_alphadefect::ad_search::hdr::DONE] != 0 {
                    break;
                }
                ws.step(&mut w, 0).expect("a world step");
            }
        }
    }

    /// Equal priors, a value that depends on the frame.
    struct Flat;

    impl sts2_alphadefect::ad_search::Eval for Flat {
        fn eval(
            &self,
            frames: &[&fool_alphadefect_adapter::obs::Frame],
        ) -> Result<Vec<(Vec<f64>, f64)>, String> {
            Ok(frames
                .iter()
                .map(|f| {
                    let n = f.num_cands();
                    let bytes: Vec<u8> = f.header.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let v = f64::from(sts2_alphadefect::ad_search::crc32(&bytes) % 1000) / 1000.0;
                    (vec![1.0 / n as f64; n], v)
                })
                .collect())
        }
    }

    /// `--dump-ad-trace`: a searched root is one line that the analysis script
    /// reads, the search is the untraced one, and no file means no line.
    #[test]
    fn ad_trace_lines_match_the_search_and_the_script_reads_them() {
        use sts2_alphadefect::ad_search::{self, FightCtx};
        assert!(parse("--ad").dump_ad_trace.is_none());
        assert!(parse("--ad --dump-ad-trace t.jsonl")
            .dump_ad_trace
            .is_some());

        let _scope = sts2_e2e::build::Scope::enter(GameVersion::V0_114_0);
        sts2_core::event_log::arm_new_combats(true);
        let cfg = RunConfig {
            seed: "W1_0".into(),
            ascension: 10,
            stall_turns: 20,
            loop_cut: true,
            route_summary: true,
        };
        let (mut host, mut rm) =
            Host::new_run_after_mode(Default::default(), &cfg, GameMode::Standard).expect("a run");
        let mut stepped = false;
        let frame = loop {
            let f = host.observe(&mut rm, stepped).expect("a frame");
            if rm.phase() == Phase::Combat && first_index(&frame_keys(&f.frame)).len() > 1 {
                break f.frame;
            }
            host.step(&mut rm, 0).expect("a step");
            stepped = true;
        };
        let p = vec![1.0 / frame.num_cands() as f64; frame.num_cands()];
        let ad = ad_search::Cfg::default();
        let path = std::env::temp_dir().join(format!("ad_trace_{}.jsonl", std::process::id()));
        std::fs::write(&path, "{\"cut").expect("a cut line");
        let sink = ad_trace::Sink::open(&path).expect("sink");
        let run = |sink: Option<&ad_trace::Sink>| {
            let mut ws = sts2_alphadefect::ad_world::EngineWorlds::new(&rm, &host);
            let at = || ad_trace::Root {
                seed: "W1_0",
                step: 3,
                floor: 48,
                act: 2,
                room_type: "Boss",
                hp: 40,
                max_hp: 75,
                n_potions: 1,
            };
            let ctx = FightCtx::default();
            ad_trace::traced_search(sink, at, &mut ws, &Flat, &frame, &p, 7, ctx, &ad)
                .expect("search")
        };
        let plain = run(None);
        let traced = run(Some(&sink));
        assert_eq!(
            (plain.best, &plain.q, plain.sims),
            (traced.best, &traced.q, traced.sims)
        );

        let text = std::fs::read_to_string(&path).expect("trace");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "the cut line and one root");
        let rec: Value = serde_json::from_str(lines[1]).expect("json");
        assert_eq!(rec["chosen_idx"], json!(traced.best));
        assert_eq!(
            rec["changed"],
            json!(rec["chosen_idx"] != rec["greedy_idx"])
        );
        let cands = rec["candidates"].as_array().expect("candidates");
        assert!(cands.len() > 1);
        assert!(cands.iter().any(|c| c["action_idx"] == rec["greedy_idx"]));
        for &(i, q, n) in &traced.q {
            let c = cands
                .iter()
                .find(|c| c["action_idx"] == json!(i))
                .expect("visited");
            let values = c["values"].as_array().expect("values");
            assert_eq!(values.len(), n as usize);
            assert_eq!(c["seeds"].as_array().map(Vec::len), Some(values.len()));
            let mean = values.iter().filter_map(Value::as_f64).sum::<f64>() / f64::from(n);
            assert!((mean - q).abs() < 1e-6);
        }

        let script = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/scripts/analyze_ad_trace_gate0.py"
        );
        let analyze = || {
            let got = std::process::Command::new("python3")
                .args(["-I", script, "--json"])
                .arg(&path)
                .output()
                .expect("python3");
            assert!(
                got.status.success(),
                "{}",
                String::from_utf8_lossy(&got.stderr)
            );
            serde_json::from_slice::<Value>(&got.stdout).expect("report")
        };
        let report = analyze();
        assert_eq!(report["roots"], json!(1));
        assert_eq!(report["bad_lines"], json!(1));
        assert_eq!(report["gate0_2"]["f48_roots"], json!(1));

        // A root with known numbers: d = 0.045, se = 0.0029, both halves.
        let root = json!({
            "seed": "A", "step": 1, "floor": 48, "greedy_idx": 0, "chosen_idx": 1,
            "changed": true, "lam": 0.06, "min_visits": 4,
            "candidates": [
                {"action_idx": 0, "prior": 0.5, "seeds": [0, 1, 2, 3], "values": [0.1, 0.1, 0.1, 0.1]},
                {"action_idx": 1, "prior": 0.5, "seeds": [0, 1, 2, 3], "values": [0.14, 0.15, 0.14, 0.15]},
            ],
        });
        std::fs::write(&path, format!("{root}\n{root}\n")).expect("a trace");
        let report = analyze();
        std::fs::remove_file(&path).ok();
        assert_eq!(report["roots"], json!(1), "a repeated root counts once");
        let one = &report["gate0_1"];
        assert_eq!(one["share_t_lt_1"], json!(0.0));
        assert_eq!(one["buckets"]["t>=2"]["n"], json!(2));
        let gain = one["buckets"]["t>=2"]["mean"].as_f64().expect("a gain");
        assert!((gain - 0.045).abs() < 1e-9);
        assert_eq!(report["gate0_2"]["small_d_t_ge_3_roots"], json!(1));
    }

    #[test]
    fn concurrent_is_one_unless_asked() {
        assert_eq!(parse("--infer remote:s.sock").concurrent, 1);
        let p = parse("--concurrent 8 --infer remote:s.sock --ad");
        assert!(p.concurrent == 8 && p.batches());
        let p = parse("--concurrent 4 --infer aoti:model:1");
        assert!(p.concurrent == 4 && p.batches() && p.infer == "aoti:model:1");
        assert!(!parse("").batches());
    }

    #[test]
    fn f48_amplification_flags() {
        let p = parse("--ad");
        assert_eq!(
            (p.ad_f48_worlds, p.ad_f48_z, p.ad_f48_skip_z),
            (0, 3.0, 0.0)
        );
        assert_eq!(p.ad_f48_mode, F48AmpMode::PairedT);
        let p =
            parse("--ad --ad-f48-worlds 48 --ad-f48-z 2.5 --ad-f48-mode union --ad-f48-skip-z 2");
        assert_eq!(
            (p.ad_f48_worlds, p.ad_f48_z, p.ad_f48_skip_z),
            (48, 2.5, 2.0)
        );
        assert_eq!(p.ad_f48_mode, F48AmpMode::Union);
        let p = parse("--ad --ad-f48-mode paired-t --ad-f48-worlds 64 -v");
        assert_eq!((p.ad_f48_worlds, p.ad_f48_mode), (64, F48AmpMode::PairedT));
        assert!(p.verbose);
    }

    /// The record's `ad` object sums the amplification fields.
    #[test]
    fn f48_amplification_is_summed_in_the_record() {
        let mut ad = AdStats::default();
        let mut o = sts2_alphadefect::ad_search::Out::default();
        ad.note(&o);
        o.f48_amp_applied = true;
        o.f48_amp_extra_sims = 72;
        ad.note(&o);
        o.f48_amp_changed_vs_std = true;
        ad.note(&o);
        let v = ad.to_value();
        assert_eq!(v["searches"], json!(3));
        assert_eq!(v["f48_amp_roots"], json!(2));
        assert_eq!(v["f48_amp_extra_sims"], json!(144));
        assert_eq!(v["f48_amp_changed_vs_std"], json!(1));
    }

    #[test]
    fn boss_budgets_fall_back_one_level() {
        let a = parse("--ad --ad-sims 32 --ad-k 4 --ad-boss-sims 64 --ad-hard-boss-k 6");
        assert_eq!(boss_budget(&a, false), (64, 4));
        assert_eq!(boss_budget(&a, true), (64, 6));
        assert_eq!(boss_budget(&parse("--ad"), true), (32, 4));
        assert!(hard_boss(2, None) && hard_boss(0, Some("VANTOM_BOSS")));
        assert!(!hard_boss(0, Some("OTHER_BOSS")));
    }
}
