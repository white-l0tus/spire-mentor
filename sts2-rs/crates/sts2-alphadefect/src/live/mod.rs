//! The Direct Frame Bridge's Rust side (design
//! `fable_simadvisor_direct_frame_design_20261207.md` §4, Wave 1): a
//! request that carries the kit's frame (`frame`, protocol v6) is answered
//! from that frame, in candidate numbers.
//!
//! ```text
//! wire ─▶ contract (C-IN) ─▶ instinct (track A: the kit's frame through the model)
//!                               │
//!                               ├─ sync    board -> EntityMap (UIDs), handles -> keys
//!                               ├─ tactics track B: the rebuild's rules and search,
//!                               │          only through the gate (G-B1), track A's prior
//!                               ├─ contract (C-OUT) ─▶ Checked
//!                               └─ annotate (display only, out of a fight) ─▶ reply (v6 advice)
//! ```
//!
//! Track A answers every frame: a fight turn, a card select in a fight, and
//! every screen out of one (map, card reward, rest, event, shop, treasure,
//! rewards, bundle, the Crystal Sphere), in the frame's candidate numbers.
//! Track B may only improve a fight turn's move; on any other decision it is
//! skipped with the kind as the reason, and any failure of it (an unknown
//! id, a board without UIDs, candidates that do not pair) skips it and track
//! A's move goes out as it was. The annotation lane adds the old screen
//! path's values ahead and route preview after the answer is checked, only
//! through its own gate, and can never change it. A request without `frame`
//! never reaches this module.

pub mod annotate;
pub mod contract;
pub mod frame_codec;
pub mod gate;
pub mod instinct;
pub mod reply;
pub mod sync;
pub mod tactics;
pub mod wire;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Map, Value};

use self::contract::{Admitted, Checked, Encoder, OutCtx, Startup, Violation, KIND_COMBAT};
use self::instinct::{Infer, TrackA};
use self::reply::BPart;
use self::sync::{ActionKey, EntityMap};
use self::tactics::{Root, Runner, TrackB};
use self::wire::{FrameReq, Manifest};
use crate::clear_floor::clear_floor_of_board;
use crate::surv_calib::SurvCalibrator;

/// The frame lane for one model.
#[derive(Debug)]
pub struct Lane {
    start: Startup,
    /// Header 14 of the last admitted frame (`C-IN-6`).
    last_missing: Mutex<Option<i32>>,
    /// The model's survival calibration ([`crate::surv_calib`]).
    calib: Option<Arc<SurvCalibrator>>,
}

/// The records track B's answer carries over (positions stripped).
const B_RECORDS: [&str; 5] = ["dominance", "reordered", "rules", "search", "draw_first"];

impl Lane {
    /// The lane for the model `manifest` describes, after the startup
    /// three-way check against the codec and the linked encoder.
    ///
    /// # Errors
    ///
    /// The lane cannot serve this model ([`contract::startup`]).
    pub fn new(manifest: Manifest) -> Result<Self, Vec<Violation>> {
        Ok(Self {
            start: contract::startup(manifest, &Encoder::linked())?,
            last_missing: Mutex::new(None),
            calib: None,
        })
    }

    /// Calibrate the run's numbers in every answer's estimate with `calib`.
    #[must_use]
    pub fn with_calibrator(mut self, calib: Option<Arc<SurvCalibrator>>) -> Self {
        self.calib = calib;
        self
    }

    /// The lane for the ONNX at `onnx`, from the manifest beside it.
    ///
    /// # Errors
    ///
    /// No manifest, or one the lane cannot serve.
    pub fn open(onnx: &Path) -> Result<Self, String> {
        let (m, _) = Manifest::beside(onnx)?;
        Self::new(m).map_err(|vs| {
            vs.iter().map(|v| format!("{}: {}", v.id, v.why)).collect::<Vec<_>>().join("; ")
        })
    }

    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.start.manifest
    }

    /// Whether this model's track B may run at all.
    ///
    /// # Errors
    ///
    /// Why it may not ([`contract::startup`]).
    pub fn track_b(&self) -> Result<(), &[Violation]> {
        self.start.track_b.as_ref().map(|()| ()).map_err(Vec::as_slice)
    }

    /// `C-IN` on a request's frame.
    ///
    /// # Errors
    ///
    /// The frame is refused: the request goes the old way.
    pub fn admit(&self, req: &FrameReq) -> Result<Admitted, Vec<Violation>> {
        let mut last = self.last_missing.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let got = contract::check_in(req, self.manifest(), *last)?;
        *last = Some(got.frame.header[frame_codec::H_VOCAB_MISSING]);
        Ok(got)
    }

    /// Forget the run's vocabulary count (a new run).
    pub fn reset(&self) {
        *self.last_missing.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Answer an admitted frame: track A always, track B through `runner`
    /// on a fight turn. `board` is the request (its board fields name the
    /// UIDs track B and the plan need). `note_tag` heads the advice note.
    ///
    /// # Errors
    ///
    /// Track A could not read the frame (the model failed): the request
    /// goes the old way.
    pub fn answer(
        &self,
        infer: &dyn Infer,
        board: &Value,
        req: &FrameReq,
        adm: Admitted,
        runner: Option<&mut dyn Runner>,
        note_tag: &str,
    ) -> Result<Value, String> {
        self.answer_checked(infer, board, req, adm, runner, note_tag).map(reply::send)
    }

    /// [`Self::answer`] before it leaves: the checked answer, which the
    /// annotation lane may still add display fields to
    /// ([`annotate::attach`]) before [`reply::send`].
    ///
    /// # Errors
    ///
    /// As [`Self::answer`].
    pub fn answer_checked(
        &self,
        infer: &dyn Infer,
        board: &Value,
        req: &FrameReq,
        adm: Admitted,
        runner: Option<&mut dyn Runner>,
        note_tag: &str,
    ) -> Result<Checked, String> {
        let t0 = Instant::now();
        let a = instinct::read(infer, &adm.frame, &req.exclude)?;
        // Only a fight turn names its objects by UIDs (track B, the plan).
        let map = if req.kind == KIND_COMBAT {
            EntityMap::of_board(board)
        } else {
            Err(sync::SyncError::NotAFight)
        };
        let keys: Vec<ActionKey> = match &map {
            Ok(m) => req.handles.iter().map(|h| m.key_of_handle(h)).collect(),
            Err(_) => Vec::new(),
        };
        let b = self.track_b_part(&adm, &a, &map, &keys, req, board, runner);
        let fight = contract::in_fight(&adm.frame);
        let mut estimate = instinct::estimate(&a.out, req.kind, fight, Some(board));
        if let Some(c) = &self.calib {
            let floor = adm.frame.header[frame_codec::H_FLOOR];
            let clear_floor = clear_floor_of_board(board);
            c.apply(
                &mut estimate,
                &a.out,
                Some(board),
                fight,
                floor,
                clear_floor,
            );
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let draft = reply::draft(&self.manifest().model, note_tag, req, &a, estimate, &b, ms);
        let mut ctx = OutCtx {
            n_cand: adm.frame.num_cands(),
            logits: a.out.logits.clone(),
            b_changed: b.best.is_some_and(|c| c != a.best),
            b_unique: b.best.is_some(),
            a_best: Some(a.best),
            ..OutCtx::default()
        };
        if let Ok(m) = &map {
            ctx.cards = m.hand.iter().copied().collect();
            ctx.targets = m.enemies.iter().copied().collect();
            ctx.slots = m.potions.iter().copied().collect();
        }
        let mut carried = adm.no_track_b.clone();
        carried.extend(adm.notes.iter().filter(|v| v.id == "C-IN-6").cloned());
        let notes: Vec<Violation> = adm.notes.iter().filter(|v| v.id != "C-IN-6").cloned().collect();
        Ok(contract::check_out(draft, &ctx, carried, &notes))
    }

    #[allow(clippy::too_many_arguments)]
    fn track_b_part(
        &self,
        adm: &Admitted,
        a: &TrackA,
        map: &Result<EntityMap, sync::SyncError>,
        keys: &[ActionKey],
        req: &FrameReq,
        board: &Value,
        runner: Option<&mut dyn Runner>,
    ) -> BPart {
        let off = |why: String| BPart { status: "off", why: Some(why), ..BPart::default() };
        let skipped = |why: String, gate: Value| BPart { status: "skipped", why: Some(why), gate, ..BPart::default() };
        if req.kind != KIND_COMBAT {
            // Track B runs on fight turns only (design §4.4.1): a choice in a
            // fight and every screen out of one are track A's alone.
            let place = if contract::in_fight(&adm.frame) { "in a fight" } else { "out of a fight" };
            return skipped(
                format!("track A only: a {} decision {place}", contract::kind_name(req.kind)),
                Value::Null,
            );
        }
        if let Err(vs) = self.track_b() {
            return off(vs.first().map_or_else(String::new, |v| v.why.clone()));
        }
        if !req.exclude.is_empty() {
            return off("a re-ask after a refused move".into());
        }
        let Some(runner) = runner else {
            return off("no track B here".into());
        };
        if let Some(v) = adm.no_track_b.first() {
            return skipped(format!("{}: {}", v.id, v.why), Value::Null);
        }
        let map = match map {
            Ok(m) => m,
            Err(e) => return skipped(e.to_string(), Value::Null),
        };
        let root = Root { frame: &adm.frame, handles: &req.handles, keys, map, track_a: a };
        let t0 = Instant::now();
        let line = match runner.run(&root, board, false) {
            TrackB::Off(why) => return off(why),
            TrackB::Skipped { why, gate } => return skipped(why, gate),
            TrackB::Ran(line) => line,
        };
        let key = match map.key_of_move(&line.best) {
            Ok(k) => k,
            Err(e) => return skipped(format!("unkeyed_best: {e}"), line.gate),
        };
        let Some(best) = tactics::cand_of(keys, &key) else {
            return skipped(format!("best_not_a_handle: {}", key.to_value()), line.gate);
        };
        let mut gate = line.gate.clone();
        // I-HID: a rule that moved the pick must give the same move with the
        // draw pile in another order.
        if line.by_rule && best != a.best {
            let seed = position_seed(&adm.frame);
            let twin = runner.run(&root, &tactics::twin_board(board, seed), true);
            let same = match &twin {
                TrackB::Ran(t) => map.key_of_move(&t.best).ok() == Some(key),
                _ => false,
            };
            gate["i_hid"] = json!(if same { "same" } else { "differs" });
            if !same {
                return skipped("I-HID: the rule's move depends on the draw pile's order".into(), gate);
            }
        }
        let mut rest = Vec::new();
        for s in line.plan.iter().skip(1) {
            match map.plan_step(s) {
                Some(v) => rest.push(v),
                None => break,
            }
        }
        let mut records = Map::new();
        for k in B_RECORDS {
            if let Some(v) = line.records.get(k).filter(|v| !v.is_null()) {
                let mut v = v.clone();
                contract::strip_positions(&mut v);
                records.insert(k.into(), v);
            }
        }
        let mut timing = line.timing.clone();
        if timing.is_object() {
            timing["total"] = json!((t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0);
        }
        BPart {
            status: "ok",
            why: None,
            best: Some(best),
            rest,
            records,
            note: line.note,
            timing,
            gate,
        }
    }
}

/// A seed per frame (the same frame, the same twin).
#[must_use]
pub fn position_seed(f: &fool_alphadefect_adapter::obs::Frame) -> u32 {
    frame_codec::crc32(&frame_codec::encode(f)) & 0x3FFF_FFFF
}

/// The reason a frame was refused, for the old path's answer and the log.
#[must_use]
pub fn refused(vs: &[Violation]) -> Value {
    json!({"ok": false, "lane": "refused", "violations": contract::values(vs)})
}
