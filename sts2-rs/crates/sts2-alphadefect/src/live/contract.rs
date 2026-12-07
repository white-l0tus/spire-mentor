//! The frame lane's single contract layer (design §4.7): the invariants a
//! frame must hold when it arrives (`C-IN`) and an answer must hold before it
//! leaves (`C-OUT`), checked here and nowhere else.
//!
//! Other modules assume the invariants and do not re-check them. An answer
//! reaches the wire only as a [`Checked`], which only [`check_out`] makes, so
//! no path can answer around the contract.
//!
//! | ID | Checked by | On a violation |
//! | :--- | :--- | :--- |
//! | `C-IN-1` | [`startup`], [`check_kit`] | the lane refuses to start / the frame is refused |
//! | `C-IN-2` | [`check_in`] | the frame is refused (the request goes the old way) |
//! | `C-IN-3` | [`check_in`] | the frame is refused |
//! | `C-IN-4` | [`check_in`] | the frame is refused, with an alarm (bug 1's kind) |
//! | `C-IN-5` | [`check_in`] | track B is forbidden (a fight turn) or recorded (any other decision); track A goes on |
//! | `C-IN-6` | [`check_in`] | goes on, with an alarm |
//! | `C-OUT-1..6` | [`check_out`] | repaired as the table in §4.7 says, and recorded |

use std::collections::HashSet;

use fool_alphadefect_adapter::obs::{self, Frame, Tok};
use serde_json::{json, Map, Value};

use super::frame_codec::{self, H_CANDS, H_FORMAT, H_KIND, H_TOKENS, H_VOCAB_MISSING};
use super::wire::{FrameReq, Handle, KitInfo, Manifest};

/// One broken invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    /// The invariant's ID (`C-IN-2`, `C-OUT-3`, ...).
    pub id: &'static str,
    pub why: String,
}

impl Violation {
    #[must_use]
    pub fn new(id: &'static str, why: impl Into<String>) -> Self {
        Self { id, why: why.into() }
    }

    #[must_use]
    pub fn to_value(&self) -> Value {
        json!({"id": self.id, "why": self.why})
    }
}

/// Violations as a JSON array.
#[must_use]
pub fn values(vs: &[Violation]) -> Value {
    Value::Array(vs.iter().map(Violation::to_value).collect())
}

// -- the decision and action kinds (C# `DecisionKind`, `ActionKind`) -----

/// `DecisionKind.Combat`: a fight turn.
pub const KIND_COMBAT: i64 = 1;
/// `DecisionKind.CardSelect` (in a fight or out of one).
pub const KIND_CARD_SELECT: i64 = 2;
/// `DecisionKind.CardReward`.
pub const KIND_CARD_REWARD: i64 = 3;
/// `DecisionKind.Bundle`.
pub const KIND_BUNDLE: i64 = 4;
/// `DecisionKind.Rewards`.
pub const KIND_REWARDS: i64 = 5;
/// `DecisionKind.Event`.
pub const KIND_EVENT: i64 = 6;
/// `DecisionKind.RestSite`.
pub const KIND_REST: i64 = 7;
/// `DecisionKind.Shop`.
pub const KIND_SHOP: i64 = 8;
/// `DecisionKind.Treasure`.
pub const KIND_TREASURE: i64 = 9;
/// `DecisionKind.Minigame` (the Crystal Sphere).
pub const KIND_MINIGAME: i64 = 10;
/// `DecisionKind.Map`.
pub const KIND_MAP: i64 = 11;
/// The last `DecisionKind` (`GameOver`).
const KIND_MAX: i64 = 12;

/// `ActionKind.EndTurn`.
pub const ACT_END_TURN: i32 = 1;
/// `ActionKind.PlayCard`.
pub const ACT_PLAY_CARD: i32 = 2;
/// `ActionKind.UsePotion` (out of a fight too: `use_potion_ooc`).
pub const ACT_USE_POTION: i32 = 3;
/// `ActionKind.DiscardPotion`.
pub const ACT_DISCARD_POTION: i32 = 4;
/// `ActionKind.SelectCard`.
pub const ACT_SELECT_CARD: i32 = 5;
/// `ActionKind.ConfirmSelection`.
pub const ACT_CONFIRM: i32 = 6;
/// `ActionKind.PickCardReward`.
pub const ACT_PICK_CARD_REWARD: i32 = 7;
/// `ActionKind.CardRewardAlt` (skip, reroll ...).
pub const ACT_CARD_REWARD_ALT: i32 = 8;
/// `ActionKind.PickBundle`.
pub const ACT_PICK_BUNDLE: i32 = 9;
/// `ActionKind.TakeReward`.
pub const ACT_TAKE_REWARD: i32 = 10;
/// `ActionKind.Leave`.
pub const ACT_LEAVE: i32 = 11;
/// `ActionKind.EventOption`.
pub const ACT_EVENT_OPTION: i32 = 12;
/// `ActionKind.RestOption`.
pub const ACT_REST_OPTION: i32 = 13;
/// `ActionKind.Buy`.
pub const ACT_BUY: i32 = 14;
/// `ActionKind.MapMove`.
pub const ACT_MAP_MOVE: i32 = 15;
/// `ActionKind.PickRelic`.
pub const ACT_PICK_RELIC: i32 = 16;
/// `ActionKind.SkipRelic`.
pub const ACT_SKIP_RELIC: i32 = 17;
/// `ActionKind.MinigameCell` (the last `ActionKind`).
pub const ACT_MINIGAME_CELL: i32 = 18;
/// The last `ActionKind` (`MinigameCell`).
const ACT_MAX: i32 = ACT_MINIGAME_CELL;
/// The last token kind (`Tok::FutureContent`).
const TOK_MAX: i32 = 17;
/// The last zone (`Zone::DrawTop3`).
const ZONE_MAX: i32 = 18;

/// A decision kind's name (`advice.track_b.why`, `advice.annotate`).
#[must_use]
pub fn kind_name(kind: i64) -> &'static str {
    match kind {
        KIND_COMBAT => "combat",
        KIND_CARD_SELECT => "card_select",
        KIND_CARD_REWARD => "card_reward",
        KIND_BUNDLE => "bundle",
        KIND_REWARDS => "rewards",
        KIND_EVENT => "event",
        KIND_REST => "rest",
        KIND_SHOP => "shop",
        KIND_TREASURE => "treasure",
        KIND_MINIGAME => "crystal_sphere",
        KIND_MAP => "map",
        KIND_MAX => "game_over",
        _ => "stuck",
    }
}

/// The action kinds a decision of kind `kind` offers, as the headless
/// session enumerates them (`RunSession.cs`, shared with the live kit
/// through `DecisionRules`). Out of a fight, usable potions ride on the
/// rewards, event, rest, shop, treasure and map decisions (`AddPotionActions`,
/// the live `use_potion_ooc`); discards only on the rewards and the shop
/// (`AddPotionDiscards`, a full belt). The full-screen choices (a card
/// select, a card reward, a bundle, the sphere) take no potion.
#[must_use]
pub fn acts_of(kind: i64) -> &'static [i32] {
    match kind {
        KIND_COMBAT => &[ACT_END_TURN, ACT_PLAY_CARD, ACT_USE_POTION, ACT_DISCARD_POTION],
        KIND_CARD_SELECT => &[ACT_SELECT_CARD, ACT_CONFIRM, ACT_LEAVE],
        KIND_CARD_REWARD => &[ACT_PICK_CARD_REWARD, ACT_CARD_REWARD_ALT],
        KIND_BUNDLE => &[ACT_PICK_BUNDLE],
        KIND_REWARDS => &[ACT_TAKE_REWARD, ACT_LEAVE, ACT_USE_POTION, ACT_DISCARD_POTION],
        KIND_EVENT => &[ACT_EVENT_OPTION, ACT_USE_POTION],
        KIND_REST => &[ACT_REST_OPTION, ACT_LEAVE, ACT_USE_POTION],
        KIND_SHOP => &[ACT_BUY, ACT_LEAVE, ACT_USE_POTION, ACT_DISCARD_POTION],
        KIND_TREASURE => &[ACT_PICK_RELIC, ACT_SKIP_RELIC, ACT_USE_POTION],
        KIND_MINIGAME => &[ACT_MINIGAME_CELL],
        KIND_MAP => &[ACT_MAP_MOVE, ACT_USE_POTION],
        _ => &[],
    }
}

/// Whether a candidate of action kind `act` can stand in a decision of
/// kind `kind` ([`acts_of`]).
#[must_use]
pub fn act_fits(kind: i64, act: i32) -> bool {
    (1..=ACT_MAX).contains(&act) && acts_of(kind).contains(&act)
}

/// The token kind candidate object A of action `act` must be, where the
/// encoder fixes it (`Observation.Ref`): a card for a play, a select, a
/// card reward and a bundle (its first card); a potion for a use or a
/// discard; a map node for a move; a relic for a chest pick. `None`: A is
/// not fixed to one kind (a reward, a ware, an event or rest option, a
/// sphere cell) or there is none.
#[must_use]
pub fn object_a_of(act: i32) -> Option<i32> {
    match act {
        ACT_PLAY_CARD | ACT_SELECT_CARD | ACT_PICK_CARD_REWARD | ACT_PICK_BUNDLE => Some(Tok::Card as i32),
        ACT_USE_POTION | ACT_DISCARD_POTION => Some(Tok::Potion as i32),
        ACT_MAP_MOVE => Some(Tok::MapNode as i32),
        ACT_PICK_RELIC => Some(Tok::Relic as i32),
        _ => None,
    }
}

/// The decision kinds a request's `advice_for` surface may carry a frame
/// of (`None`: a surface this table does not pair). A card reward may be a
/// card generated into a fight (its select); a shop or an event opens a
/// deck select of its own surface.
#[must_use]
pub fn surface_kinds(advice_for: &str) -> Option<&'static [i64]> {
    Some(match advice_for {
        "combat_action" => &[KIND_COMBAT],
        "card_select" => &[KIND_CARD_SELECT],
        "card_reward" => &[KIND_CARD_REWARD, KIND_CARD_SELECT],
        "card_bundle" => &[KIND_BUNDLE],
        "reward_screen" | "potion_swap" => &[KIND_REWARDS],
        "event" => &[KIND_EVENT, KIND_CARD_SELECT],
        "rest_site" => &[KIND_REST, KIND_CARD_SELECT],
        "shop" => &[KIND_SHOP, KIND_CARD_SELECT],
        "treasure" | "boss_relic" => &[KIND_TREASURE],
        "crystal_sphere" => &[KIND_MINIGAME],
        "map_select" => &[KIND_MAP],
        _ => return None,
    })
}

/// `C-OUT-3`: how far the option rows' probabilities may sum from 1.
pub const PROB_SUM_TOL: f64 = 1e-3;

/// `C-OUT-3`: the most one row's rounded probability can be off (4 places).
pub const PROB_ROUNDING: f64 = 5e-5;

/// A note (`C-IN-2`, not a refusal: the handles still name the frame's own
/// candidates) when `advice_for` does not carry frames of `kind`.
#[must_use]
pub fn surface_note(advice_for: &str, kind: i64) -> Option<Violation> {
    let kinds = surface_kinds(advice_for)?;
    (!kinds.contains(&kind)).then(|| {
        Violation::new(
            "C-IN-2",
            format!("advice_for {advice_for} carries a {} frame", kind_name(kind)),
        )
    })
}

/// Whether frame `f` stands in a fight (header 11).
#[must_use]
pub fn in_fight(f: &Frame) -> bool {
    f.header[frame_codec::H_IN_FIGHT] != 0
}

// -- startup: the manifest, the codec and the linked encoder (C-IN-1) ----

/// The Rust encoder this binary links (track B's root and leaf frames).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoder {
    pub obs_format: i64,
    pub tok_feats: i64,
    pub cand_feats: i64,
    pub header_ints: i64,
    pub vocab_n: i64,
    pub vocab_sha: String,
}

impl Encoder {
    /// The adapter linked into this binary.
    #[must_use]
    pub fn linked() -> Self {
        Self {
            obs_format: i64::from(obs::FORMAT_VERSION),
            tok_feats: obs::TOK_FEATS as i64,
            cand_feats: obs::CAND_FEATS as i64,
            header_ints: obs::HEADER_INTS as i64,
            vocab_n: obs::vocab::vocab_len() as i64,
            vocab_sha: obs::vocab::VOCAB_SHA256.to_string(),
        }
    }
}

/// What the lane may do with a model, decided once at startup.
#[derive(Debug, Clone)]
pub struct Startup {
    pub manifest: Manifest,
    /// `Err`: track B is off for this model (the linked encoder is not the
    /// one the model reads), with why. Track A is unaffected.
    pub track_b: Result<(), Vec<Violation>>,
}

/// The startup three-way check (design §4.3.3) between the model manifest,
/// the frame codec, and the linked Rust encoder. The kit, the third party,
/// is checked per frame ([`check_kit`]).
///
/// # Errors
///
/// The lane cannot serve this model at all: its frames are not the shape the
/// codec reads, or it reads privileged features.
pub fn startup(manifest: Manifest, encoder: &Encoder) -> Result<Startup, Vec<Violation>> {
    let mut refuse = Vec::new();
    for (what, m, c) in [
        ("tok_feats", manifest.tok_feats, obs::TOK_FEATS as i64),
        ("cand_feats", manifest.cand_feats, obs::CAND_FEATS as i64),
        ("header_ints", manifest.header_ints, obs::HEADER_INTS as i64),
    ] {
        if m != c {
            refuse.push(Violation::new(
                "C-IN-1",
                format!("the model reads {what} = {m}, the frame codec {c}"),
            ));
        }
    }
    if manifest.privileged {
        refuse.push(Violation::new("C-IN-1", "the model reads privileged features"));
    }
    if !refuse.is_empty() {
        return Err(refuse);
    }
    let mut off = Vec::new();
    for (what, m, e) in [
        ("obs_format", manifest.obs_format, encoder.obs_format),
        ("tok_feats", manifest.tok_feats, encoder.tok_feats),
        ("cand_feats", manifest.cand_feats, encoder.cand_feats),
        ("header_ints", manifest.header_ints, encoder.header_ints),
        ("vocab_n", manifest.vocab_n, encoder.vocab_n),
    ] {
        if m != e {
            off.push(Violation::new(
                "C-IN-1",
                format!("track B off: the model reads {what} = {m}, the Rust encoder writes {e}"),
            ));
        }
    }
    if manifest.vocab_sha != encoder.vocab_sha {
        off.push(Violation::new(
            "C-IN-1",
            "track B off: the model's vocabulary is not the Rust encoder's (vocab_sha)",
        ));
    }
    Ok(Startup {
        manifest,
        track_b: if off.is_empty() { Ok(()) } else { Err(off) },
    })
}

/// `C-IN-1` per frame: the kit's stated encoding against the manifest.
/// Returns `(refusals, notes)`: a stated field that differs refuses the
/// frame; an unstated one (or no `kit` at all) is a note. `tok_feats` and
/// `cand_feats` the kit leaves out are read off its stated `obs_format`
/// ([`super::wire::feats_of_format`]): the live kit fixes no format, so the
/// mod sends the frame's format and not the widths.
#[must_use]
pub fn check_kit(kit: Option<&KitInfo>, m: &Manifest) -> (Vec<Violation>, Vec<Violation>) {
    check_kit_at(kit, m, None)
}

/// [`check_kit`], the widths of a kit that states neither them nor its
/// `obs_format` read off `frame_format` (the frame's own stated
/// `frame.obs_format`, which `C-IN-2` holds to header 0): a kit that leaves
/// its format to the frame is still checked for the widths the model reads.
#[must_use]
pub fn check_kit_at(
    kit: Option<&KitInfo>,
    m: &Manifest,
    frame_format: Option<i64>,
) -> (Vec<Violation>, Vec<Violation>) {
    let mut bad = Vec::new();
    let mut notes = Vec::new();
    let Some(kit) = kit else {
        notes.push(Violation::new("C-IN-1", "the frame names no kit (not checked)"));
        return (bad, notes);
    };
    let mut int = |what: &str, k: Option<i64>, want: i64| match k {
        Some(k) if k != want => bad.push(Violation::new(
            "C-IN-1",
            format!("the kit writes {what} = {k}, the model reads {want}"),
        )),
        Some(_) => {}
        None => notes.push(Violation::new("C-IN-1", format!("the kit does not state {what}"))),
    };
    let widths = kit.obs_format.or(frame_format).and_then(super::wire::feats_of_format);
    int("obs_format", kit.obs_format, m.obs_format);
    int("tok_feats", kit.tok_feats.or(widths.map(|w| w.0)), m.tok_feats);
    int("cand_feats", kit.cand_feats.or(widths.map(|w| w.1)), m.cand_feats);
    int("header_ints", kit.header_ints, m.header_ints);
    int("vocab_n", kit.vocab_n, m.vocab_n);
    let mut flag = |what: &str, k: Option<bool>, want: bool| match k {
        Some(k) if k != want => bad.push(Violation::new(
            "C-IN-1",
            format!("the kit encodes {what} = {k}, the model was trained with {want}"),
        )),
        Some(_) => {}
        None => notes.push(Violation::new("C-IN-1", format!("the kit does not state {what}"))),
    };
    flag("route_summary", kit.route_summary, m.route_summary);
    flag("privileged", kit.privileged, m.privileged);
    match &kit.vocab_sha {
        Some(s) if *s != m.vocab_sha => bad.push(Violation::new(
            "C-IN-1",
            "the kit's vocabulary is not the model's (vocab_sha)",
        )),
        Some(_) => {}
        None => notes.push(Violation::new("C-IN-1", "the kit does not state vocab_sha")),
    }
    if let Some(g) = &kit.game {
        if *g != m.game {
            bad.push(Violation::new(
                "C-IN-1",
                format!("the kit is built for {g}, the model for {}", m.game),
            ));
        }
    }
    (bad, notes)
}

// -- per frame (C-IN-2 .. C-IN-6) ----------------------------------------

/// A frame the contract admitted.
pub struct Admitted {
    pub frame: Frame,
    /// Why track B may not run on this frame (`C-IN-5`); empty when it may.
    pub no_track_b: Vec<Violation>,
    /// Alarms that do not stop the frame (`C-IN-1` notes, `C-IN-6`).
    pub notes: Vec<Violation>,
}

/// The token kind of token `t`.
fn tok_kind(f: &Frame, t: i32) -> Option<i32> {
    usize::try_from(t)
        .ok()
        .and_then(|t| f.ti.get(t * obs::TOK_INTS))
        .copied()
}

/// `C-IN-1` (the kit) through `C-IN-6` on a request's frame.
/// `last_missing`: header 14 of the run's previous admitted frame.
///
/// # Errors
///
/// The frame is refused: every violation found.
#[allow(clippy::too_many_lines)]
pub fn check_in(
    req: &FrameReq,
    m: &Manifest,
    last_missing: Option<i32>,
) -> Result<Admitted, Vec<Violation>> {
    let (mut bad, mut notes) = check_kit_at(req.kit.as_ref(), m, req.obs_format);
    let refuse = |mut bad: Vec<Violation>, v: Violation| {
        bad.push(v);
        Err(bad)
    };
    // C-IN-2: the bytes.
    let bytes = match frame_codec::b64_decode(&req.b64) {
        Ok(b) => b,
        Err(e) => return refuse(bad, Violation::new("C-IN-2", e.to_string())),
    };
    match req.crc32 {
        Some(c) if c != frame_codec::crc32(&bytes) => {
            return refuse(bad, Violation::new("C-IN-2", "the frame's CRC does not match its bytes"));
        }
        Some(_) => {}
        None => notes.push(Violation::new("C-IN-2", "the frame carries no CRC (not checked)")),
    }
    let f = match frame_codec::decode(&bytes) {
        Ok(f) => f,
        Err(e) => return refuse(bad, Violation::new("C-IN-2", e.to_string())),
    };
    let h = &f.header;
    let n_tok = f.num_tokens();
    let n_cand = f.num_cands();
    if i64::from(h[H_FORMAT]) != m.obs_format {
        bad.push(Violation::new(
            "C-IN-2",
            format!("header 0 is format {}, the model reads {}", h[H_FORMAT], m.obs_format),
        ));
    }
    if req.obs_format.is_some_and(|x| x != i64::from(h[H_FORMAT])) {
        bad.push(Violation::new("C-IN-2", "frame.obs_format is not header 0"));
    }
    if i64::from(h[H_KIND]) != req.kind {
        bad.push(Violation::new(
            "C-IN-2",
            format!("header 1 is kind {}, frame.kind {}", h[H_KIND], req.kind),
        ));
    }
    if i64::from(h[H_TOKENS]) != req.n_tok || i64::from(h[H_CANDS]) != req.n_cand {
        bad.push(Violation::new(
            "C-IN-2",
            format!(
                "the header counts {} tokens and {} candidates, the frame says {} and {}",
                h[H_TOKENS], h[H_CANDS], req.n_tok, req.n_cand
            ),
        ));
    }
    if req.handles.len() != n_cand {
        bad.push(Violation::new(
            "C-IN-2",
            format!("{} handles for {n_cand} candidates", req.handles.len()),
        ));
    }
    if n_cand == 0 {
        bad.push(Violation::new("C-IN-2", "a frame with no candidates"));
    }
    if !req.labels.is_empty() && req.labels.len() != n_cand {
        notes.push(Violation::new(
            "C-IN-2",
            format!("{} labels for {n_cand} candidates", req.labels.len()),
        ));
    }
    // C-IN-3: every record within its tables.
    if !(1..=KIND_MAX).contains(&i64::from(h[H_KIND])) {
        bad.push(Violation::new("C-IN-3", format!("unknown decision kind {}", h[H_KIND])));
    }
    let first_bad = |bad: &mut Vec<Violation>, why: String| {
        if bad.iter().filter(|v| v.id == "C-IN-3").count() < 8 {
            bad.push(Violation::new("C-IN-3", why));
        }
    };
    for (t, rec) in f.ti.chunks_exact(obs::TOK_INTS).enumerate() {
        let [kind, id, zone, owner, _aux] = [rec[0], rec[1], rec[2], rec[3], rec[4]];
        if !(1..=TOK_MAX).contains(&kind) {
            first_bad(&mut bad, format!("token {t}: unknown kind {kind}"));
        }
        if !(0..=ZONE_MAX).contains(&zone) {
            first_bad(&mut bad, format!("token {t}: unknown zone {zone}"));
        }
        if id < 0 || i64::from(id) >= m.vocab_n {
            first_bad(&mut bad, format!("token {t}: vocabulary id {id} out of [0, {})", m.vocab_n));
        }
        if owner != -1 && usize::try_from(owner).map_or(true, |o| o >= n_tok || o == t) {
            first_bad(&mut bad, format!("token {t}: owner {owner} out of range"));
        }
    }
    let finite = |xs: &[f32]| xs.iter().position(|x| !x.is_finite());
    if let Some(i) = finite(&f.tf) {
        first_bad(&mut bad, format!("token {}: feature {} is not finite", i / obs::TOK_FEATS, i % obs::TOK_FEATS));
    }
    if let Some(i) = finite(&f.cf) {
        first_bad(&mut bad, format!("candidate {}: feature {} is not finite", i / obs::CAND_FEATS, i % obs::CAND_FEATS));
    }
    if f.tp.iter().any(|&x| x != 0.0) {
        notes.push(Violation::new(
            "C-IN-3",
            "privileged features are set (the model reads them as zero)",
        ));
    }
    let kind = i64::from(h[H_KIND]);
    let fight = in_fight(&f);
    // Header 11 against the kind: a fight turn is in a fight, a map move is not.
    if (kind == KIND_COMBAT && !fight) || (kind == KIND_MAP && fight) {
        bad.push(Violation::new(
            "C-IN-3",
            format!("a {} frame with header 11 (in a fight) = {}", kind_name(kind), h[frame_codec::H_IN_FIGHT]),
        ));
    }
    for (c, rec) in f.ci.chunks_exact(obs::CAND_INTS).enumerate() {
        let [act, a, b] = [rec[0], rec[1], rec[2]];
        if !act_fits(kind, act) {
            first_bad(&mut bad, format!("candidate {c}: action kind {act} in a {} decision", kind_name(kind)));
        }
        for (name, x) in [("A", a), ("B", b)] {
            if x != -1 && usize::try_from(x).map_or(true, |x| x >= n_tok) {
                first_bad(&mut bad, format!("candidate {c}: {name} = {x} out of range"));
            }
        }
        // A move names its objects by the records the model reads.
        if let Some(w) = object_a_of(act) {
            if tok_kind(&f, a) != Some(w) {
                first_bad(&mut bad, format!("candidate {c}: A is not a {w}-kind record"));
            }
        }
        if kind == KIND_COMBAT && b != -1 && tok_kind(&f, b) != Some(Tok::Creature as i32) {
            first_bad(&mut bad, format!("candidate {c}: B is not a creature"));
        }
        // A map move's B is its route summary (or none).
        if act == ACT_MAP_MOVE && b != -1 && tok_kind(&f, b) != Some(Tok::RouteSummary as i32) {
            first_bad(&mut bad, format!("candidate {c}: a map move's B is not a route summary"));
        }
    }
    // C-IN-4: one global record, first; the route summary a map ahead needs.
    let globals = f
        .ti
        .chunks_exact(obs::TOK_INTS)
        .filter(|r| r[0] == Tok::Global as i32)
        .count();
    if globals != 1 || tok_kind(&f, 0) != Some(Tok::Global as i32) {
        bad.push(Violation::new(
            "C-IN-4",
            format!("{globals} global records, the first record is kind {:?}", tok_kind(&f, 0)),
        ));
    }
    // The encoder writes the route summary on every decision out of a fight
    // with a reachable node (`AddRoutesAhead`) and on the map itself
    // (`AddMap`), never in a fight: the mod's own `expect_route` holds an
    // out-of-fight frame to it, and a map frame with moves needs it whatever
    // the mod counted. A card select in a fight has none to expect.
    let routes = f
        .ti
        .chunks_exact(obs::TOK_INTS)
        .filter(|r| r[0] == Tok::RouteSummary as i32)
        .count();
    let map_moves = kind == KIND_MAP
        && f.ci.chunks_exact(obs::CAND_INTS).any(|r| r[0] == ACT_MAP_MOVE);
    if routes == 0 && ((!fight && req.expect_route) || map_moves) {
        bad.push(Violation::new(
            "C-IN-4",
            format!(
                "a map node is reachable but the {} frame has no route summary (route_summary off?)",
                kind_name(kind)
            ),
        ));
    }
    if routes > 0 && !fight && !req.expect_route && kind != KIND_MAP {
        notes.push(Violation::new(
            "C-IN-4",
            format!("the frame has {routes} route summaries but the mod expects none (expect_route)"),
        ));
    }
    if routes > 0 && fight {
        notes.push(Violation::new("C-IN-4", format!("{routes} route summaries in a fight")));
    }
    if !bad.is_empty() {
        return Err(bad);
    }
    // C-IN-5: every handle is its candidate's kind (the mod executes the
    // handle the answer's candidate number names). A fight turn's handles
    // also carry the UIDs track B keys its moves by; the other decisions'
    // handles carry their kind only.
    let mut no_b = Vec::new();
    if kind != KIND_COMBAT {
        for (c, (hd, rec)) in req.handles.iter().zip(f.ci.chunks_exact(obs::CAND_INTS)).enumerate() {
            if hd.k != rec[0] {
                no_b.push(Violation::new(
                    "C-IN-5",
                    format!("handle {c} is kind {}, its candidate {}", hd.k, rec[0]),
                ));
            }
        }
    }
    let mut seen: HashSet<Handle> = HashSet::new();
    let fight_handles = if kind == KIND_COMBAT { req.handles.as_slice() } else { &[] };
    for (c, (hd, rec)) in fight_handles.iter().zip(f.ci.chunks_exact(obs::CAND_INTS)).enumerate() {
        let (act, b) = (rec[0], rec[2]);
        if hd.k != act {
            no_b.push(Violation::new("C-IN-5", format!("handle {c} is kind {}, its candidate {act}", hd.k)));
        }
        if act == ACT_PLAY_CARD && hd.card.is_none() {
            no_b.push(Violation::new("C-IN-5", format!("handle {c} plays a card with no card UID")));
        }
        if matches!(act, ACT_USE_POTION | ACT_DISCARD_POTION) && hd.slot.is_none() {
            no_b.push(Violation::new("C-IN-5", format!("handle {c} uses a potion with no slot")));
        }
        if b >= 0 && hd.tgt.is_none() {
            no_b.push(Violation::new("C-IN-5", format!("handle {c} has a target record but no target UID")));
        }
        if !seen.insert(*hd) {
            no_b.push(Violation::new("C-IN-5", format!("handle {c} repeats an earlier handle")));
        }
    }
    // C-IN-6: the vocabulary is not older than the game.
    let missing = h[H_VOCAB_MISSING];
    if last_missing.is_some_and(|l| missing > l) {
        notes.push(Violation::new(
            "C-IN-6",
            format!("keys missing from the vocabulary rose to {missing} (the vocabulary is older than the game)"),
        ));
    }
    Ok(Admitted { frame: f, no_track_b: no_b, notes })
}

impl std::fmt::Debug for Admitted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Admitted")
            .field("tokens", &self.frame.num_tokens())
            .field("cands", &self.frame.num_cands())
            .field("no_track_b", &self.no_track_b)
            .field("notes", &self.notes)
            .finish()
    }
}

// -- the answer (C-OUT) ---------------------------------------------------

/// An answer that passed [`check_out`]. Only that function makes one, and
/// [`super::reply::send`] only takes one.
#[derive(Debug, Clone)]
pub struct Checked(Value);

impl Checked {
    /// The checked answer.
    #[must_use]
    pub fn value(&self) -> &Value {
        &self.0
    }

    pub(super) fn into_value(self) -> Value {
        self.0
    }

    /// A display-only addition to a checked answer (the annotation lane,
    /// [`super::annotate`]): `add` may put fields on it but never change what
    /// the contract checked. When `best`, `plan`, `estimate`, `contract`,
    /// `hand_back`, an option row's `cand` / `prob` / `rank` / `is_best`, or
    /// the rows themselves changed, or a position field appeared, the
    /// addition is dropped whole and the answer leaves as it was checked.
    /// Returns whether the addition stood.
    #[must_use]
    pub(super) fn with_display(self, add: impl FnOnce(&mut Value)) -> (Self, bool) {
        const FIXED: [&str; 5] = ["best", "plan", "estimate", "contract", "hand_back"];
        const ROW: [&str; 4] = ["cand", "prob", "rank", "is_best"];
        let rows = |v: &Value| -> Vec<Vec<Value>> {
            v.get("options")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|o| ROW.iter().map(|k| o[*k].clone()).collect()).collect())
                .unwrap_or_default()
        };
        let mut next = self.0.clone();
        add(&mut next);
        let same = FIXED.iter().all(|k| self.0.get(*k) == next.get(*k))
            && rows(&self.0) == rows(&next)
            && strip_positions(&mut next.clone()) == 0;
        if same {
            (Self(next), true)
        } else {
            (self, false)
        }
    }
}

/// What [`check_out`] checks an answer against.
#[derive(Debug, Clone, Default)]
pub struct OutCtx {
    pub n_cand: usize,
    /// Track A's logits (excluded candidates at -inf).
    pub logits: Vec<f32>,
    /// Whether track B moved `best` off track A's pick, and whether the move
    /// it chose keyed onto exactly one handle.
    pub b_changed: bool,
    pub b_unique: bool,
    /// Track A's pick.
    pub a_best: Option<usize>,
    /// The root's UIDs a later plan step may name.
    pub cards: HashSet<u32>,
    pub targets: HashSet<u32>,
    pub slots: HashSet<u32>,
}

/// The wire fields that are positions in one side's lists (`C-OUT-6`).
pub const POSITION_KEYS: [&str; 5] = ["card_index", "target_index", "ally_index", "stable_idx", "index"];

/// Remove every position field from `v` (track B's records come from the
/// board-index world), returning how many it removed. `slot` is a position
/// only where the old dialect put one (`best`, `options[]`); elsewhere a
/// belt slot is a potion's handle, as in `handles`.
pub fn strip_positions(v: &mut Value) -> usize {
    fn go(v: &mut Value) -> usize {
        match v {
            Value::Object(m) => {
                let mut n = 0;
                for k in POSITION_KEYS {
                    n += usize::from(m.remove(k).is_some());
                }
                n + m.values_mut().map(go).sum::<usize>()
            }
            Value::Array(a) => a.iter_mut().map(go).sum(),
            _ => 0,
        }
    }
    let mut n = go(v);
    if let Some(b) = v.get_mut("best").and_then(Value::as_object_mut) {
        n += usize::from(b.remove("slot").is_some());
    }
    if let Some(opts) = v.get_mut("options").and_then(Value::as_array_mut) {
        for o in opts.iter_mut().filter_map(Value::as_object_mut) {
            n += usize::from(o.remove("slot").is_some());
        }
    }
    n
}

fn finite_best(logits: &[f32]) -> Option<usize> {
    let m = logits.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    logits.iter().position(|&x| x.is_finite() && x == m)
}

/// `C-OUT-1` through `C-OUT-6` on a drafted v6 answer, repairing what they
/// find as §4.7 says. `advice.contract` records them after `carried` (the
/// frame's own `C-IN-5` / `C-IN-6` violations); `ok` is whether there were
/// none. `notes` (what the contract could not check, such as an unstated
/// kit field) ride along without making the answer not ok.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn check_out(
    mut advice: Value,
    ctx: &OutCtx,
    mut carried: Vec<Violation>,
    notes: &[Violation],
) -> Checked {
    let mut v: Vec<Violation> = Vec::new();
    let in_range = |c: &Value| -> Option<usize> {
        c.as_u64().and_then(|c| usize::try_from(c).ok()).filter(|&c| c < ctx.n_cand)
    };
    let fallback = finite_best(&ctx.logits);
    // C-OUT-2: a move track B chose must key onto one handle.
    if ctx.b_changed && !ctx.b_unique {
        v.push(Violation::new("C-OUT-2", "track B's move keys onto no single handle: track A's kept"));
        if let Some(a) = ctx.a_best {
            advice["best"] = json!({"cand": a});
            advice["plan"] = json!([{"cand": a}]);
        }
    }
    // C-OUT-1: the best candidate is a candidate the model scored.
    let best = in_range(&advice["best"]["cand"])
        .filter(|&c| ctx.logits.get(c).is_some_and(|x| x.is_finite()));
    let best = match best {
        Some(c) => Some(c),
        None => {
            v.push(Violation::new(
                "C-OUT-1",
                format!("best.cand {} is not a scored candidate", advice["best"]["cand"]),
            ));
            fallback
        }
    };
    match best {
        Some(c) => {
            if advice["best"]["cand"] != json!(c) {
                advice["best"] = json!({"cand": c});
            }
        }
        None => {
            advice["best"] = Value::Null;
            advice["hand_back"] = json!(true);
        }
    }
    // C-OUT-3: options name each candidate once; their probabilities sum to 1.
    if let Some(opts) = advice.get_mut("options").and_then(Value::as_array_mut) {
        let mut seen = HashSet::new();
        let before = opts.len();
        opts.retain(|o| in_range(&o["cand"]).is_some_and(|c| seen.insert(c)));
        if opts.len() != before {
            v.push(Violation::new("C-OUT-3", format!("{} option rows dropped", before - opts.len())));
        }
        let sum: f64 = opts.iter().filter_map(|o| o["prob"].as_f64()).sum();
        // The rows carry probabilities rounded to 4 places (reply::r4), up to
        // 5e-5 off each: a crystal sphere's ~190 candidates alone can move
        // the sum by ~0.01. Only a gap rounding cannot explain is a violation.
        let tol = PROB_SUM_TOL.max(opts.len() as f64 * PROB_ROUNDING);
        if !opts.is_empty() && (sum - 1.0).abs() > tol {
            v.push(Violation::new("C-OUT-3", format!("option probabilities sum to {sum:.4}")));
            if sum > 0.0 && sum.is_finite() {
                for o in opts.iter_mut() {
                    if let Some(p) = o["prob"].as_f64() {
                        o["prob"] = json!(p / sum);
                    }
                }
            }
        }
        for o in opts.iter_mut() {
            o["is_best"] = json!(best.is_some_and(|b| o["cand"] == json!(b)));
        }
    }
    // C-OUT-4: the plan starts at `best`; later steps name the root's UIDs or a name.
    if let Some(b) = best {
        let ok_step = |s: &Value| -> bool {
            if s.get("card_id").is_some() || s.get("name_only").is_some() {
                return true;
            }
            let has = |key: &str, set: &HashSet<u32>| {
                s.get(key).is_none_or(|x| {
                    x.as_u64().and_then(|x| u32::try_from(x).ok()).is_some_and(|x| set.contains(&x))
                })
            };
            s.get("k").and_then(Value::as_i64).is_some()
                && has("card", &ctx.cards)
                && has("tgt", &ctx.targets)
                && has("slot", &ctx.slots)
        };
        let plan = advice.get("plan").and_then(Value::as_array).cloned().unwrap_or_default();
        let first_ok = plan.first().is_some_and(|s| s["cand"] == json!(b));
        let rest_ok = plan.iter().skip(1).all(ok_step);
        if !first_ok || !rest_ok {
            if !plan.is_empty() {
                v.push(Violation::new("C-OUT-4", "the plan does not follow from best: cut to the first move"));
            }
            advice["plan"] = json!([{"cand": b}]);
        }
    }
    // C-OUT-5: the estimate is finite; probabilities lie in [0, 1].
    if let Some(e) = advice.get_mut("estimate").and_then(Value::as_object_mut) {
        let probs = ["p_run", "p_fight"];
        let mut fix = |key: &str, x: &mut Value, prob: bool| {
            if x.is_null() {
                return;
            }
            let ok = x.as_f64().is_some_and(|f| f.is_finite() && (!prob || (0.0..=1.0).contains(&f)));
            if !ok {
                v.push(Violation::new("C-OUT-5", format!("estimate.{key} = {x}")));
                *x = Value::Null;
            }
        };
        for (k, x) in e.iter_mut() {
            if k == "milestones" {
                if let Some(ms) = x.as_object_mut() {
                    for (mk, mx) in ms.iter_mut() {
                        fix(mk, mx, true);
                    }
                }
            } else if x.is_number() || x.is_string() {
                fix(k, x, probs.contains(&k.as_str()));
            }
        }
    }
    // C-OUT-6: no position fields leave on a v6 answer.
    let stripped = strip_positions(&mut advice);
    if stripped > 0 {
        v.push(Violation::new("C-OUT-6", format!("{stripped} position fields removed")));
    }
    carried.append(&mut v);
    let mut c = Map::new();
    c.insert("ok".into(), json!(carried.is_empty()));
    c.insert("violations".into(), values(&carried));
    if !notes.is_empty() {
        c.insert("notes".into(), values(notes));
    }
    advice["contract"] = Value::Object(c);
    Checked(advice)
}
