//! The fight-outcome net on the CPU (`experiments/advisor/plan_fight_nnue.md`, N3).
//!
//! The net reads a fight state as a set of tokens (the AD frame's tokens that
//! bear on the fight, `fight_nnue/preprocess.py`). Each token is embedded on
//! its own and the token vectors are summed into accumulators: one for the
//! player's side and one per enemy slot. A small MLP reads the accumulators
//! and gives the win logit, the end-HP distribution (after the end-of-fight
//! heals) and the HP before the settlement, potions drunk and turns left.
//!
//! A token's vector depends on that token only, so evaluation is incremental:
//! - [`Cache`] keeps the vectors of tokens already seen (a token is its five
//!   ints and 22 features);
//! - [`Inc`] keeps a state's accumulators and moves them to a new state by
//!   subtracting the tokens that left and adding the ones that came.
//!
//! The weights come from `fight_nnue/export.py`: `FNN1` (LayerNorm over the
//! group accumulators, then the first layer), `FNN2` (the first layer folded
//! into each token vector, so the accumulator is the first layer), or `FNN3`
//! (10-group zone-split folded accumulators, LayerNorm + SCReLU, and a K-head
//! SCReLU ensemble supporting LCB scoring). The kernels use AVX2 + FMA when the
//! CPU has them, else plain loops.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

use fool_alphadefect_adapter::obs::{Frame, TOK_FEATS, TOK_INTS};

const KIND_GLOBAL: i32 = 1;
const KIND_CREATURE: i32 = 2;
const KIND_RELIC: i32 = 5;

/// HP bins: 0 = died, 1-20 the 5% bins of hp / max HP, 21 = full HP.
pub const N_BIN: usize = 22;
/// The HP fraction each bin stands for.
#[must_use]
pub fn bin_frac(b: usize) -> f32 {
    match b {
        0 => 0.0,
        21 => 1.0,
        _ => (b as f32 - 0.5) / 20.0,
    }
}

/// 10-group zone-split accumulator mapping for `FNN3` (`0..10`):
/// - `slot >= 2`: `5 + (slot - 2).min(4)` (enemy slots -> groups `5..=9`)
/// - else if `kind == 4 || kind == 13` (Card / SelectedCard):
///   - `zone == 3 || zone == 9` (Hand / Play) -> group `1`
///   - `zone == 4 || zone == 16 || zone == 17 || zone == 18` (Draw / DrawTop1..3) -> group `2`
///   - `zone == 5 || zone == 6` (Discard / Exhaust) -> group `3`
///   - else -> group `0`
/// - else if `kind == 5 || kind == 6` (Relic / Potion) -> group `4`
/// - else -> group `0`
#[must_use]
pub fn token_group_v3(kind: i32, zone: i32, slot: i32) -> usize {
    if slot >= 2 {
        5 + ((slot - 2) as usize).min(4)
    } else if kind == 4 || kind == 13 {
        match zone {
            3 | 9 => 1,
            4 | 16 | 17 | 18 => 2,
            5 | 6 => 3,
            _ => 0,
        }
    } else if kind == 5 || kind == 6 {
        4
    } else {
        0
    }
}

#[inline]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

/// One fight token: kind, id, zone, owner slot (0 none, 1 the player,
/// 2.. enemies), aux; and the 22 features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tok {
    pub i: [i32; TOK_INTS],
    pub f: [f32; TOK_FEATS],
}

impl Tok {
    /// The bit pattern (the cache key and the diff order).
    #[must_use]
    pub fn key(&self) -> [u32; TOK_INTS + TOK_FEATS] {
        let mut k = [0u32; TOK_INTS + TOK_FEATS];
        for (d, s) in k.iter_mut().zip(&self.i) {
            *d = *s as u32;
        }
        for (d, s) in k[TOK_INTS..].iter_mut().zip(&self.f) {
            *d = s.to_bits();
        }
        k
    }
}

/// The net's outputs (raw logits and regressions).
#[derive(Clone, Debug)]
pub struct Out {
    /// All outputs in export order: win, hp [22], hp_last [22], pots [4], turns, dmhp.
    pub raw: Vec<f32>,
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

impl Out {
    /// The win probability.
    #[must_use]
    pub fn win(&self) -> f32 {
        1.0 / (1.0 + (-self.raw[0]).exp())
    }
    /// The end-HP distribution (end-of-fight heals included), [`N_BIN`] bins.
    #[must_use]
    pub fn hp(&self) -> Vec<f32> {
        softmax(&self.raw[1..1 + N_BIN])
    }
    /// The HP distribution before the settlement.
    #[must_use]
    pub fn hp_last(&self) -> Vec<f32> {
        softmax(&self.raw[1 + N_BIN..1 + 2 * N_BIN])
    }
    /// The expected end HP as a fraction of max HP (death counts as 0).
    #[must_use]
    pub fn hp_frac(&self) -> f32 {
        self.hp().iter().enumerate().map(|(b, p)| p * bin_frac(b)).sum()
    }
    /// The expected HP before the settlement as a fraction of max HP.
    #[must_use]
    pub fn hp_last_frac(&self) -> f32 {
        self.hp_last().iter().enumerate().map(|(b, p)| p * bin_frac(b)).sum()
    }
    /// Potions drunk from here: P(0), P(1), P(2), P(3+).
    #[must_use]
    pub fn pots(&self) -> Vec<f32> {
        softmax(&self.raw[1 + 2 * N_BIN..5 + 2 * N_BIN])
    }
    /// Turns left (the net predicts log1p).
    #[must_use]
    pub fn turns(&self) -> f32 {
        self.raw[5 + 2 * N_BIN].exp_m1()
    }
    /// Max HP change.
    #[must_use]
    pub fn dmhp(&self) -> f32 {
        self.raw[6 + 2 * N_BIN] * 10.0
    }
    /// Expected end HP fraction (death 0) less `pot_cost` per expected potion drunk.
    #[must_use]
    pub fn utility(&self, pot_cost: f64) -> f64 {
        utility_raw(&self.raw, pot_cost)
    }
}

fn utility_raw(raw: &[f32], pot_cost: f64) -> f64 {
    weighted_utility_raw(raw, pot_cost, 1.0)
}

pub(crate) fn blend_win_hp(win: f64, hp: f64, hp_weight: f32) -> f64 {
    let w = f64::from(hp_weight);
    (1.0 - w) * win + w * hp
}

pub(crate) fn weighted_utility_raw(raw: &[f32], pot_cost: f64, hp_weight: f32) -> f64 {
    let hp_slice = &raw[1..1 + N_BIN];
    let hm = hp_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut he = [0f32; N_BIN];
    let mut hs = 0f32;
    for (d, &v) in he.iter_mut().zip(hp_slice) {
        let e = (v - hm).exp();
        *d = e;
        hs += e;
    }
    let hp_frac: f32 = he.iter().enumerate().map(|(b, &e)| (e / hs) * bin_frac(b)).sum();

    let pot_slice = &raw[1 + 2 * N_BIN..5 + 2 * N_BIN];
    let pm = pot_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut pe = [0f32; 4];
    let mut ps = 0f32;
    for (d, &v) in pe.iter_mut().zip(pot_slice) {
        let e = (v - pm).exp();
        *d = e;
        ps += e;
    }
    let pots: f32 = pe.iter().enumerate().map(|(k, &e)| k as f32 * (e / ps)).sum();
    let value = if hp_weight == 1.0 {
        f64::from(hp_frac)
    } else {
        let win = 1.0 / (1.0 + (-raw[0]).exp());
        blend_win_hp(f64::from(win), f64::from(hp_frac), hp_weight)
    };
    value - pot_cost * f64::from(pots)
}

/// Ensemble evaluation with lower confidence bound over per-head utilities.
#[derive(Clone, Debug)]
pub struct LcbOut {
    /// Sample mean of `utility(o_k, pot_cost)` across heads.
    pub mean: f64,
    /// Sample standard deviation across heads (`0.0` for single-head models).
    pub std: f64,
    /// `mean - beta * std` (`mean` for single-head models).
    pub lcb: f64,
    /// Mean raw logits across heads.
    pub out: Out,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Fnn1,
    Fnn2,
    Fnn3,
}

struct EnsembleHead {
    w1: Vec<f32>,
    w1h: Vec<u16>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

/// The weights.
pub struct Net {
    pub d: usize,
    pub h: usize,
    d_z: usize,
    vocab: usize,
    n_kind: usize,
    n_zone: usize,
    n_slot: usize,
    n_feat: usize,
    n_out: usize,
    n_grp: usize,
    combat_relic: Vec<bool>,
    global_drop: Vec<usize>,
    keep_kind: [bool; 32],
    id: Vec<f32>,
    aux: Vec<f32>,
    kind: Vec<f32>,
    zone: Vec<f32>,
    slot: Vec<f32>,
    feat: Vec<f32>,
    l2w: Vec<f32>,
    l2b: Vec<f32>,
    lnw: Vec<f32>,
    lnb: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
    /// `w1` as half floats (AVX2 path): 0.8 MB instead of 1.6 MB, so it stays in a core's L2.
    w1h: Vec<u16>,
    /// `FNN3` per-group projection `[n_grp, d_z, d]` and bias `[n_grp * d_z]`.
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    /// `FNN3` K-head ensemble (`[k_heads]`).
    heads: Vec<EnsembleHead>,
    fmt: Format,
    avx: bool,
}

struct Rd<'a>(&'a [u8]);
impl Rd<'_> {
    fn u32(&mut self) -> Result<u32, String> {
        if self.0.len() < 4 {
            return Err("fight_nnue: file cut short".into());
        }
        let v = u32::from_le_bytes(self.0[..4].try_into().unwrap());
        self.0 = &self.0[4..];
        Ok(v)
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        if self.0.len() < 4 * n {
            return Err("fight_nnue: file cut short".into());
        }
        let v = self.0[..4 * n]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        self.0 = &self.0[4 * n..];
        Ok(v)
    }
}

fn read_meta(r: &mut Rd<'_>, vocab: usize) -> Result<(Vec<bool>, Vec<usize>, [bool; 32]), String> {
    let mut combat_relic = vec![false; vocab];
    for _ in 0..r.u32()? {
        let id = r.u32()? as i32;
        if id >= 0 && (id as usize) < vocab {
            combat_relic[id as usize] = true;
        }
    }
    let global_drop = (0..r.u32()?)
        .map(|_| r.u32().map(|x| x as usize))
        .collect::<Result<Vec<_>, _>>()?;
    let mut keep_kind = [false; 32];
    for _ in 0..r.u32()? {
        let k = r.u32()? as usize;
        if k < 32 {
            keep_kind[k] = true;
        }
    }
    Ok((combat_relic, global_drop, keep_kind))
}

impl Net {
    /// Load an `FNN1`, `FNN2`, or `FNN3` file.
    ///
    /// # Errors
    ///
    /// When the file is missing or malformed.
    pub fn load(path: &Path) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&b)
    }

    /// Parse an `FNN1` (LayerNorm, then the first layer), `FNN2` (folded first layer),
    /// or `FNN3` (10-group zone-split folded accumulators + SCReLU + K-head ensemble) image.
    ///
    /// # Errors
    ///
    /// When the image is malformed.
    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let fmt = match b.get(..4) {
            Some(b"FNN1") => Format::Fnn1,
            Some(b"FNN2") => Format::Fnn2,
            Some(b"FNN3") => Format::Fnn3,
            _ => return Err("fight_nnue: not an FNN1, FNN2, or FNN3 file".into()),
        };
        let mut r = Rd(&b[4..]);
        if fmt == Format::Fnn3 {
            let mut hd = [0usize; 11];
            for x in &mut hd {
                *x = r.u32()? as usize;
            }
            let [d, d_z, n_grp, k_heads, h_k, vocab, n_kind, n_zone, n_slot, n_feat, n_out] = hd;
            if n_feat != TOK_FEATS {
                return Err(format!("fight_nnue: {n_feat} features, the frame has {TOK_FEATS}"));
            }
            if d == 0
                || d_z == 0
                || n_grp == 0
                || k_heads == 0
                || h_k == 0
                || vocab == 0
                || n_kind == 0
                || n_zone == 0
                || n_slot == 0
                || n_out == 0
            {
                return Err("fight_nnue: FNN3 header contains a zero dimension".into());
            }
            let (combat_relic, global_drop, keep_kind) = read_meta(&mut r, vocab)?;
            let id = r.f32s(vocab * d)?;
            let aux = r.f32s(vocab * d)?;
            let kind = r.f32s(n_kind * d)?;
            let zone = r.f32s(n_zone * d)?;
            let slot = r.f32s(n_slot * d)?;
            let feat = r.f32s(n_kind * 2 * n_feat * d)?;
            let l2w = r.f32s(d * d)?;
            let l2b = r.f32s(d)?;
            let dim = n_grp * d_z;
            let proj_w = r.f32s(n_grp * d_z * d)?;
            let proj_b = r.f32s(dim)?;
            let lnw = r.f32s(dim)?;
            let lnb = r.f32s(dim)?;
            let mut heads = Vec::with_capacity(k_heads);
            for _ in 0..k_heads {
                let w1 = r.f32s(h_k * dim)?;
                let b1 = r.f32s(h_k)?;
                let w2 = r.f32s(n_out * h_k)?;
                let b2 = r.f32s(n_out)?;
                heads.push(EnsembleHead {
                    w1,
                    w1h: Vec::new(),
                    b1,
                    w2,
                    b2,
                });
            }
            if !r.0.is_empty() {
                return Err(format!("fight_nnue: {} bytes left over", r.0.len()));
            }
            let mut net = Self {
                d,
                h: h_k,
                d_z,
                vocab,
                n_kind,
                n_zone,
                n_slot,
                n_feat,
                n_out,
                n_grp,
                combat_relic,
                global_drop,
                keep_kind,
                id,
                aux,
                kind,
                zone,
                slot,
                feat,
                l2w,
                l2b,
                lnw,
                lnb,
                w1: Vec::new(),
                b1: Vec::new(),
                w2: Vec::new(),
                b2: Vec::new(),
                w3: Vec::new(),
                b3: Vec::new(),
                w1h: Vec::new(),
                proj_w,
                proj_b,
                heads,
                fmt,
                avx: false,
            };
            net.set_simd(true);
            return Ok(net);
        }

        let fold = fmt == Format::Fnn2;
        let mut hd = [0usize; 9];
        for x in &mut hd {
            *x = r.u32()? as usize;
        }
        let [d, h, vocab, n_kind, n_zone, n_slot, n_feat, n_out, n_enemy] = hd;
        if n_feat != TOK_FEATS {
            return Err(format!("fight_nnue: {n_feat} features, the frame has {TOK_FEATS}"));
        }
        let (combat_relic, global_drop, keep_kind) = read_meta(&mut r, vocab)?;
        let n_grp = 1 + n_enemy;
        let g = n_grp * d;
        let ln = if fold { h } else { g };
        let mut net = Self {
            d,
            h,
            d_z: 0,
            vocab,
            n_kind,
            n_zone,
            n_slot,
            n_feat,
            n_out,
            n_grp,
            combat_relic,
            global_drop,
            keep_kind,
            id: r.f32s(vocab * d)?,
            aux: r.f32s(vocab * d)?,
            kind: r.f32s(n_kind * d)?,
            zone: r.f32s(n_zone * d)?,
            slot: r.f32s(n_slot * d)?,
            feat: r.f32s(n_kind * 2 * n_feat * d)?,
            l2w: r.f32s(d * d)?,
            l2b: r.f32s(d)?,
            w1: if fold { r.f32s(h * g)? } else { Vec::new() },
            b1: if fold { r.f32s(h)? } else { Vec::new() },
            lnw: r.f32s(ln)?,
            lnb: r.f32s(ln)?,
            w2: Vec::new(),
            b2: Vec::new(),
            w3: Vec::new(),
            b3: Vec::new(),
            w1h: Vec::new(),
            proj_w: Vec::new(),
            proj_b: Vec::new(),
            heads: Vec::new(),
            fmt,
            avx: false,
        };
        if !fold {
            net.w1 = r.f32s(h * g)?;
            net.b1 = r.f32s(h)?;
        }
        net.w2 = r.f32s(h / 2 * h)?;
        net.b2 = r.f32s(h / 2)?;
        net.w3 = r.f32s(n_out * (h / 2))?;
        net.b3 = r.f32s(n_out)?;
        if !r.0.is_empty() {
            return Err(format!("fight_nnue: {} bytes left over", r.0.len()));
        }
        if fold {
            // [h][groups × d] (PyTorch) -> [group][h][d], each group's block contiguous.
            let mut w = vec![0f32; h * g];
            for gi in 0..n_grp {
                for j in 0..h {
                    w[(gi * h + j) * d..(gi * h + j + 1) * d]
                        .copy_from_slice(&net.w1[j * g + gi * d..j * g + (gi + 1) * d]);
                }
            }
            net.w1 = w;
        }
        net.set_simd(true);
        Ok(net)
    }

    /// True when the loaded weights are in `FNN3` format.
    #[must_use]
    pub fn is_fnn3(&self) -> bool {
        self.fmt == Format::Fnn3
    }

    /// Per-group projected dimension (`d_z` for `FNN3`, `0` for `FNN1`/`FNN2`).
    #[must_use]
    pub fn d_z(&self) -> usize {
        self.d_z
    }

    /// Number of accumulator groups.
    #[must_use]
    pub fn n_grp(&self) -> usize {
        self.n_grp
    }

    /// Number of ensemble heads (`1` for `FNN1`/`FNN2`, `k_heads` for `FNN3`).
    #[must_use]
    pub fn k_heads(&self) -> usize {
        match self.fmt {
            Format::Fnn3 => self.heads.len(),
            Format::Fnn1 | Format::Fnn2 => 1,
        }
    }

    /// The accumulator width (`n_grp * d` for `FNN1`, `h` for `FNN2`, `n_grp * d_z` for `FNN3`).
    #[must_use]
    pub fn acc_len(&self) -> usize {
        match self.fmt {
            Format::Fnn1 => self.n_grp * self.d,
            Format::Fnn2 => self.h,
            Format::Fnn3 => self.n_grp * self.d_z,
        }
    }

    /// A token vector's width (`d` for `FNN1`, `h` for `FNN2`, `d_z` for `FNN3`).
    #[must_use]
    pub fn vec_len(&self) -> usize {
        match self.fmt {
            Format::Fnn1 => self.d,
            Format::Fnn2 => self.h,
            Format::Fnn3 => self.d_z,
        }
    }

    /// Where a token's vector goes in the accumulator.
    fn acc_off(&self, t: &Tok) -> usize {
        match self.fmt {
            Format::Fnn1 => self.group(t) * self.d,
            Format::Fnn2 => 0,
            Format::Fnn3 => self.group(t) * self.d_z,
        }
    }

    /// A token's accumulator vector ([`Self::vec_len`] floats): its embedding, times its
    /// group's first-layer / projection block when folded (`FNN2`/`FNN3`).
    pub fn token_vec(&self, t: &Tok, out: &mut [f32]) {
        match self.fmt {
            Format::Fnn1 => {
                self.embed(t, out);
            }
            Format::Fnn2 => {
                let mut u = vec![0f32; self.d];
                self.embed(t, &mut u);
                let (h, d) = (self.h, self.d);
                let gi = self.group(t);
                let w = &self.w1[gi * h * d..(gi + 1) * h * d];
                for (j, o) in out.iter_mut().enumerate() {
                    *o = self.dot(&w[j * d..(j + 1) * d], &u);
                }
            }
            Format::Fnn3 => {
                let mut u = vec![0f32; self.d];
                self.embed(t, &mut u);
                let (d_z, d) = (self.d_z, self.d);
                let gi = self.group(t);
                let w = &self.proj_w[gi * d_z * d..(gi + 1) * d_z * d];
                for (j, o) in out.iter_mut().enumerate() {
                    *o = self.dot(&w[j * d..(j + 1) * d], &u);
                }
            }
        }
    }

    /// Force the plain kernels (for tests and timing).
    pub fn set_simd(&mut self, on: bool) {
        self.avx = on && has_avx2();
        #[cfg(target_arch = "x86_64")]
        if self.avx {
            match self.fmt {
                Format::Fnn1 => {
                    if self.w1h.is_empty() {
                        // SAFETY: `avx` implies F16C here (`has_avx2`).
                        self.w1h = unsafe { avx::to_f16(&self.w1) };
                    }
                }
                Format::Fnn2 => {}
                Format::Fnn3 => {
                    for head in &mut self.heads {
                        if head.w1h.is_empty() {
                            // SAFETY: `avx` implies F16C here (`has_avx2`).
                            head.w1h = unsafe { avx::to_f16(&head.w1) };
                        }
                    }
                }
            }
        }
    }

    /// The fight tokens of `frame` into `out` (cleared first), as `preprocess.py` builds them.
    pub fn tokens(&self, frame: &Frame, out: &mut Vec<Tok>) {
        let t0 = frame.tok_base;
        self.tokens_of(&frame.ti[t0 * TOK_INTS..], &frame.tf[t0 * TOK_FEATS..], out);
    }

    /// [`Self::tokens`] from the raw token ints (n × 5) and features (n × 22).
    pub fn tokens_of(&self, ti: &[i32], tf: &[f32], out: &mut Vec<Tok>) {
        out.clear();
        let n = ti.len() / TOK_INTS;
        let row = |j: usize| &ti[j * TOK_INTS..(j + 1) * TOK_INTS];
        // A creature's slot + 1, by token index.
        let slot = |j: usize| {
            let r = row(j);
            if r[0] == KIND_CREATURE {
                r[4] + 1
            } else {
                0
            }
        };
        for j in 0..n {
            let r = row(j);
            let kind = r[0];
            if !self.keep_kind[kind.clamp(0, 31) as usize] {
                continue;
            }
            if kind == KIND_RELIC && !(r[1] >= 0 && (r[1] as usize) < self.vocab && self.combat_relic[r[1] as usize]) {
                continue;
            }
            let own = r[3];
            let cr = kind == KIND_CREATURE;
            let g = kind == KIND_GLOBAL;
            let ow = if cr {
                r[4] + 1
            } else if own >= 0 && (own as usize) < n {
                slot(own as usize)
            } else {
                0
            };
            let mut f = [0f32; TOK_FEATS];
            for (d, s) in f.iter_mut().zip(&tf[j * TOK_FEATS..(j + 1) * TOK_FEATS]) {
                *d = if s.is_nan() { 0.0 } else { s.clamp(-65000.0, 65000.0) };
            }
            if g {
                for &c in &self.global_drop {
                    f[c] = 0.0;
                }
            }
            out.push(Tok {
                i: [kind, r[1], r[2], ow, if g || cr { 0 } else { r[4] }],
                f,
            });
        }
    }

    /// The accumulator group of a token:
    /// - `FNN1`/`FNN2`: 0 the player's side, 1.. enemy slots.
    /// - `FNN3`: 10-group zone-split mapping via [`token_group_v3`].
    #[must_use]
    pub fn group(&self, t: &Tok) -> usize {
        if self.fmt == Format::Fnn3 {
            return token_group_v3(t.i[0], t.i[2], t.i[3]).min(self.n_grp - 1);
        }
        let s = t.i[3];
        if s >= 2 {
            ((s - 1) as usize).min(self.n_grp - 1)
        } else {
            0
        }
    }

    /// One token's vector (`d` floats) into `u`.
    pub fn embed(&self, t: &Tok, u: &mut [f32]) {
        let d = self.d;
        fn row(tab: &[f32], d: usize, n: usize, x: i32) -> &[f32] {
            let j = x.clamp(0, n as i32 - 1) as usize;
            &tab[j * d..(j + 1) * d]
        }
        let row = |tab, n, x| row(tab, d, n, x);
        let k = t.i[0].clamp(0, self.n_kind as i32 - 1) as usize;
        let mut hv = vec![0f32; d];
        let (a, b, c, e, f) = (
            row(&self.id, self.vocab, t.i[1]),
            row(&self.aux, self.vocab, t.i[4]),
            row(&self.kind, self.n_kind, k as i32),
            row(&self.zone, self.n_zone, t.i[2]),
            row(&self.slot, self.n_slot, t.i[3]),
        );
        for j in 0..d {
            hv[j] = a[j] + b[j] + c[j] + e[j] + f[j];
        }
        // The feature map: x = [slog(f), f != 0] times the kind's (44 × d) matrix; zero features add nothing.
        let fk = &self.feat[k * 2 * self.n_feat * d..(k + 1) * 2 * self.n_feat * d];
        for (col, &v) in t.f.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let s = v.signum() * v.abs().ln_1p();
            self.axpy(s, &fk[col * d..(col + 1) * d], &mut hv);
            self.axpy(1.0, &fk[(self.n_feat + col) * d..(self.n_feat + col + 1) * d], &mut hv);
        }
        for x in &mut hv {
            *x = x.max(0.0);
        }
        self.matvec(&self.l2w, &self.l2b, &hv, u, true);
    }

    /// The outputs from the accumulators (`FNN3` returns the mean raw logits across heads).
    #[must_use]
    pub fn head(&self, acc: &[f32]) -> Out {
        match self.fmt {
            Format::Fnn1 => {
                let x = self.norm(acc);
                let mut y1 = vec![0f32; self.h];
                self.fc1(&[&x], &mut [&mut y1]);
                self.tail(&y1)
            }
            Format::Fnn2 => {
                let x: Vec<f32> = acc.iter().zip(&self.b1).map(|(a, b)| a + b).collect();
                let y1: Vec<f32> = self.norm(&x).into_iter().map(|v| v.max(0.0)).collect();
                self.tail(&y1)
            }
            Format::Fnn3 => self.fnn3_head_mean(acc),
        }
    }

    /// Per-head outputs from the accumulators (`1` element for `FNN1`/`FNN2`, `k_heads` for `FNN3`).
    #[must_use]
    pub fn head_heads(&self, acc: &[f32]) -> Vec<Out> {
        if self.fmt != Format::Fnn3 {
            return vec![self.head(acc)];
        }
        let mut z0_stack = [0f32; 1024];
        let mut z0_heap;
        let z0: &mut [f32] = if acc.len() <= z0_stack.len() {
            &mut z0_stack[..acc.len()]
        } else {
            z0_heap = vec![0f32; acc.len()];
            &mut z0_heap
        };
        self.fnn3_z0_into(acc, z0);

        let mut hk_stack = [0f32; 512];
        let mut hk_heap;
        let hk: &mut [f32] = if self.h <= hk_stack.len() {
            &mut hk_stack[..self.h]
        } else {
            hk_heap = vec![0f32; self.h];
            &mut hk_heap
        };

        let mut outs = Vec::with_capacity(self.heads.len());
        for head in &self.heads {
            self.fnn3_fc1(head, &[z0], &mut [hk]);
            let mut raw = vec![0f32; self.n_out];
            self.matvec(&head.w2, &head.b2, hk, &mut raw, false);
            outs.push(Out { raw });
        }
        outs
    }

    /// Ensemble LCB evaluation from accumulators.
    ///
    /// For `FNN1`/`FNN2`, `std = 0.0` and `lcb = mean = out.utility(pot_cost)`.
    #[must_use]
    pub fn head_lcb(&self, acc: &[f32], pot_cost: f64, beta: f64) -> LcbOut {
        self.head_lcb_by(acc, |raw| utility_raw(raw, pot_cost), beta)
    }

    /// [`Self::head_lcb`] with any per-head utility of the raw outputs (export
    /// order), e.g. the G2 boundary utility
    /// ([`crate::boundary_utility::BoundaryUtility::leaf_value_raw`]).
    #[must_use]
    pub fn head_lcb_by(&self, acc: &[f32], util: impl Fn(&[f32]) -> f64, beta: f64) -> LcbOut {
        if self.fmt != Format::Fnn3 {
            let out = self.head(acc);
            let mean = util(&out.raw);
            return LcbOut {
                mean,
                std: 0.0,
                lcb: mean,
                out,
            };
        }
        let mut z0_stack = [0f32; 1024];
        let mut z0_heap;
        let z0: &mut [f32] = if acc.len() <= z0_stack.len() {
            &mut z0_stack[..acc.len()]
        } else {
            z0_heap = vec![0f32; acc.len()];
            &mut z0_heap
        };
        self.fnn3_z0_into(acc, z0);

        let mut hk_stack = [0f32; 512];
        let mut hk_heap;
        let hk: &mut [f32] = if self.h <= hk_stack.len() {
            &mut hk_stack[..self.h]
        } else {
            hk_heap = vec![0f32; self.h];
            &mut hk_heap
        };

        let mut tmp_stack = [0f32; 128];
        let mut tmp_heap;
        let tmp: &mut [f32] = if self.n_out <= tmp_stack.len() {
            &mut tmp_stack[..self.n_out]
        } else {
            tmp_heap = vec![0f32; self.n_out];
            &mut tmp_heap
        };

        let k = self.heads.len();
        let mut mean_raw = vec![0f32; self.n_out];
        let mut utils_stack = [0f64; 16];
        let mut utils_heap;
        let utils: &mut [f64] = if k <= utils_stack.len() {
            &mut utils_stack[..k]
        } else {
            utils_heap = vec![0f64; k];
            &mut utils_heap
        };

        for (idx, head) in self.heads.iter().enumerate() {
            self.fnn3_fc1(head, &[z0], &mut [hk]);
            self.matvec(&head.w2, &head.b2, hk, tmp, false);
            for (dst, &src) in mean_raw.iter_mut().zip(tmp.iter()) {
                *dst += src;
            }
            utils[idx] = util(tmp);
        }

        let inv_k = 1.0 / k as f32;
        for v in &mut mean_raw {
            *v *= inv_k;
        }
        let mean = utils.iter().sum::<f64>() / k as f64;
        let (std, lcb) = if k > 1 {
            let var = utils.iter().map(|&u| (u - mean) * (u - mean)).sum::<f64>() / (k - 1) as f64;
            let s = var.sqrt();
            (s, mean - beta * s)
        } else {
            (0.0, mean)
        };
        LcbOut {
            mean,
            std,
            lcb,
            out: Out { raw: mean_raw },
        }
    }

    /// The outputs of several states at once: the first layer's weights are read once per batch.
    #[must_use]
    pub fn head_batch(&self, accs: &[&[f32]]) -> Vec<Out> {
        match self.fmt {
            Format::Fnn2 => accs.iter().map(|a| self.head(a)).collect(),
            Format::Fnn1 => {
                let mut outs = Vec::with_capacity(accs.len());
                for chunk in accs.chunks(BATCH) {
                    let xs: Vec<Vec<f32>> = chunk.iter().map(|a| self.norm(a)).collect();
                    let mut ys: Vec<Vec<f32>> = vec![vec![0f32; self.h]; chunk.len()];
                    {
                        let xr: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
                        let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(Vec::as_mut_slice).collect();
                        self.fc1(&xr, &mut yr);
                    }
                    outs.extend(ys.iter().map(|y| self.tail(y)));
                }
                outs
            }
            Format::Fnn3 => {
                let k = self.heads.len();
                let inv_k = 1.0 / k as f32;
                let mut outs = Vec::with_capacity(accs.len());
                let mut tmp = vec![0f32; self.n_out];
                for chunk in accs.chunks(BATCH) {
                    let z0s: Vec<Vec<f32>> = chunk
                        .iter()
                        .map(|a| {
                            let mut z = vec![0f32; a.len()];
                            self.fnn3_z0_into(a, &mut z);
                            z
                        })
                        .collect();
                    let mut ys: Vec<Vec<f32>> = vec![vec![0f32; self.h]; chunk.len()];
                    let mut raws: Vec<Vec<f32>> = vec![vec![0f32; self.n_out]; chunk.len()];
                    let zr: Vec<&[f32]> = z0s.iter().map(Vec::as_slice).collect();
                    for head in &self.heads {
                        {
                            let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(Vec::as_mut_slice).collect();
                            self.fnn3_fc1(head, &zr, &mut yr);
                        }
                        for (b, y) in ys.iter().enumerate() {
                            self.matvec(&head.w2, &head.b2, y, &mut tmp, false);
                            for (dst, &src) in raws[b].iter_mut().zip(&tmp) {
                                *dst += src;
                            }
                        }
                    }
                    for mut raw in raws {
                        for v in &mut raw {
                            *v *= inv_k;
                        }
                        outs.push(Out { raw });
                    }
                }
                outs
            }
        }
    }

    /// Batched ensemble LCB evaluation.
    #[must_use]
    pub fn head_lcb_batch(&self, accs: &[&[f32]], pot_cost: f64, beta: f64) -> Vec<LcbOut> {
        if self.fmt != Format::Fnn3 {
            return self
                .head_batch(accs)
                .into_iter()
                .map(|out| {
                    let mean = out.utility(pot_cost);
                    LcbOut {
                        mean,
                        std: 0.0,
                        lcb: mean,
                        out,
                    }
                })
                .collect();
        }
        let k = self.heads.len();
        let inv_k = 1.0 / k as f32;
        let mut outs = Vec::with_capacity(accs.len());
        let mut tmp = vec![0f32; self.n_out];
        for chunk in accs.chunks(BATCH) {
            let z0s: Vec<Vec<f32>> = chunk
                .iter()
                .map(|a| {
                    let mut z = vec![0f32; a.len()];
                    self.fnn3_z0_into(a, &mut z);
                    z
                })
                .collect();
            let mut ys: Vec<Vec<f32>> = vec![vec![0f32; self.h]; chunk.len()];
            let mut raws: Vec<Vec<f32>> = vec![vec![0f32; self.n_out]; chunk.len()];
            let mut utils: Vec<Vec<f64>> = vec![Vec::with_capacity(k); chunk.len()];
            let zr: Vec<&[f32]> = z0s.iter().map(Vec::as_slice).collect();
            for head in &self.heads {
                {
                    let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(Vec::as_mut_slice).collect();
                    self.fnn3_fc1(head, &zr, &mut yr);
                }
                for (b, y) in ys.iter().enumerate() {
                    self.matvec(&head.w2, &head.b2, y, &mut tmp, false);
                    for (dst, &src) in raws[b].iter_mut().zip(&tmp) {
                        *dst += src;
                    }
                    utils[b].push(utility_raw(&tmp, pot_cost));
                }
            }
            for (mut raw, u) in raws.into_iter().zip(utils) {
                for v in &mut raw {
                    *v *= inv_k;
                }
                let mean = u.iter().sum::<f64>() / k as f64;
                let (std, lcb) = if k > 1 {
                    let var = u.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (k - 1) as f64;
                    let s = var.sqrt();
                    (s, mean - beta * s)
                } else {
                    (0.0, mean)
                };
                outs.push(LcbOut {
                    mean,
                    std,
                    lcb,
                    out: Out { raw },
                });
            }
        }
        outs
    }

    fn fnn3_z0_into(&self, acc: &[f32], out: &mut [f32]) {
        let g = acc.len();
        let mut sum = 0f32;
        for j in 0..g {
            let v = acc[j] + self.proj_b[j];
            out[j] = v;
            sum += v;
        }
        let mean = sum / g as f32;
        let var = out.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / g as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for j in 0..g {
            let ln = (out[j] - mean) * inv * self.lnw[j] + self.lnb[j];
            out[j] = screlu(ln);
        }
    }

    fn fnn3_head_mean(&self, acc: &[f32]) -> Out {
        let mut z0_stack = [0f32; 1024];
        let mut z0_heap;
        let z0: &mut [f32] = if acc.len() <= z0_stack.len() {
            &mut z0_stack[..acc.len()]
        } else {
            z0_heap = vec![0f32; acc.len()];
            &mut z0_heap
        };
        self.fnn3_z0_into(acc, z0);

        let mut hk_stack = [0f32; 512];
        let mut hk_heap;
        let hk: &mut [f32] = if self.h <= hk_stack.len() {
            &mut hk_stack[..self.h]
        } else {
            hk_heap = vec![0f32; self.h];
            &mut hk_heap
        };

        let mut tmp_stack = [0f32; 128];
        let mut tmp_heap;
        let tmp: &mut [f32] = if self.n_out <= tmp_stack.len() {
            &mut tmp_stack[..self.n_out]
        } else {
            tmp_heap = vec![0f32; self.n_out];
            &mut tmp_heap
        };

        let mut raw = vec![0f32; self.n_out];
        for head in &self.heads {
            self.fnn3_fc1(head, &[z0], &mut [hk]);
            self.matvec(&head.w2, &head.b2, hk, tmp, false);
            for (dst, &src) in raw.iter_mut().zip(tmp.iter()) {
                *dst += src;
            }
        }
        let inv_k = 1.0 / self.heads.len() as f32;
        for v in &mut raw {
            *v *= inv_k;
        }
        Out { raw }
    }

    /// `FNN3` head first layer (`SCReLU(w1 @ z_0 + b1)`) for up to [`BATCH`] inputs.
    fn fnn3_fc1(&self, head: &EnsembleHead, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        let n = xs[0].len();
        let h_k = self.h;
        #[cfg(target_arch = "x86_64")]
        if self.avx && n % 8 == 0 && !head.w1h.is_empty() {
            // SAFETY: `avx` implies AVX2, FMA and F16C; `n` is a multiple of 8.
            unsafe {
                if xs.len() == 1 {
                    let mut t = [[0f32; 8]; 1];
                    let tiled = h_k & !7;
                    for j0 in (0..tiled).step_by(8) {
                        avx::tile_f16::<8, 1>(&head.w1h, n, j0, xs, &mut t);
                        for r in 0..8 {
                            ys[0][j0 + r] = screlu(t[0][r] + head.b1[j0 + r]);
                        }
                    }
                    for j in tiled..h_k {
                        let r = &head.w1[j * n..(j + 1) * n];
                        ys[0][j] = screlu(head.b1[j] + self.dot(r, xs[0]));
                    }
                } else {
                    let mut t = [[0f32; 4]; 2];
                    let tiled = h_k & !3;
                    for b0 in (0..xs.len()).step_by(2) {
                        let pair: [&[f32]; 2] = [xs[b0], xs[(b0 + 1).min(xs.len() - 1)]];
                        let nb = 2.min(xs.len() - b0);
                        for j0 in (0..tiled).step_by(4) {
                            avx::tile_f16::<4, 2>(&head.w1h, n, j0, &pair, &mut t);
                            for b in 0..nb {
                                for r in 0..4 {
                                    ys[b0 + b][j0 + r] = screlu(t[b][r] + head.b1[j0 + r]);
                                }
                            }
                        }
                        for j in tiled..h_k {
                            let r = &head.w1[j * n..(j + 1) * n];
                            for b in 0..nb {
                                ys[b0 + b][j] = screlu(head.b1[j] + self.dot(r, xs[b0 + b]));
                            }
                        }
                    }
                }
            }
            return;
        }
        for (x, y) in xs.iter().zip(ys.iter_mut()) {
            for (j, yv) in y.iter_mut().enumerate() {
                let r = &head.w1[j * n..(j + 1) * n];
                *yv = screlu(head.b1[j] + self.dot(r, x));
            }
        }
    }

    fn norm(&self, acc: &[f32]) -> Vec<f32> {
        let g = acc.len();
        let mean = acc.iter().sum::<f32>() / g as f32;
        let var = acc.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / g as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        (0..g).map(|j| (acc[j] - mean) * inv * self.lnw[j] + self.lnb[j]).collect()
    }

    /// The first layer (with ReLU) for up to [`BATCH`] inputs.
    fn fc1(&self, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        let n = xs[0].len();
        #[cfg(target_arch = "x86_64")]
        if self.avx && n % 8 == 0 && self.h % 8 == 0 {
            // SAFETY: `avx` implies AVX2, FMA and F16C; widths are multiples of 8.
            unsafe {
                if xs.len() == 1 {
                    let mut t = [[0f32; 8]; 1];
                    for j0 in (0..self.h).step_by(8) {
                        avx::tile_f16::<8, 1>(&self.w1h, n, j0, xs, &mut t);
                        for r in 0..8 {
                            ys[0][j0 + r] = (t[0][r] + self.b1[j0 + r]).max(0.0);
                        }
                    }
                } else {
                    let mut t = [[0f32; 4]; 2];
                    for b0 in (0..xs.len()).step_by(2) {
                        let pair: [&[f32]; 2] = [xs[b0], xs[(b0 + 1).min(xs.len() - 1)]];
                        for j0 in (0..self.h).step_by(4) {
                            avx::tile_f16::<4, 2>(&self.w1h, n, j0, &pair, &mut t);
                            for b in 0..2.min(xs.len() - b0) {
                                for r in 0..4 {
                                    ys[b0 + b][j0 + r] = (t[b][r] + self.b1[j0 + r]).max(0.0);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        for (x, y) in xs.iter().zip(ys.iter_mut()) {
            self.matvec(&self.w1, &self.b1, x, y, true);
        }
    }

    fn tail(&self, y1: &[f32]) -> Out {
        let mut y2 = vec![0f32; self.h / 2];
        self.matvec(&self.w2, &self.b2, y1, &mut y2, true);
        let mut raw = vec![0f32; self.n_out];
        self.matvec(&self.w3, &self.b3, &y2, &mut raw, false);
        Out { raw }
    }

    /// Add `sign` × each token's vector into its group of `acc`, the vectors through `cache`.
    pub fn accumulate(&self, toks: &[Tok], sign: f32, acc: &mut [f32], cache: &mut Cache) {
        let w = self.vec_len();
        for t in toks {
            let o = self.acc_off(t);
            let u = cache.get(self, t);
            self.axpy(sign, u, &mut acc[o..o + w]);
        }
    }

    /// Evaluate a token set from scratch (no cache).
    #[must_use]
    pub fn eval_tokens(&self, toks: &[Tok]) -> Out {
        let w = self.vec_len();
        let mut acc = vec![0f32; self.acc_len()];
        let mut u = vec![0f32; w];
        for t in toks {
            self.token_vec(t, &mut u);
            let o = self.acc_off(t);
            self.axpy(1.0, &u, &mut acc[o..o + w]);
        }
        self.head(&acc)
    }

    /// Evaluate a frame from scratch.
    #[must_use]
    pub fn eval(&self, frame: &Frame) -> Out {
        let mut toks = Vec::new();
        self.tokens(frame, &mut toks);
        self.eval_tokens(&toks)
    }

    /// Evaluate a token set with `cache` and return ensemble LCB statistics.
    #[must_use]
    pub fn eval_tokens_lcb(&self, toks: &[Tok], cache: &mut Cache, pot_cost: f64, beta: f64) -> LcbOut {
        let mut acc = vec![0f32; self.acc_len()];
        self.accumulate(toks, 1.0, &mut acc, cache);
        self.head_lcb(&acc, pot_cost, beta)
    }

    /// Evaluate a frame with `cache` and return ensemble LCB statistics.
    #[must_use]
    pub fn eval_lcb(&self, frame: &Frame, cache: &mut Cache, pot_cost: f64, beta: f64) -> LcbOut {
        let mut toks = Vec::new();
        self.tokens(frame, &mut toks);
        self.eval_tokens_lcb(&toks, cache, pot_cost, beta)
    }

    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.avx {
            // SAFETY: `avx` is set only when the CPU has AVX2 and FMA.
            unsafe { avx::axpy(a, x, y) };
            return;
        }
        for (yv, xv) in y.iter_mut().zip(x) {
            *yv += a * xv;
        }
    }

    /// y = W x + b (W rows are outputs), then ReLU when `relu`.
    fn matvec(&self, w: &[f32], b: &[f32], x: &[f32], y: &mut [f32], relu: bool) {
        let n = x.len();
        #[cfg(target_arch = "x86_64")]
        if self.avx && n % 8 == 0 && y.len() >= 8 {
            let tiled = y.len() & !7;
            let mut t = [0f32; 8];
            // SAFETY: `avx` implies AVX2 and FMA; `n` is a multiple of 8.
            unsafe {
                for j0 in (0..tiled).step_by(8) {
                    avx::tile_f32::<8>(w, n, j0, x, &mut t);
                    for r in 0..8 {
                        let s = b[j0 + r] + t[r];
                        y[j0 + r] = if relu { s.max(0.0) } else { s };
                    }
                }
            }
            for j in tiled..y.len() {
                let r = &w[j * n..(j + 1) * n];
                let s = b[j] + self.dot(r, x);
                y[j] = if relu { s.max(0.0) } else { s };
            }
            return;
        }
        for (j, yv) in y.iter_mut().enumerate() {
            let r = &w[j * n..(j + 1) * n];
            let s = b[j] + self.dot(r, x);
            *yv = if relu { s.max(0.0) } else { s };
        }
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx {
            // SAFETY: as in `axpy`.
            return unsafe { avx::dot(a, b) };
        }
        let mut s = [0f32; 8];
        let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
        let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
        for (x, y) in ac.zip(bc) {
            for k in 0..8 {
                s[k] += x[k] * y[k];
            }
        }
        s.iter().sum::<f32>() + tail
    }
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), s3);
            i += 32;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        let mut buf = [0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), s);
        let mut t: f32 = buf.iter().sum();
        while i < n {
            t += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        t
    }

    /// f32 -> IEEE half bits (round to nearest even).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn to_f16(w: &[f32]) -> Vec<u16> {
        let mut out = vec![0u16; w.len()];
        let mut i = 0;
        while i + 8 <= w.len() {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(w.as_ptr().add(i)));
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast(), h);
            i += 8;
        }
        while i < w.len() {
            let mut b = [0f32; 8];
            b[0] = w[i];
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(b.as_ptr()));
            let mut o = [0u16; 8];
            _mm_storeu_si128(o.as_mut_ptr().cast(), h);
            out[i] = o[0];
            i += 1;
        }
        out
    }

    /// Rows `j0..j0 + R` of `w` (half floats, `n` wide) times each of `B` inputs into `y[b][j]`,
    /// `R × B` independent FMA chains so the loop is not bound by FMA latency.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn tile_f16<const R: usize, const B: usize>(
        w: &[u16],
        n: usize,
        j0: usize,
        xs: &[&[f32]],
        y: &mut [[f32; R]; B],
    ) {
        let mut acc = [[_mm256_setzero_ps(); B]; R];
        let pw = w.as_ptr().add(j0 * n);
        let mut i = 0;
        while i + 8 <= n {
            let mut xv = [_mm256_setzero_ps(); B];
            for b in 0..B {
                xv[b] = _mm256_loadu_ps(xs[b].as_ptr().add(i));
            }
            for r in 0..R {
                let wv = _mm256_cvtph_ps(_mm_loadu_si128(pw.add(r * n + i).cast()));
                for b in 0..B {
                    acc[r][b] = _mm256_fmadd_ps(wv, xv[b], acc[r][b]);
                }
            }
            i += 8;
        }
        for r in 0..R {
            for b in 0..B {
                y[b][r] = hsum(acc[r][b]);
            }
        }
    }

    /// Rows `j0..j0 + R` of `w` (`f32`, `n` wide, `n % 8 == 0`) times `x` into `y[0..R]`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tile_f32<const R: usize>(w: &[f32], n: usize, j0: usize, x: &[f32], y: &mut [f32; R]) {
        let mut acc = [_mm256_setzero_ps(); R];
        let pw = w.as_ptr().add(j0 * n);
        let px = x.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(px.add(i));
            for r in 0..R {
                let wv = _mm256_loadu_ps(pw.add(r * n + i));
                acc[r] = _mm256_fmadd_ps(wv, xv, acc[r]);
            }
            i += 8;
        }
        for r in 0..R {
            y[r] = hsum(acc[r]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let (px, py) = (x.as_ptr(), y.as_mut_ptr());
        let av = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(py.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(px.add(i)), _mm256_loadu_ps(py.add(i))));
            i += 8;
        }
        while i < n {
            *py.add(i) += a * *px.add(i);
            i += 1;
        }
    }
}

/// FxHash over the token key.
#[derive(Default)]
pub struct FxHasher(u64);
impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

type Key = [u32; TOK_INTS + TOK_FEATS];

/// Token vectors already computed, by token. Cleared when it passes `cap` entries.
pub struct Cache {
    map: HashMap<Key, Box<[f32]>, BuildHasherDefault<FxHasher>>,
    cap: usize,
    pub hits: u64,
    pub misses: u64,
}

impl Cache {
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::default(),
            cap,
            hits: 0,
            misses: 0,
        }
    }

    /// The vector of `t`.
    pub fn get(&mut self, net: &Net, t: &Tok) -> &[f32] {
        let k = t.key();
        if self.map.contains_key(&k) {
            self.hits += 1;
        } else {
            self.misses += 1;
            if self.map.len() >= self.cap {
                self.map.clear();
            }
            let mut u = vec![0f32; net.vec_len()].into_boxed_slice();
            net.token_vec(t, &mut u);
            self.map.insert(k, u);
        }
        &self.map[&k]
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// A state's accumulators, moved to the next state by the token difference.
#[derive(Clone)]
pub struct Inc {
    /// The current tokens, sorted by key.
    toks: Vec<(Key, Tok)>,
    pub acc: Vec<f32>,
}

impl Inc {
    /// The accumulators of `toks`.
    pub fn new(net: &Net, toks: &[Tok], cache: &mut Cache) -> Self {
        let mut acc = vec![0f32; net.acc_len()];
        net.accumulate(toks, 1.0, &mut acc, cache);
        let mut ts: Vec<(Key, Tok)> = toks.iter().map(|t| (t.key(), *t)).collect();
        ts.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Self { toks: ts, acc }
    }

    /// Move to `toks`: subtract the tokens that left, add the new ones. Returns the number changed.
    pub fn update(&mut self, net: &Net, toks: &[Tok], cache: &mut Cache) -> usize {
        let mut nt: Vec<(Key, Tok)> = toks.iter().map(|t| (t.key(), *t)).collect();
        nt.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let (mut i, mut j, mut changed) = (0, 0, 0);
        let w = net.vec_len();
        while i < self.toks.len() || j < nt.len() {
            let ord = match (self.toks.get(i), nt.get(j)) {
                (Some(a), Some(b)) => a.0.cmp(&b.0),
                (Some(_), None) => std::cmp::Ordering::Less,
                _ => std::cmp::Ordering::Greater,
            };
            let (t, sign) = match ord {
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                    continue;
                }
                std::cmp::Ordering::Less => {
                    i += 1;
                    (&self.toks[i - 1].1, -1.0)
                }
                std::cmp::Ordering::Greater => {
                    j += 1;
                    (&nt[j - 1].1, 1.0)
                }
            };
            let o = net.acc_off(t);
            let u = cache.get(net, t);
            net.axpy(sign, u, &mut self.acc[o..o + w]);
            changed += 1;
        }
        self.toks = nt;
        changed
    }

    /// The outputs at the current state.
    #[must_use]
    pub fn out(&self, net: &Net) -> Out {
        net.head(&self.acc)
    }

    /// The ensemble LCB outputs at the current state.
    #[must_use]
    pub fn out_lcb(&self, net: &Net, pot_cost: f64, beta: f64) -> LcbOut {
        net.head_lcb(&self.acc, pot_cost, beta)
    }
}

/// The batch width of [`Net::head_batch`].
pub const BATCH: usize = 8;

/// The weights' default place under the data root.
pub const NET_RELPATH: &str = "data/alphadefect/fight_nnue.bin";

#[cfg(test)]
mod tests {
    #[test]
    fn hp_weight_keeps_legacy_bits_and_blends_dedicated_win() {
        let out = Out { raw: (0..7 + 2 * N_BIN).map(|i| (i % 7) as f32 - 2.0).collect() };
        let cost = 0.125;
        let legacy = crate::segment::utility(&out, cost);
        let default = crate::segment::NetCfg::default().hp_weight;
        assert_eq!(weighted_utility_raw(&out.raw, cost, default).to_bits(), legacy.to_bits());
        assert_eq!(weighted_utility_raw(&out.raw, 0.0, 0.0), f64::from(out.win()));
        let w = 0.2_f32;
        let potion_charge = f64::from(out.hp_frac()) - legacy;
        let expected = (1.0 - f64::from(w)) * f64::from(out.win())
            + f64::from(w) * f64::from(out.hp_frac()) - potion_charge;
        assert!((weighted_utility_raw(&out.raw, cost, w) - expected).abs() < 1e-12);
    }

    use super::*;

    /// A small random net image (`d` = `h` = 16).
    fn image(fold: bool, seed: u64) -> Vec<u8> {
        let (d, h, vocab, nk, nz, ns, nf, no, ne) = (16usize, 16usize, 64, 18, 20, 8, TOK_FEATS, 51, 5);
        let mut s = seed;
        let mut rnd = move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
        };
        let mut b = Vec::new();
        b.extend_from_slice(if fold { b"FNN2" } else { b"FNN1" });
        for x in [d, h, vocab, nk, nz, ns, nf, no, ne] {
            b.extend_from_slice(&(x as u32).to_le_bytes());
        }
        for list in [&[3u32, 7][..], &[0, 1, 2][..], &[1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 15][..]] {
            b.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for x in list {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        let g = (1 + ne) * d;
        let ln = if fold { h } else { g };
        let mut sizes = vec![vocab * d, vocab * d, nk * d, nz * d, ns * d, nk * 2 * nf * d, d * d, d];
        if fold {
            sizes.extend([h * g, h, ln, ln]);
        } else {
            sizes.extend([ln, ln, h * g, h]);
        }
        sizes.extend([h / 2 * h, h / 2, no * (h / 2), no]);
        for n in sizes {
            for _ in 0..n {
                b.extend_from_slice(&(rnd()).to_le_bytes());
            }
        }
        b
    }

    fn frame_rows(seed: u32) -> (Vec<i32>, Vec<f32>) {
        // global, player, two enemies, a power on enemy 2, cards, a combat and a non-combat relic, a map node.
        let rows: Vec<[i32; 5]> = vec![
            [1, 0, 0, -1, 9],
            [2, 1, 1, -1, 0],
            [2, 11, 2, -1, 1],
            [2, 12, 2, -1, 2],
            [3, 20, 0, 3, 0],
            [4, 30 + (seed % 3) as i32, 3, 1, 5],
            [4, 31, 4, 1, 0],
            [5, 3, 0, 1, 0],
            [5, 9, 0, 1, 0],
            [8, 40, 0, -1, 0],
        ];
        let mut ti = Vec::new();
        let mut tf = Vec::new();
        for (j, r) in rows.iter().enumerate() {
            ti.extend_from_slice(r);
            for c in 0..TOK_FEATS {
                tf.push(if (j + c + seed as usize) % 5 == 0 { (j * 7 + c) as f32 - 3.0 } else { 0.0 });
            }
        }
        (ti, tf)
    }

    #[test]
    fn tokens_follow_preprocess() {
        let net = Net::from_bytes(&image(false, 1)).unwrap();
        let (ti, tf) = frame_rows(0);
        let mut t = Vec::new();
        net.tokens_of(&ti, &tf, &mut t);
        // Kept: global, 3 creatures, power, 2 cards, the combat relic (id 3); dropped: relic 9, map node.
        assert_eq!(t.len(), 8);
        assert_eq!(t[0].i, [1, 0, 0, 0, 0], "global: aux zeroed");
        assert!(t[0].f[..3].iter().all(|&x| x == 0.0), "global: dropped columns zeroed");
        assert_eq!(t[2].i[3], 2, "enemy creature: owner = its slot + 1");
        assert_eq!(t[4].i[3], 3, "power: owner = its creature's slot + 1");
        assert_eq!(net.group(&t[4]), 2);
        assert_eq!(t[7].i[1], 3);
    }

    #[test]
    fn incremental_matches_full() {
        for fold in [false, true] {
            let net = Net::from_bytes(&image(fold, 2)).unwrap();
            let mut cache = Cache::new(4);
            let mut toks = Vec::new();
            let (ti, tf) = frame_rows(0);
            net.tokens_of(&ti, &tf, &mut toks);
            let mut inc = Inc::new(&net, &toks, &mut cache);
            for s in 1..6 {
                let (ti, tf) = frame_rows(s);
                net.tokens_of(&ti, &tf, &mut toks);
                inc.update(&net, &toks, &mut cache);
                let (a, b) = (inc.out(&net).raw, net.eval_tokens(&toks).raw);
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() < 1e-4, "fold {fold}: {x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn simd_and_batch_match_plain() {
        for fold in [false, true] {
            let mut net = Net::from_bytes(&image(fold, 3)).unwrap();
            let (ti, tf) = frame_rows(1);
            let mut toks = Vec::new();
            net.tokens_of(&ti, &tf, &mut toks);
            net.set_simd(false);
            let want = net.eval_tokens(&toks).raw;
            net.set_simd(true);
            let got = net.eval_tokens(&toks).raw;
            let mut acc = vec![0f32; net.acc_len()];
            net.accumulate(&toks, 1.0, &mut acc, &mut Cache::new(64));
            let batch = net.head_batch(&[&acc, &acc, &acc]);
            for o in std::iter::once(&got).chain(batch.iter().map(|o| &o.raw)) {
                for (x, y) in o.iter().zip(&want) {
                    assert!((x - y).abs() < 1e-2, "fold {fold}: {x} vs {y}");
                }
            }
        }
    }

    struct RefFnn3 {
        d: usize,
        d_z: usize,
        n_grp: usize,
        k_heads: usize,
        h_k: usize,
        vocab: usize,
        n_kind: usize,
        n_zone: usize,
        n_slot: usize,
        n_feat: usize,
        n_out: usize,
        id: Vec<f32>,
        aux: Vec<f32>,
        kind: Vec<f32>,
        zone: Vec<f32>,
        slot: Vec<f32>,
        feat: Vec<f32>,
        l2w: Vec<f32>,
        l2b: Vec<f32>,
        proj_w: Vec<f32>,
        proj_b: Vec<f32>,
        lnw: Vec<f32>,
        lnb: Vec<f32>,
        heads: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>,
    }

    impl RefFnn3 {
        fn eval_heads(&self, toks: &[Tok]) -> Vec<Out> {
            let d = self.d;
            let d_z = self.d_z;
            let dim = self.n_grp * d_z;
            let mut acc = vec![0f32; dim];

            fn row<'a>(tab: &'a [f32], n: usize, x: i32, d: usize) -> &'a [f32] {
                let j = x.clamp(0, n as i32 - 1) as usize;
                &tab[j * d..(j + 1) * d]
            }
            for t in toks {
                let k = t.i[0].clamp(0, self.n_kind as i32 - 1) as usize;
                let mut hv = vec![0f32; d];
                let a = row(&self.id, self.vocab, t.i[1], d);
                let b = row(&self.aux, self.vocab, t.i[4], d);
                let c = row(&self.kind, self.n_kind, k as i32, d);
                let e = row(&self.zone, self.n_zone, t.i[2], d);
                let f = row(&self.slot, self.n_slot, t.i[3], d);
                for j in 0..d {
                    hv[j] = a[j] + b[j] + c[j] + e[j] + f[j];
                }
                let fk = &self.feat[k * 2 * self.n_feat * d..(k + 1) * 2 * self.n_feat * d];
                for (col, &val) in t.f.iter().enumerate() {
                    if val == 0.0 {
                        continue;
                    }
                    let s = val.signum() * val.abs().ln_1p();
                    for j in 0..d {
                        hv[j] += s * fk[col * d + j] + fk[(self.n_feat + col) * d + j];
                    }
                }
                for x in &mut hv {
                    *x = x.max(0.0);
                }
                let mut u = vec![0f32; d];
                for j in 0..d {
                    let mut s = self.l2b[j];
                    for i in 0..d {
                        s += self.l2w[j * d + i] * hv[i];
                    }
                    u[j] = s.max(0.0);
                }
                let g = token_group_v3(t.i[0], t.i[2], t.i[3]).min(self.n_grp - 1);
                let pw = &self.proj_w[g * d_z * d..(g + 1) * d_z * d];
                for j in 0..d_z {
                    let mut s = 0f32;
                    for i in 0..d {
                        s += pw[j * d + i] * u[i];
                    }
                    acc[g * d_z + j] += s;
                }
            }

            for j in 0..dim {
                acc[j] += self.proj_b[j];
            }
            let mean = acc.iter().sum::<f32>() / dim as f32;
            let var = acc.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            let z0: Vec<f32> = (0..dim)
                .map(|j| {
                    let ln = (acc[j] - mean) * inv * self.lnw[j] + self.lnb[j];
                    ln.clamp(0.0, 1.0).powi(2)
                })
                .collect();

            let mut outs = Vec::with_capacity(self.k_heads);
            for (w1, b1, w2, b2) in &self.heads {
                let mut hk = vec![0f32; self.h_k];
                for j in 0..self.h_k {
                    let mut s = b1[j];
                    for i in 0..dim {
                        s += w1[j * dim + i] * z0[i];
                    }
                    hk[j] = s.clamp(0.0, 1.0).powi(2);
                }
                let mut raw = vec![0f32; self.n_out];
                for j in 0..self.n_out {
                    let mut s = b2[j];
                    for i in 0..self.h_k {
                        s += w2[j * self.h_k + i] * hk[i];
                    }
                    raw[j] = s;
                }
                outs.push(Out { raw });
            }
            outs
        }
    }

    fn image_fnn3(
        d: usize,
        d_z: usize,
        n_grp: usize,
        k_heads: usize,
        h_k: usize,
        seed: u64,
        identical_heads: bool,
    ) -> (Vec<u8>, RefFnn3) {
        let (vocab, nk, nz, ns, nf, no) = (64usize, 18usize, 20usize, 8usize, TOK_FEATS, 51usize);
        let mut s = seed;
        let mut rnd = move || -> f32 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
        };
        let mut gen = |n: usize| -> Vec<f32> { (0..n).map(|_| rnd()).collect() };

        let id = gen(vocab * d);
        let aux = gen(vocab * d);
        let kind = gen(nk * d);
        let zone = gen(nz * d);
        let slot = gen(ns * d);
        let feat = gen(nk * 2 * nf * d);
        let l2w = gen(d * d);
        let l2b = gen(d);
        let dim = n_grp * d_z;
        let proj_w = gen(n_grp * d_z * d);
        let proj_b = gen(dim);
        let lnw: Vec<f32> = gen(dim).into_iter().map(|v| 1.0 + v).collect();
        let lnb = gen(dim);

        let mut heads = Vec::with_capacity(k_heads);
        let base_head = (gen(h_k * dim), gen(h_k), gen(no * h_k), gen(no));
        for k in 0..k_heads {
            if identical_heads {
                heads.push(base_head.clone());
            } else if k == 0 {
                heads.push(base_head.clone());
            } else {
                heads.push((gen(h_k * dim), gen(h_k), gen(no * h_k), gen(no)));
            }
        }

        let mut b = Vec::new();
        b.extend_from_slice(b"FNN3");
        for x in [d, d_z, n_grp, k_heads, h_k, vocab, nk, nz, ns, nf, no] {
            b.extend_from_slice(&(x as u32).to_le_bytes());
        }
        // n_relic + i32[], n_drop + u32[], n_keep + u32[]
        let relics: &[i32] = &[3, 7, 15];
        b.extend_from_slice(&(relics.len() as u32).to_le_bytes());
        for &x in relics {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let drops: &[u32] = &[0, 1, 2];
        b.extend_from_slice(&(drops.len() as u32).to_le_bytes());
        for &x in drops {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let keeps: &[u32] = &[1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 15];
        b.extend_from_slice(&(keeps.len() as u32).to_le_bytes());
        for &x in keeps {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let push_f32s = |buf: &mut Vec<u8>, xs: &[f32]| {
            for &x in xs {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        push_f32s(&mut b, &id);
        push_f32s(&mut b, &aux);
        push_f32s(&mut b, &kind);
        push_f32s(&mut b, &zone);
        push_f32s(&mut b, &slot);
        push_f32s(&mut b, &feat);
        push_f32s(&mut b, &l2w);
        push_f32s(&mut b, &l2b);
        push_f32s(&mut b, &proj_w);
        push_f32s(&mut b, &proj_b);
        push_f32s(&mut b, &lnw);
        push_f32s(&mut b, &lnb);
        for (w1, b1, w2, b2) in &heads {
            push_f32s(&mut b, w1);
            push_f32s(&mut b, b1);
            push_f32s(&mut b, w2);
            push_f32s(&mut b, b2);
        }

        let rf = RefFnn3 {
            d,
            d_z,
            n_grp,
            k_heads,
            h_k,
            vocab,
            n_kind: nk,
            n_zone: nz,
            n_slot: ns,
            n_feat: nf,
            n_out: no,
            id,
            aux,
            kind,
            zone,
            slot,
            feat,
            l2w,
            l2b,
            proj_w,
            proj_b,
            lnw,
            lnb,
            heads,
        };
        (b, rf)
    }

    fn rich_frame_rows(seed: u32) -> (Vec<i32>, Vec<f32>) {
        // Covers all 10 FNN3 groups:
        // 0: global, player creature, player power, card in unknown zone
        // 1: hand card, play card, selected card in hand
        // 2: draw card, draw-top-1..3 cards
        // 3: discard card, exhaust card
        // 4: combat relic, potion
        // 5..9: enemies in creature slots 1..5 (owner slots 2..6) + enemy power
        let rows: Vec<[i32; 5]> = vec![
            [1, 0, 0, -1, 9],                         // global -> grp 0
            [2, 1, 1, -1, 0],                         // player (ow=1) -> grp 0
            [2, 11, 2, -1, 1],                        // enemy 0 (ow=2) -> grp 5
            [2, 12, 2, -1, 2],                        // enemy 1 (ow=3) -> grp 6
            [2, 13, 2, -1, 3],                        // enemy 2 (ow=4) -> grp 7
            [2, 14, 2, -1, 4],                        // enemy 3 (ow=5) -> grp 8
            [2, 15, 2, -1, 5],                        // enemy 4 (ow=6) -> grp 9
            [3, 20, 0, 1, 0],                         // player power (ow=1) -> grp 0
            [3, 21, 0, 3, 0],                         // enemy 1 power (ow=3) -> grp 6
            [4, 30 + (seed % 5) as i32, 3, 1, 5],     // hand card -> grp 1
            [4, 35, 9, 1, 2],                         // play card -> grp 1
            [13, 36, 3, 1, 1],                        // selected card in hand -> grp 1
            [4, 37, 4, 1, 0],                         // draw card -> grp 2
            [4, 38, 16, 1, 0],                        // draw top 1 -> grp 2
            [4, 39, 17, 1, 0],                        // draw top 2 -> grp 2
            [4, 40, 18, 1, 0],                        // draw top 3 -> grp 2
            [4, 41, 5, 1, 0],                         // discard card -> grp 3
            [4, 42, 6, 1, 0],                         // exhaust card -> grp 3
            [4, 43, 0, 1, 0],                         // card in other zone -> grp 0
            [5, 3, 0, 1, 0],                          // combat relic -> grp 4
            [6, 44, 0, 1, 0],                         // potion -> grp 4
            [5, 9, 0, 1, 0],                          // non-combat relic (dropped)
        ];
        let mut ti = Vec::new();
        let mut tf = Vec::new();
        for (j, r) in rows.iter().enumerate() {
            ti.extend_from_slice(r);
            for c in 0..TOK_FEATS {
                tf.push(if (j + c + seed as usize) % 4 == 0 {
                    ((j * 5 + c) as f32 - 6.0) * 0.75
                } else {
                    0.0
                });
            }
        }
        (ti, tf)
    }

    #[test]
    fn token_group_v3_mapping() {
        // Enemy slots >= 2 -> 5..=9 (clamped at 9), independent of kind/zone.
        assert_eq!(token_group_v3(2, 2, 2), 5);
        assert_eq!(token_group_v3(3, 0, 3), 6);
        assert_eq!(token_group_v3(4, 3, 4), 7);
        assert_eq!(token_group_v3(5, 0, 5), 8);
        assert_eq!(token_group_v3(2, 2, 6), 9);
        assert_eq!(token_group_v3(2, 2, 7), 9);
        assert_eq!(token_group_v3(2, 2, 99), 9);

        // Card (kind 4) and SelectedCard (kind 13) with slot < 2.
        for kind in [4, 13] {
            for slot in [0, 1] {
                for z in [3, 9] {
                    assert_eq!(token_group_v3(kind, z, slot), 1, "kind={kind} z={z} slot={slot}");
                }
                for z in [4, 16, 17, 18] {
                    assert_eq!(token_group_v3(kind, z, slot), 2, "kind={kind} z={z} slot={slot}");
                }
                for z in [5, 6] {
                    assert_eq!(token_group_v3(kind, z, slot), 3, "kind={kind} z={z} slot={slot}");
                }
                for z in [0, 1, 2, 7, 8, 10, 15, 19] {
                    assert_eq!(token_group_v3(kind, z, slot), 0, "kind={kind} z={z} slot={slot}");
                }
            }
        }

        // Relic (5) and Potion (6) with slot < 2 -> group 4.
        for kind in [5, 6] {
            for slot in [0, 1] {
                for z in [0, 1, 3, 5] {
                    assert_eq!(token_group_v3(kind, z, slot), 4);
                }
            }
        }

        // Everything else (Global 1, Player Creature 2, Player Power 3, others) -> group 0.
        for kind in [0, 1, 2, 3, 7, 10, 12, 15] {
            for slot in [0, 1] {
                for z in [0, 1, 3, 4, 5] {
                    assert_eq!(token_group_v3(kind, z, slot), 0);
                }
            }
        }
    }

    #[test]
    fn cascade_reranks_only_the_shortlist_in_each_world() {
        use crate::ad_search::{hdr, Eval};
        use crate::segment::{search_net, NetCfg};
        use fool_alphadefect_adapter::{Host, RunConfig};
        use std::cell::RefCell;

        struct Audit(RefCell<Vec<usize>>);
        impl Eval for Audit {
            fn eval(&self, frames: &[&Frame]) -> Result<Vec<(Vec<f64>, f64)>, String> {
                self.0.borrow_mut().push(frames.len());
                Ok(frames.iter().enumerate().map(|(i, f)| {
                    let n = f.header[hdr::NUM_ACTIONS] as usize;
                    (vec![1.0 / n as f64; n], 10.0 + i as f64)
                }).collect())
            }
        }

        let (mut host, mut rm) = Host::new_run(&RunConfig {
            seed: "CASCADE".into(), ascension: 10, ..RunConfig::default()
        }).unwrap();
        let mut f = host.observe(&mut rm, false).unwrap();
        for _ in 0..100 {
            if f.frame.header[hdr::IN_COMBAT] != 0 && f.choices.len() > 1 {
                break;
            }
            host.step(&mut rm, 0).unwrap();
            f = host.observe(&mut rm, true).unwrap();
        }
        assert_ne!(f.frame.header[hdr::IN_COMBAT], 0);
        let probs = vec![1.0 / f.choices.len() as f64; f.choices.len()];
        let net = Net::from_bytes(&image_fnn3(32, 16, 10, 4, 32, 42, false).0).unwrap();
        let audit = Audit(RefCell::default());
        let cfg = NetCfg { worlds: 2, ad_top_k: 1, ..NetCfg::default() };
        let (result, stats) = search_net(&host, &rm, &probs, &audit, &net, 42, &cfg).unwrap();
        assert!(result.screened > 2);
        assert_eq!(audit.0.borrow().iter().filter(|&&n| n > 1).copied().collect::<Vec<_>>(), [2, 2]);
        assert_eq!(stats.greedy_u, 10.0);
        assert_eq!(stats.best_u, 11.0);

        audit.0.borrow_mut().clear();
        let cfg = NetCfg { ad_top_k: 0, ..cfg };
        let (_, stats) = search_net(&host, &rm, &probs, &audit, &net, 42, &cfg).unwrap();
        assert!(audit.0.borrow().iter().all(|&n| n == 1));
        assert!(stats.best_u < 10.0);
    }

    #[test]
    fn fnn3_matches_naive_reference_f32_and_f16() {
        let (bytes, rf) = image_fnn3(32, 16, 10, 4, 32, 42, false);
        let mut net = Net::from_bytes(&bytes).unwrap();
        assert!(net.is_fnn3());
        assert_eq!(net.d_z(), 16);
        assert_eq!(net.n_grp(), 10);
        assert_eq!(net.k_heads(), 4);
        assert_eq!(net.vec_len(), 16);
        assert_eq!(net.acc_len(), 160);

        let (ti, tf) = rich_frame_rows(0);
        let mut toks = Vec::new();
        net.tokens_of(&ti, &tf, &mut toks);

        // Verify all 10 groups are populated by our test tokens.
        let mut seen = [false; 10];
        for t in &toks {
            seen[net.group(t)] = true;
        }
        assert!(seen.iter().all(|&x| x), "all 10 groups must be covered: {seen:?}");

        let ref_heads = rf.eval_heads(&toks);
        let pot_cost = 0.08;
        let beta = 0.75;
        let ref_utils: Vec<f64> = ref_heads.iter().map(|o| crate::segment::utility(o, pot_cost)).collect();
        let ref_mean = ref_utils.iter().sum::<f64>() / ref_utils.len() as f64;
        let ref_var = ref_utils.iter().map(|&u| (u - ref_mean).powi(2)).sum::<f64>() / (ref_utils.len() - 1) as f64;
        let ref_std = ref_var.sqrt();
        let ref_lcb = ref_mean - beta * ref_std;
        let mut ref_mean_raw = vec![0f32; rf.n_out];
        for h in &ref_heads {
            for (d, &s) in ref_mean_raw.iter_mut().zip(&h.raw) {
                *d += s / rf.k_heads as f32;
            }
        }

        // Plain f32 path must match naive reference within 1e-5.
        net.set_simd(false);
        let mut cache_f32 = Cache::new(256);
        let mut acc_f32 = vec![0f32; net.acc_len()];
        net.accumulate(&toks, 1.0, &mut acc_f32, &mut cache_f32);
        let got_heads_f32 = net.head_heads(&acc_f32);
        let mut max_head_diff_f32 = 0f32;
        for (gh, rh) in got_heads_f32.iter().zip(&ref_heads) {
            for (&g, &r) in gh.raw.iter().zip(&rh.raw) {
                max_head_diff_f32 = max_head_diff_f32.max((g - r).abs());
            }
        }
        assert!(
            max_head_diff_f32 < 1e-5,
            "FNN3 f32 head max diff {max_head_diff_f32} >= 1e-5"
        );
        let lcb_f32 = net.eval_tokens_lcb(&toks, &mut cache_f32, pot_cost, beta);
        let max_mean_diff_f32 = lcb_f32
            .out
            .raw
            .iter()
            .zip(&ref_mean_raw)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_mean_diff_f32 < 1e-5, "FNN3 f32 mean raw diff {max_mean_diff_f32}");
        assert!((lcb_f32.mean - ref_mean).abs() < 1e-5);
        assert!((lcb_f32.std - ref_std).abs() < 1e-5);
        assert!((lcb_f32.lcb - ref_lcb).abs() < 1e-5);

        // Optimized SIMD/f16 path must match naive reference within 1e-2.
        net.set_simd(true);
        let mut cache_simd = Cache::new(256);
        let mut acc_simd = vec![0f32; net.acc_len()];
        net.accumulate(&toks, 1.0, &mut acc_simd, &mut cache_simd);
        let got_heads_simd = net.head_heads(&acc_simd);
        let mut max_head_diff_simd = 0f32;
        for (gh, rh) in got_heads_simd.iter().zip(&ref_heads) {
            for (&g, &r) in gh.raw.iter().zip(&rh.raw) {
                max_head_diff_simd = max_head_diff_simd.max((g - r).abs());
            }
        }
        assert!(
            max_head_diff_simd < 1e-2,
            "FNN3 f16/SIMD head max diff {max_head_diff_simd} >= 1e-2"
        );

        let frame = Frame {
            ti: ti.clone(),
            tf: tf.clone(),
            ..Frame::default()
        };
        let lcb_simd = net.eval_lcb(&frame, &mut cache_simd, pot_cost, beta);
        let max_mean_diff_simd = lcb_simd
            .out
            .raw
            .iter()
            .zip(&ref_mean_raw)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_mean_diff_simd < 1e-2, "FNN3 SIMD mean raw diff {max_mean_diff_simd}");
        assert!((lcb_simd.mean - ref_mean).abs() < 1e-2);
        assert!((lcb_simd.std - ref_std).abs() < 1e-2);
        assert!((lcb_simd.lcb - ref_lcb).abs() < 1e-2);

        // Batch evaluation must match single-state evaluation.
        let batch_out = net.head_batch(&[&acc_simd, &acc_simd, &acc_simd]);
        let batch_lcb = net.head_lcb_batch(&[&acc_simd, &acc_simd, &acc_simd], pot_cost, beta);
        for (bo, bl) in batch_out.iter().zip(&batch_lcb) {
            for (&a, &b) in bo.raw.iter().zip(&lcb_simd.out.raw) {
                assert!((a - b).abs() < 1e-5, "batch head mismatch: {a} vs {b}");
            }
            for (&a, &b) in bl.out.raw.iter().zip(&lcb_simd.out.raw) {
                assert!((a - b).abs() < 1e-5, "batch lcb raw mismatch: {a} vs {b}");
            }
            assert!((bl.mean - lcb_simd.mean).abs() < 1e-12);
            assert!((bl.std - lcb_simd.std).abs() < 1e-12);
            assert!((bl.lcb - lcb_simd.lcb).abs() < 1e-12);
        }

        // Incremental updates must match scratch evaluation.
        let mut inc_cache = Cache::new(16);
        let mut inc = Inc::new(&net, &toks, &mut inc_cache);
        for s in 1..6 {
            let (ti_s, tf_s) = rich_frame_rows(s);
            net.tokens_of(&ti_s, &tf_s, &mut toks);
            inc.update(&net, &toks, &mut inc_cache);
            let a = inc.out_lcb(&net, pot_cost, beta);
            let b = net.eval_tokens_lcb(&toks, &mut cache_simd, pot_cost, beta);
            assert!((a.mean - b.mean).abs() < 1e-4);
            assert!((a.std - b.std).abs() < 1e-4);
            assert!((a.lcb - b.lcb).abs() < 1e-4);
            for (&x, &y) in a.out.raw.iter().zip(&b.out.raw) {
                assert!((x - y).abs() < 1e-4, "inc mismatch: {x} vs {y}");
            }
        }
    }

    #[test]
    fn fnn3_lcb_uncertainty_and_backwards_compat() {
        let (ti, tf) = rich_frame_rows(7);
        let frame = Frame {
            ti: ti.clone(),
            tf: tf.clone(),
            ..Frame::default()
        };
        let pot_cost = 0.05;
        let beta = 1.25;

        // Distinct heads -> std > 0 and lcb = mean - beta * std.
        let (bytes_diff, _) = image_fnn3(16, 16, 10, 4, 32, 101, false);
        let net_diff = Net::from_bytes(&bytes_diff).unwrap();
        let mut cache = Cache::new(128);
        let lcb_diff = net_diff.eval_lcb(&frame, &mut cache, pot_cost, beta);
        assert!(lcb_diff.std > 0.0, "expected positive std for distinct heads, got {}", lcb_diff.std);
        assert!(lcb_diff.lcb < lcb_diff.mean);
        assert!((lcb_diff.lcb - (lcb_diff.mean - beta * lcb_diff.std)).abs() < 1e-12);

        // Identical heads -> std == 0 and lcb == mean.
        let (bytes_same, _) = image_fnn3(16, 16, 10, 4, 32, 101, true);
        let net_same = Net::from_bytes(&bytes_same).unwrap();
        let mut cache_same = Cache::new(128);
        let lcb_same = net_same.eval_lcb(&frame, &mut cache_same, pot_cost, beta);
        assert!(lcb_same.std < 1e-12, "expected zero std for identical heads, got {}", lcb_same.std);
        assert!((lcb_same.lcb - lcb_same.mean).abs() < 1e-12);

        // Backwards compatibility: FNN1 and FNN2 via eval_lcb have std == 0 and lcb == mean == segment::utility.
        for fold in [false, true] {
            let net = Net::from_bytes(&image(fold, 19)).unwrap();
            assert!(!net.is_fnn3());
            assert_eq!(net.k_heads(), 1);
            let mut c = Cache::new(128);
            let lcb = net.eval_lcb(&frame, &mut c, pot_cost, beta);
            let want_u = crate::segment::utility(&lcb.out, pot_cost);
            assert_eq!(lcb.std, 0.0);
            assert_eq!(lcb.lcb, lcb.mean);
            // Bit-exact: segment::LeafEval ranks FNN1/FNN2 leaves exactly as before the LCB wiring.
            assert_eq!(lcb.mean, want_u, "fold {fold}");
        }
    }

    /// PyTorch `NNUE3` -> `export.py` -> [`Net::load`] parity on real AD frames.
    ///
    /// ```text
    /// OMP_NUM_THREADS=1 python experiments/advisor/fight_nnue/test_fnn3_parity.py /tmp/fnn3_parity
    /// FNN3_PARITY_BIN=/tmp/fnn3_parity.bin cargo +1.99.1 test --release --lib fnn3_pytorch_parity -- --nocapture
    /// ```
    ///
    /// Reads `<stem>.ref` next to the `.bin` (format in `test_fnn3_parity.py`). Skipped without the env var.
    #[test]
    fn fnn3_pytorch_parity() {
        let Ok(bin) = std::env::var("FNN3_PARITY_BIN") else {
            eprintln!("fnn3_pytorch_parity: FNN3_PARITY_BIN unset, skipped");
            return;
        };
        let bin = std::path::PathBuf::from(bin);
        let mut net = Net::load(&bin).expect("FNN3 parity net");
        assert!(net.is_fnn3());
        let b = std::fs::read(bin.with_extension("ref")).expect("FNN3 parity ref");
        assert_eq!(&b[..4], b"FN3P");
        let mut o = 4usize;
        let u32_at = |o: &mut usize| {
            let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v as usize
        };
        let (n, n_out, k) = (u32_at(&mut o), u32_at(&mut o), u32_at(&mut o));
        let f64_at = |b: &[u8], o: &mut usize| {
            let v = f64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let f32s_at = |b: &[u8], o: &mut usize, m: usize| -> Vec<f32> {
            let v = b[*o..*o + 4 * m].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            *o += 4 * m;
            v
        };
        let (pot_cost, beta) = (f64_at(&b, &mut o), f64_at(&b, &mut o));
        assert_eq!(k, net.k_heads());
        assert_eq!(n_out, net.n_out);
        struct Rec {
            frame: Frame,
            heads: Vec<f32>,
            mean_raw: Vec<f32>,
            u: [f64; 3],
        }
        let mut recs = Vec::with_capacity(n);
        for _ in 0..n {
            let nt = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
            o += 4;
            let ti: Vec<i32> = b[o..o + 4 * nt * TOK_INTS]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            o += 4 * nt * TOK_INTS;
            let tf = f32s_at(&b, &mut o, nt * TOK_FEATS);
            let heads = f32s_at(&b, &mut o, k * n_out);
            let mean_raw = f32s_at(&b, &mut o, n_out);
            let u = [f64_at(&b, &mut o), f64_at(&b, &mut o), f64_at(&b, &mut o)];
            recs.push(Rec {
                frame: Frame { ti, tf, ..Frame::default() },
                heads,
                mean_raw,
                u,
            });
        }
        assert_eq!(o, b.len(), "trailing bytes in the ref file");

        let mut all_ok = true;
        for simd in [false, true] {
            net.set_simd(simd);
            let mut cache = Cache::new(1 << 12);
            let (mut d_head, mut d_raw, mut d_mean, mut d_std, mut d_lcb) = (0f32, 0f32, 0f64, 0f64, 0f64);
            let mut toks = Vec::new();
            for r in &recs {
                net.tokens(&r.frame, &mut toks);
                let mut acc = vec![0f32; net.acc_len()];
                net.accumulate(&toks, 1.0, &mut acc, &mut cache);
                for (h, got) in net.head_heads(&acc).iter().enumerate() {
                    for (g, w) in got.raw.iter().zip(&r.heads[h * n_out..(h + 1) * n_out]) {
                        d_head = d_head.max((g - w).abs());
                    }
                }
                let l = net.eval_lcb(&r.frame, &mut cache, pot_cost, beta);
                for (g, w) in l.out.raw.iter().zip(&r.mean_raw) {
                    d_raw = d_raw.max((g - w).abs());
                }
                d_mean = d_mean.max((l.mean - r.u[0]).abs());
                d_std = d_std.max((l.std - r.u[1]).abs());
                d_lcb = d_lcb.max((l.lcb - r.u[2]).abs());
            }
            println!(
                "[FNN3 parity] simd={simd} avx={} n={n} K={k} | max_diff head_logits={d_head:.3e} mean_logits={d_raw:.3e} \
                 u_mean={d_mean:.3e} u_std={d_std:.3e} u_lcb={d_lcb:.3e}",
                net.avx
            );
            all_ok &= d_mean < 1e-3 && d_std < 1e-3 && d_lcb < 1e-3;
        }
        assert!(all_ok, "FNN3 PyTorch parity: a utility max_diff >= 1e-3 (see the lines above)");
    }

    #[test]
    fn fnn3_single_core_latency_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let iters = if cfg!(debug_assertions) { 200usize } else { 20_000usize };
        let (ti0, tf0) = rich_frame_rows(0);
        let (ti1, tf1) = rich_frame_rows(1);
        let frame0 = Frame {
            ti: ti0.clone(),
            tf: tf0.clone(),
            ..Frame::default()
        };

        for (label, d, d_z, h_k) in [
            ("d=64 d_z=32 (dim=320) K=4 h_k=128", 64usize, 32usize, 128usize),
            ("d=64 d_z=64 (dim=640) K=4 h_k=128", 64usize, 64usize, 128usize),
            // G1B spec head: dim = n_grp * d_z = 640, K = 4, h_k = 64 (d = 256 as in train.py's NNUE3 default).
            ("d=256 d_z=64 (dim=640) K=4 h_k=64 [G1B spec]", 256usize, 64usize, 64usize),
        ] {
            let (bytes, _) = image_fnn3(d, d_z, 10, 4, h_k, 777, false);
            let net = Net::from_bytes(&bytes).unwrap();
            let mut cache = Cache::new(1 << 16);
            let mut toks0 = Vec::new();
            let mut toks1 = Vec::new();
            net.tokens_of(&ti0, &tf0, &mut toks0);
            net.tokens_of(&ti1, &tf1, &mut toks1);

            let mut acc = vec![0f32; net.acc_len()];
            net.accumulate(&toks0, 1.0, &mut acc, &mut cache);
            let _ = net.eval_tokens_lcb(&toks1, &mut cache, 0.05, 0.5);

            // Warmup
            let mut sink = 0.0f64;
            for _ in 0..100 {
                sink += net.head_lcb(&acc, 0.05, 0.5).lcb;
            }

            let t0 = Instant::now();
            for _ in 0..iters {
                sink += f64::from(net.head(black_box(&acc)).raw[0]);
            }
            let head_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                sink += net.head_lcb(black_box(&acc), 0.05, 0.5).lcb;
            }
            let head_lcb_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let accs: [&[f32]; 8] = [&acc; 8];
            let batch_iters = (iters / 8).max(10);
            let t2 = Instant::now();
            for _ in 0..batch_iters {
                for o in net.head_lcb_batch(black_box(&accs), 0.05, 0.5) {
                    sink += o.lcb;
                }
            }
            let batch_us = t2.elapsed().as_secs_f64() * 1e6 / (batch_iters * 8) as f64;

            let t3 = Instant::now();
            for _ in 0..iters {
                sink += net.eval_lcb(black_box(&frame0), &mut cache, 0.05, 0.5).lcb;
            }
            let eval_lcb_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut inc = Inc::new(&net, &toks0, &mut cache);
            let t4 = Instant::now();
            for i in 0..iters {
                let ts = if i % 2 == 0 { &toks1 } else { &toks0 };
                inc.update(&net, black_box(ts), &mut cache);
                sink += inc.out_lcb(&net, 0.05, 0.5).lcb;
            }
            let inc_lcb_us = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "[FNN3 bench] {label} | avx={} | head={head_us:.2}us head_lcb={head_lcb_us:.2}us head_lcb_b8={batch_us:.2}us eval_lcb(warm)={eval_lcb_us:.2}us inc_lcb={inc_lcb_us:.2}us (sink={sink:.3})",
                net.avx
            );
            assert!(sink.is_finite());
        }
    }
}
