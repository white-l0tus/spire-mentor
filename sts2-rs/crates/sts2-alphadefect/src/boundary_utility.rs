//! G2: the combat-boundary utility `U_fight[pot_mask][hp_bin]`, the Rust side
//! of `experiments/advisor/fight_nnue/boundary_utility.py`.
//!
//! The fight net predicts the end-HP distribution `p_hp[0..22]` (0 = died,
//! 1..20 the 5% bins, 21 = full HP) and the potions still to be drunk
//! `p_pots[0..4]` (3 = "3 or more"). The run cares (to first order) only about
//! the post-combat `(hp_bin, pot_mask)`, so a leaf is valued by the exact
//! distributional dot product (`mode="dist"`):
//!
//! ```text
//! V(s) = Σ_b p_hp[b] · U[mask][b]
//!        − pessimism_pot · E[min(k, m)] · max(0, Σ_b p_hp[b] · dpot[mask][b])
//! ```
//!
//! with `k ~ p_pots`, `m = popcount(mask)`, and `mask` the leaf's *current*
//! belt (bit `i` = physical belt slot `i` holds a potion).
//!
//! Potion accounting: the potions drunk before the leaf are already priced by
//! their cleared mask bits, so no separate "spent" charge
//! ([`crate::segment::LeafEval`]'s `pot_cost` per potion drunk) may be added on
//! top. Only the net's expected *future* potions are charged.
//!
//! The final fight ([`BoundaryKind::Act3Boss2`], [`BoundaryUtility::act3_boss2`])
//! is pure survival: `U = [0, 1, …, 1]`, potions are worth 0, so a leaf's value
//! is exactly `P(win) = 1 − p_hp[0]`.
//!
//! Binary format (`G2UF`, little-endian, written by `export_u_table`):
//!
//! ```text
//! magic  b"G2UF"   (4 bytes)
//! u32    version (= 1)
//! u32    kind     (0 normal, 1 act_boss_full_heal, 2 act3_boss2)
//! u32    n_slots  (n_masks = 1 << n_slots)
//! u32    n_bins   (= 22)
//! f32    u     [n_masks][n_bins]   row-major, mask-major
//! f32    dpot  [n_masks][n_bins]
//! f32    c_rem [n_masks]
//! ```

use std::path::Path;

use crate::fight_nnue::N_BIN;

/// Potion-count bins of the fight net (`P(0)`, `P(1)`, `P(2)`, `P(3+)`).
pub const N_POT_BIN: usize = 4;
/// The most belt slots a table may cover (`boundary_utility.py::MAX_SLOTS`).
pub const MAX_SLOTS: u32 = 7;
/// The file magic.
pub const MAGIC: &[u8; 4] = b"G2UF";
/// The supported file version.
pub const VERSION: u32 = 1;

/// The net's raw outputs in export order: `win, hp[22], hp_last[22], pots[4], …`.
const RAW_HP: usize = 1;
const RAW_POTS: usize = 1 + 2 * N_BIN;

/// What the run is worth after the fight, by fight type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    /// Hallway / elite / Act 3 boss 1: the VNet at the end HP.
    Normal = 0,
    /// Act 1/2 boss: full heal after the fight (HP-flat survival bins).
    ActBossFullHeal = 1,
    /// The final fight: the run is won iff the fight is won.
    Act3Boss2 = 2,
}

impl BoundaryKind {
    fn from_code(c: u32) -> Option<Self> {
        match c {
            0 => Some(Self::Normal),
            1 => Some(Self::ActBossFullHeal),
            2 => Some(Self::Act3Boss2),
            _ => None,
        }
    }
}

/// `U_fight` for one fight, plus the per-potion marginals.
#[derive(Clone, PartialEq)]
pub struct BoundaryUtility {
    kind: BoundaryKind,
    n_slots: u32,
    /// `[n_masks][N_BIN]`.
    u: Vec<f32>,
    /// `[n_masks][N_BIN]`: mean drop of `U` from losing one held potion.
    dpot: Vec<f32>,
    /// `[n_masks]`: HP-agnostic mean marginal (`mode="flat"`; kept for parity).
    c_rem: Vec<f32>,
}

impl std::fmt::Debug for BoundaryUtility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundaryUtility")
            .field("kind", &self.kind)
            .field("n_slots", &self.n_slots)
            .finish_non_exhaustive()
    }
}

/// [`BoundaryUtility::lcb`]: the ensemble's per-head boundary utilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryLcb {
    pub mean: f64,
    /// Sample standard deviation across heads (`k − 1` denominator, `0` for one head).
    pub std: f64,
    /// `mean − beta · std`.
    pub lcb: f64,
}

/// Softmax in `f64` of `f32` logits (matches the Python reference bit-for-bit
/// up to `exp` rounding).
fn softmax64<const N: usize>(x: &[f32]) -> [f64; N] {
    debug_assert_eq!(x.len(), N);
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut e = [0f64; N];
    let mut s = 0f64;
    for (d, &v) in e.iter_mut().zip(x) {
        *d = (f64::from(v) - f64::from(m)).exp();
        s += *d;
    }
    for d in &mut e {
        *d /= s;
    }
    e
}

/// `E[min(k, m)]` for `k ~ p_pots` (the last bin is "that many or more").
#[must_use]
pub fn expected_future_pots(p_pots: &[f64], m: u32) -> f64 {
    p_pots.iter().enumerate().map(|(k, p)| p * (k as u32).min(m) as f64).sum()
}

/// The HP bin of an end HP: 0 = died, `hp ≥ max_hp` = 21, else the 5% bin
/// `1 + ⌊20 · hp / max_hp⌋` (the inverse of [`crate::fight_nnue::bin_frac`]).
#[must_use]
pub fn hp_bin(hp: i32, max_hp: i32) -> usize {
    if hp <= 0 {
        return 0;
    }
    let max_hp = max_hp.max(1);
    if hp >= max_hp {
        return N_BIN - 1;
    }
    let b = (20 * i64::from(hp)) / i64::from(max_hp) + 1;
    (b as usize).clamp(1, N_BIN - 2)
}

/// The belt mask of a fight state: bit `i` = physical belt slot `i` holds a
/// potion (`potion_slot_indices`; a fixture whose indices are out of sync with
/// `potions` falls back to the compact `0..len` slots).
#[must_use]
pub fn pot_mask(st: &sts2_core::CombatState) -> u32 {
    let p = &st.player;
    let n = p.potions.len();
    if p.potion_slot_indices.len() == n {
        p.potion_slot_indices
            .iter()
            .fold(0u32, |m, &i| if u32::from(i) < 32 { m | 1 << i } else { m })
    } else {
        (1u32 << n.min(31)) - 1
    }
}

impl BoundaryUtility {
    /// The final fight's table over [`MAX_SLOTS`] slots: `U[*] = [0, 1, …, 1]`,
    /// `dpot = 0`, `c_rem = 0` (pure `P(win)`, potions free).
    #[must_use]
    pub fn act3_boss2() -> Self {
        let n_masks = 1usize << MAX_SLOTS;
        let mut row = [1f32; N_BIN];
        row[0] = 0.0;
        Self {
            kind: BoundaryKind::Act3Boss2,
            n_slots: MAX_SLOTS,
            u: row.iter().copied().cycle().take(n_masks * N_BIN).collect(),
            dpot: vec![0.0; n_masks * N_BIN],
            c_rem: vec![0.0; n_masks],
        }
    }

    /// A table from its parts (`u`, `dpot`: `[1 << n_slots][22]` mask-major).
    ///
    /// # Errors
    ///
    /// Bad sizes, too many slots, or non-finite values.
    pub fn from_parts(kind: BoundaryKind, n_slots: u32, u: Vec<f32>, dpot: Vec<f32>, c_rem: Vec<f32>) -> Result<Self, String> {
        if n_slots > MAX_SLOTS {
            return Err(format!("G2UF: n_slots {n_slots} > {MAX_SLOTS}"));
        }
        let n_masks = 1usize << n_slots;
        if u.len() != n_masks * N_BIN || dpot.len() != n_masks * N_BIN || c_rem.len() != n_masks {
            return Err(format!(
                "G2UF: sizes u {} dpot {} c_rem {} for {n_masks} masks x {N_BIN} bins",
                u.len(),
                dpot.len(),
                c_rem.len()
            ));
        }
        if u.iter().chain(&dpot).chain(&c_rem).any(|v| !v.is_finite()) {
            return Err("G2UF: non-finite value".into());
        }
        Ok(Self { kind, n_slots, u, dpot, c_rem })
    }

    /// Parse a `G2UF` image.
    ///
    /// # Errors
    ///
    /// Bad magic, version, bin count, kind, size, or values.
    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 20 || &b[..4] != MAGIC {
            return Err("G2UF: bad magic".into());
        }
        let word = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().expect("4 bytes"));
        let (version, kind, n_slots, n_bins) = (word(0), word(1), word(2), word(3));
        if version != VERSION || n_bins as usize != N_BIN {
            return Err(format!("G2UF: unsupported v{version} / {n_bins} bins"));
        }
        let kind = BoundaryKind::from_code(kind).ok_or_else(|| format!("G2UF: unknown kind {kind}"))?;
        if n_slots > MAX_SLOTS {
            return Err(format!("G2UF: n_slots {n_slots} > {MAX_SLOTS}"));
        }
        let n_masks = 1usize << n_slots;
        let nf = n_masks * N_BIN;
        let want = 20 + 4 * (2 * nf + n_masks);
        if b.len() != want {
            return Err(format!("G2UF: {} bytes, want {want}", b.len()));
        }
        let floats = |off: usize, n: usize| -> Vec<f32> {
            b[off..off + 4 * n]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
                .collect()
        };
        let u = floats(20, nf);
        let dpot = floats(20 + 4 * nf, nf);
        let c_rem = floats(20 + 8 * nf, n_masks);
        Self::from_parts(kind, n_slots, u, dpot, c_rem)
    }

    /// Load a `G2UF` file.
    ///
    /// # Errors
    ///
    /// The file cannot be read or does not parse ([`Self::from_bytes`]).
    pub fn load(path: &Path) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&b).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The `G2UF` image of this table.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(20 + 4 * (self.u.len() + self.dpot.len() + self.c_rem.len()));
        b.extend_from_slice(MAGIC);
        for w in [VERSION, self.kind as u32, self.n_slots, N_BIN as u32] {
            b.extend_from_slice(&w.to_le_bytes());
        }
        for v in self.u.iter().chain(&self.dpot).chain(&self.c_rem) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[must_use]
    pub fn kind(&self) -> BoundaryKind {
        self.kind
    }

    #[must_use]
    pub fn n_slots(&self) -> u32 {
        self.n_slots
    }

    /// The table's row index of a belt mask: slots beyond the table are dropped.
    fn idx(&self, mask: u32) -> usize {
        (mask & ((1u32 << self.n_slots) - 1)) as usize
    }

    /// `U[mask][..]`.
    #[must_use]
    pub fn row(&self, mask: u32) -> &[f32] {
        let i = self.idx(mask) * N_BIN;
        &self.u[i..i + N_BIN]
    }

    /// `dpot[mask][..]`.
    #[must_use]
    pub fn dpot_row(&self, mask: u32) -> &[f32] {
        let i = self.idx(mask) * N_BIN;
        &self.dpot[i..i + N_BIN]
    }

    /// `c_rem[mask]` (`mode="flat"`).
    #[must_use]
    pub fn c_rem(&self, mask: u32) -> f32 {
        self.c_rem[self.idx(mask)]
    }

    /// The exact value of a settled fight: `U[mask][hp_bin]` (death = bin 0).
    /// For [`Self::act3_boss2`] a win is exactly `1.0`.
    #[must_use]
    pub fn terminal(&self, hp_bin: usize, mask: u32) -> f64 {
        f64::from(self.row(mask)[hp_bin.min(N_BIN - 1)])
    }

    /// `V(s)` from probabilities (`mode="dist"`); `mask` is the leaf's current
    /// belt (potions drunk before the leaf already cleared: no extra charge).
    #[must_use]
    pub fn leaf_value(&self, p_hp: &[f64], p_pots: &[f64], mask: u32, pessimism_pot: f32) -> f64 {
        debug_assert_eq!(p_hp.len(), N_BIN);
        debug_assert_eq!(p_pots.len(), N_POT_BIN);
        let v_hp: f64 = p_hp.iter().zip(self.row(mask)).map(|(p, &u)| p * f64::from(u)).sum();
        let m = (self.idx(mask) as u32).count_ones();
        if m == 0 || pessimism_pot == 0.0 {
            return v_hp;
        }
        let c: f64 = p_hp.iter().zip(self.dpot_row(mask)).map(|(p, &d)| p * f64::from(d)).sum();
        v_hp - f64::from(pessimism_pot) * expected_future_pots(p_pots, m) * c.max(0.0)
    }

    /// [`Self::leaf_value`] from logits (`hp_logits[22]`, `pot_logits[4]`).
    #[must_use]
    pub fn leaf_value_logits(&self, hp_logits: &[f32], pot_logits: &[f32], mask: u32, pessimism_pot: f32) -> f64 {
        let p_hp = softmax64::<N_BIN>(hp_logits);
        let p_pots = softmax64::<N_POT_BIN>(pot_logits);
        self.leaf_value(&p_hp, &p_pots, mask, pessimism_pot)
    }

    /// [`Self::leaf_value`] of one net output in export order
    /// ([`crate::fight_nnue::Out::raw`]).
    #[must_use]
    pub fn leaf_value_raw(&self, raw: &[f32], mask: u32, pessimism_pot: f32) -> f64 {
        self.leaf_value_logits(
            &raw[RAW_HP..RAW_HP + N_BIN],
            &raw[RAW_POTS..RAW_POTS + N_POT_BIN],
            mask,
            pessimism_pot,
        )
    }

    /// The ensemble LCB over per-head raw outputs (`FNN3`: `K` heads; one
    /// head gives `std = 0`, `lcb = mean`): `u_k` per head, then
    /// `(mean, std, mean − beta · std)` with the sample (`k − 1`) std, as
    /// [`crate::fight_nnue::Net::head_lcb`].
    #[must_use]
    pub fn lcb<'r>(&self, heads: impl IntoIterator<Item = &'r [f32]>, mask: u32, pessimism_pot: f32, beta: f64) -> BoundaryLcb {
        let us: Vec<f64> = heads.into_iter().map(|r| self.leaf_value_raw(r, mask, pessimism_pot)).collect();
        lcb_of(&us, beta)
    }
}

/// The examples' `--boundary` option.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundaryArg {
    /// The legacy linear end-HP utility (no boundary table).
    Legacy,
    /// [`BoundaryUtility::act3_boss2`]: pure `P(win)` for the final fight.
    Act3Boss2,
    /// A `G2UF` file (`file:PATH`).
    File(std::path::PathBuf),
}

impl BoundaryArg {
    /// `legacy`, `act3-boss2` or `file:PATH`.
    ///
    /// # Errors
    ///
    /// Any other value.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "legacy" => Ok(Self::Legacy),
            "act3-boss2" | "act3_boss2" => Ok(Self::Act3Boss2),
            _ => s
                .strip_prefix("file:")
                .map(|p| Self::File(p.into()))
                .ok_or_else(|| format!("--boundary: expected legacy|act3-boss2|file:PATH, got {s:?}")),
        }
    }

    /// The name recorded in outputs.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Legacy => "legacy".into(),
            Self::Act3Boss2 => "act3-boss2".into(),
            Self::File(p) => format!("file:{}", p.display()),
        }
    }

    /// The table ([`crate::segment::NetCfg::boundary`]); `None` for legacy.
    ///
    /// # Errors
    ///
    /// The file does not load.
    pub fn resolve(&self) -> Result<Option<std::sync::Arc<BoundaryUtility>>, String> {
        Ok(match self {
            Self::Legacy => None,
            Self::Act3Boss2 => Some(std::sync::Arc::new(BoundaryUtility::act3_boss2())),
            Self::File(p) => Some(std::sync::Arc::new(BoundaryUtility::load(p)?)),
        })
    }
}

/// `(mean, sample std, mean − beta · std)` of per-head utilities.
#[must_use]
pub fn lcb_of(us: &[f64], beta: f64) -> BoundaryLcb {
    let k = us.len();
    if k == 0 {
        return BoundaryLcb { mean: 0.0, std: 0.0, lcb: 0.0 };
    }
    let mean = us.iter().sum::<f64>() / k as f64;
    if k == 1 {
        return BoundaryLcb { mean, std: 0.0, lcb: mean };
    }
    let var = us.iter().map(|u| (u - mean) * (u - mean)).sum::<f64>() / (k - 1) as f64;
    let std = var.sqrt();
    BoundaryLcb { mean, std, lcb: mean - beta * std }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The NORMAL 3-slot `G2UF` image of
    /// `experiments/advisor/fight_nnue/g2uf_rust_fixture.py`, rebuilt in memory
    /// (no checked-in binary): `boundary_utility.build_u_table(act1_vnet, 3)`
    /// mirrored step for step in f64, then rounded to f32 like `export_u_table`.
    fn fixture() -> Vec<u8> {
        const N_SLOTS: u32 = 3;
        let n_masks = 1usize << N_SLOTS;
        let bin_frac = |b: usize| if b == N_BIN - 1 { 1.0 } else { (b as f64 - 0.5) / 20.0 };
        let curve = |h: f64| 0.10 + 0.55 * (1.0 - (-4.0 * h).exp()) / (1.0 - (-4.0f64).exp());
        let mut u = vec![[0f64; N_BIN]; n_masks];
        for (mask, row) in u.iter_mut().enumerate() {
            for (b, v) in row.iter_mut().enumerate().skip(1) {
                let h = bin_frac(b);
                *v = (curve(h) + (0.045 - 0.012 * h) * f64::from(mask.count_ones())).clamp(0.0, 1.0);
            }
        }
        // `_enforce_monotone`: non-decreasing in HP bin, then superset >= subset.
        for row in &mut u {
            for b in 2..N_BIN {
                row[b] = row[b].max(row[b - 1]);
            }
        }
        let mut order: Vec<usize> = (0..n_masks).collect();
        order.sort_by_key(|m| m.count_ones());
        for mask in order {
            for i in 0..N_SLOTS {
                if mask >> i & 1 == 1 {
                    let sub = u[mask & !(1 << i)];
                    for b in 1..N_BIN {
                        u[mask][b] = u[mask][b].max(sub[b]);
                    }
                }
            }
        }
        // `_potion_marginals`.
        let mut dpot = vec![[0f64; N_BIN]; n_masks];
        let mut c_rem = vec![0f64; n_masks];
        for mask in 0..n_masks {
            let held: Vec<u32> = (0..N_SLOTS).filter(|i| mask >> i & 1 == 1).collect();
            if held.is_empty() {
                continue;
            }
            for b in 1..N_BIN {
                let s = held.iter().fold(0.0, |acc, &i| acc + (u[mask][b] - u[mask & !(1 << i)][b]));
                dpot[mask][b] = s / held.len() as f64;
            }
            c_rem[mask] = (dpot[mask][1..].iter().fold(0.0, |acc, v| acc + v) / (N_BIN - 1) as f64).max(0.0);
        }
        #[allow(clippy::cast_possible_truncation)]
        let flat = |rows: &[[f64; N_BIN]]| rows.iter().flatten().map(|&v| v as f32).collect::<Vec<f32>>();
        #[allow(clippy::cast_possible_truncation)]
        let c_rem = c_rem.iter().map(|&v| v as f32).collect();
        BoundaryUtility::from_parts(BoundaryKind::Normal, N_SLOTS, flat(&u), flat(&dpot), c_rem)
            .expect("fixture parts")
            .to_bytes()
    }

    // (hp_logits, pot_logits, mask, pessimism_pot, expected): the Python
    // `leaf_value_from_logits(..., mode="dist")` on the reloaded fixture.
    #[allow(clippy::unreadable_literal)]
    const CASES: &[([f32; 22], [f32; 4], u32, f32, f64)] = &[
        ([-2.531250, 1.859375, 0.843750, -2.703125, -1.765625, -1.718750, 2.421875, 1.781250, -0.515625, -1.140625, -2.421875, 2.578125, -2.453125, 2.046875, -0.265625, -0.500000, 1.953125, -0.515625, 2.687500, -1.812500, -2.687500, -1.593750], [-1.687500, 0.078125, 0.703125, 0.781250], 7, 1.0, 0.5662032831780691),
        ([-0.453125, -1.687500, 1.109375, -2.812500, 0.703125, -2.093750, -0.718750, 0.031250, 1.640625, -2.640625, -1.750000, -2.406250, 1.968750, -2.640625, 1.718750, 2.812500, 1.421875, -2.921875, -0.859375, 2.937500, -1.593750, -0.203125], [-0.296875, 1.703125, 0.875000, 0.703125], 6, 1.0, 0.6122847154551193),
        ([1.609375, 0.750000, 1.359375, -2.937500, -2.828125, -2.453125, 2.125000, -1.718750, -2.218750, 1.875000, -1.078125, -1.375000, 0.375000, -1.328125, -2.296875, 0.125000, 0.890625, 0.656250, 1.593750, 1.703125, -0.500000, 1.171875], [1.078125, -0.656250, 1.046875, 0.640625], 5, 1.5, 0.48495706181711057),
        ([-2.312500, -2.796875, 1.625000, 2.953125, -0.359375, -2.812500, -1.031250, 2.546875, -0.078125, 0.390625, -0.390625, -0.359375, -1.218750, 0.000000, -0.312500, -2.562500, 0.359375, -1.750000, -1.937500, 0.453125, 0.593750, 2.562500], [-1.546875, 0.968750, 1.218750, 0.562500], 4, 1.0, 0.47467402490778426),
        ([-0.250000, -0.359375, 1.875000, 2.843750, 2.125000, 2.828125, 1.828125, 0.796875, 2.062500, -1.093750, 0.281250, 0.671875, -2.812500, 1.312500, 1.671875, 0.750000, -0.171875, 1.828125, 0.515625, -0.796875, 1.687500, -2.062500], [-0.156250, -1.406250, 1.406250, 0.484375], 0, 1.0, 0.4625594538933156),
        ([1.828125, 2.093750, 2.140625, 2.734375, -1.406250, 2.468750, -1.328125, -0.937500, -1.796875, -2.593750, 0.953125, 1.687500, 1.609375, 2.640625, -2.343750, -1.937500, -0.703125, -0.593750, 2.968750, -2.031250, 2.781250, -0.671875], [1.218750, 0.234375, 1.578125, 0.421875], 3, 0.0, 0.5442372956344966),
        ([-2.109375, -1.453125, 2.390625, 2.625000, 1.062500, 2.109375, 1.515625, -2.687500, 0.343750, 1.921875, 1.625000, 2.718750, 0.015625, -2.046875, -0.359375, 1.375000, -1.234375, 3.000000, -0.562500, 2.718750, -2.125000, 0.703125], [-1.406250, 1.859375, 1.750000, 0.343750], 7, 2.0, 0.5095736308613132),
        ([-0.031250, 0.984375, 2.656250, 2.515625, -2.468750, 1.734375, -1.625000, 1.578125, 2.484375, 0.437500, 2.296875, -2.265625, -1.578125, -0.734375, 1.625000, -1.312500, -1.765625, 0.578125, 1.890625, 1.484375, -1.031250, 2.093750], [-0.015625, -0.515625, 1.921875, 0.265625], 1, 0.5, 0.4948735317697629),
    ];

    /// A net output in export order with the given HP / potion logits.
    fn raw(hp: &[f32], pots: &[f32]) -> Vec<f32> {
        let mut r = vec![0f32; 7 + 2 * N_BIN];
        r[RAW_HP..RAW_HP + N_BIN].copy_from_slice(hp);
        r[RAW_POTS..RAW_POTS + N_POT_BIN].copy_from_slice(pots);
        r
    }

    /// HP logits whose softmax puts `p_win` on bin `b` and the rest on death.
    fn two_point(p_win: f64, b: usize) -> [f32; N_BIN] {
        let mut l = [-60f32; N_BIN];
        l[0] = 0.0;
        l[b] = ((p_win / (1.0 - p_win)).ln()) as f32;
        l
    }

    #[test]
    fn fixture_matches_python_reference() {
        let fx = fixture();
        assert_eq!(fx.len(), 1460);
        let bu = BoundaryUtility::from_bytes(&fx).expect("fixture");
        assert_eq!(bu.kind(), BoundaryKind::Normal);
        assert_eq!(bu.n_slots(), 3);
        assert_eq!(bu.to_bytes(), fx, "G2UF round trip");
        for (i, (hp, pots, mask, pess, want)) in CASES.iter().enumerate() {
            let got = bu.leaf_value_logits(hp, pots, *mask, *pess);
            assert!((got - want).abs() < 1e-6, "case {i}: rust {got} python {want}");
            let got_raw = bu.leaf_value_raw(&raw(hp, pots), *mask, *pess);
            assert!((got_raw - got).abs() < 1e-12, "case {i}: raw layout");
        }
        // The loader rejects corrupt images.
        assert!(BoundaryUtility::from_bytes(&fx[..fx.len() - 4]).is_err());
        let mut bad = fx.clone();
        bad[0] = b'X';
        assert!(BoundaryUtility::from_bytes(&bad).is_err());
        // The fixture's potions matter (a real charge is exercised).
        assert!(bu.c_rem(7) > 0.03);
    }

    #[test]
    fn act3_boss2_is_pure_win_probability() {
        let bu = BoundaryUtility::act3_boss2();
        let bu2 = BoundaryUtility::from_bytes(&bu.to_bytes()).expect("round trip");
        assert_eq!(bu, bu2);
        for mask in 0..(1u32 << MAX_SLOTS) {
            let r = bu.row(mask);
            assert_eq!(r[0], 0.0);
            assert!(r[1..].iter().all(|&u| u == 1.0));
            assert!(bu.dpot_row(mask).iter().all(|&d| d == 0.0));
        }
        let all = (1u32 << MAX_SLOTS) - 1;
        // P(win)=0.80 ending at 5% HP beats P(win)=0.70 ending at full HP.
        let low = bu.leaf_value_logits(&two_point(0.80, 1), &[0.0; 4], all, 1.0);
        let high = bu.leaf_value_logits(&two_point(0.70, 21), &[0.0; 4], all, 1.0);
        assert!((low - 0.80).abs() < 1e-6, "{low}");
        assert!((high - 0.70).abs() < 1e-6, "{high}");
        assert!(low > high);
        // The legacy linear utility ranks them the other way round.
        let lin = |p: f64, b: usize| p * f64::from(crate::fight_nnue::bin_frac(b));
        assert!(lin(0.80, 1) < lin(0.70, 21));
        // A won leaf is exactly 1.0 at any end HP and belt.
        for b in 1..N_BIN {
            assert_eq!(bu.terminal(b, all), 1.0);
            assert_eq!(bu.terminal(b, 0), 1.0);
        }
        assert_eq!(bu.terminal(0, all), 0.0);
        assert_eq!(bu.terminal(hp_bin(1, 80), 0b101), 1.0);
        // Potions are free: the expected future potions change nothing.
        let p = two_point(0.9, 7);
        let none = bu.leaf_value_logits(&p, &[9.0, 0.0, 0.0, 0.0], all, 3.0);
        let many = bu.leaf_value_logits(&p, &[0.0, 0.0, 0.0, 9.0], all, 3.0);
        assert_eq!(none, many);
    }

    #[test]
    fn spent_potions_are_priced_once_by_the_mask() {
        let bu = BoundaryUtility::from_bytes(&fixture()).expect("fixture");
        let (hp, pots) = (&CASES[0].0, &CASES[0].1);
        // Root belt 0b111; the line drank slot 0 before the leaf.
        let leaf = bu.leaf_value_logits(hp, pots, 0b110, 1.0);
        let p_hp = softmax64::<N_BIN>(hp);
        let p_pots = softmax64::<N_POT_BIN>(pots);
        let dot: f64 = p_hp.iter().zip(bu.row(0b110)).map(|(p, &u)| p * f64::from(u)).sum();
        let c: f64 = p_hp.iter().zip(bu.dpot_row(0b110)).map(|(p, &d)| p * f64::from(d)).sum();
        let want = dot - expected_future_pots(&p_pots, 2) * c.max(0.0);
        assert!((leaf - want).abs() < 1e-12, "only the future charge: {leaf} vs {want}");
        // The drunk potion's price is already in the lower row.
        let full = bu.leaf_value_logits(hp, pots, 0b111, 0.0);
        assert!(bu.leaf_value_logits(hp, pots, 0b110, 0.0) < full);
        // Final fight: drinking before the leaf costs nothing at all.
        let b2 = BoundaryUtility::act3_boss2();
        assert_eq!(b2.leaf_value_logits(hp, pots, 0b110, 1.0), b2.leaf_value_logits(hp, pots, 0b111, 1.0));
        // E[min(k, m)] caps at the held count.
        assert!((expected_future_pots(&[0.0, 0.0, 0.0, 1.0], 1) - 1.0).abs() < 1e-15);
        assert_eq!(expected_future_pots(&[0.1, 0.2, 0.3, 0.4], 0), 0.0);
    }

    #[test]
    fn fnn3_ensemble_lcb_reflects_head_spread() {
        let bu = BoundaryUtility::act3_boss2();
        let all = (1u32 << MAX_SLOTS) - 1;
        let ps = [0.9, 0.8, 0.7, 0.6];
        let heads: Vec<Vec<f32>> = ps.iter().map(|&p| raw(&two_point(p, 10), &[0.0; 4])).collect();
        let beta = 1.5;
        let l = bu.lcb(heads.iter().map(Vec::as_slice), all, 1.0, beta);
        let mean = 0.75;
        let std = (ps.iter().map(|p| (p - mean) * (p - mean)).sum::<f64>() / 3.0).sqrt();
        assert!((l.mean - mean).abs() < 1e-6, "{l:?}");
        assert!((l.std - std).abs() < 1e-6, "{l:?}");
        assert!((l.lcb - (mean - beta * std)).abs() < 1e-6, "{l:?}");
        // Identical heads: no spread, lcb = mean; one head: std 0.
        let same: Vec<Vec<f32>> = (0..4).map(|_| raw(&two_point(0.8, 3), &[0.0; 4])).collect();
        let s = bu.lcb(same.iter().map(Vec::as_slice), all, 1.0, beta);
        assert!(s.std < 1e-9 && (s.lcb - s.mean).abs() < 1e-9 && (s.mean - 0.8).abs() < 1e-6);
        let one = bu.lcb(std::iter::once(heads[0].as_slice()), all, 1.0, beta);
        assert_eq!((one.std, one.lcb), (0.0, one.mean));
        // On a NORMAL table each head's own potion charge enters u_k.
        let t = BoundaryUtility::from_bytes(&fixture()).expect("fixture");
        let hs: Vec<Vec<f32>> = CASES[..4].iter().map(|c| raw(&c.0, &c.1)).collect();
        let us: Vec<f64> = CASES[..4].iter().map(|c| t.leaf_value_logits(&c.0, &c.1, 0b111, 1.0)).collect();
        let got = t.lcb(hs.iter().map(Vec::as_slice), 0b111, 1.0, beta);
        let want = lcb_of(&us, beta);
        assert!((got.mean - want.mean).abs() < 1e-12 && (got.std - want.std).abs() < 1e-12 && got.std > 0.0);
    }

    #[test]
    fn boundary_arg_parses() {
        assert_eq!(BoundaryArg::parse("legacy"), Ok(BoundaryArg::Legacy));
        assert_eq!(BoundaryArg::parse("act3-boss2"), Ok(BoundaryArg::Act3Boss2));
        assert_eq!(BoundaryArg::parse("file:/x/u.bin"), Ok(BoundaryArg::File("/x/u.bin".into())));
        assert!(BoundaryArg::parse("hp").is_err());
        assert!(BoundaryArg::Legacy.resolve().expect("legacy").is_none());
        let b = BoundaryArg::Act3Boss2.resolve().expect("act3").expect("table");
        assert_eq!(b.kind(), BoundaryKind::Act3Boss2);
        assert_eq!(BoundaryArg::Act3Boss2.name(), "act3-boss2");
    }

    #[test]
    fn hp_bins_invert_bin_frac() {
        assert_eq!(hp_bin(0, 80), 0);
        assert_eq!(hp_bin(-5, 80), 0);
        assert_eq!(hp_bin(80, 80), 21);
        assert_eq!(hp_bin(90, 80), 21);
        assert_eq!(hp_bin(1, 80), 1);
        assert_eq!(hp_bin(79, 80), 20);
        for max in [37, 80, 113] {
            for hp in 1..max {
                let b = hp_bin(hp, max);
                let f = f64::from(hp) / f64::from(max);
                assert!((1..=20).contains(&b));
                assert!((f - f64::from(crate::fight_nnue::bin_frac(b))).abs() <= 0.025 + 1e-6, "hp {hp}/{max} bin {b}");
            }
        }
    }
}
