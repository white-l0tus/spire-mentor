//! One frame's share of a batch: what `sts2rl/features.py:collate_ragged`
//! (with `attend=False`, in run mode) works out for it, with every record
//! numbered within the frame. [`super::bucket`] puts the frames of a batch
//! one after another into a fixed-size bucket.
//!
//! Nothing here depends on the other frames of a batch, so each run's thread
//! encodes its own frames and only the packing is left to the thread that
//! runs the batch. An [`Encoded`] is reused: its arrays keep their memory.
//!
//! Action dedup (`dedup="all"`): of the candidates an observer cannot tell
//! apart only the first is scored, under its own number (`slot`), with the
//! class's size (`mult`). The others get no logit (negative infinity).

use fool_alphadefect_adapter::obs::{
    tac, Frame, Kind, Tok, Zone, CAND_FEATS, CAND_INTS, FORMAT_VERSION, HEADER_INTS, TOK_FEATS,
    TOK_INTS,
};

use super::domain_calc::{Calc, Obs, CAND_DC, GLOB_DC};

/// The pools outside the attention: draw, discard, exhaust, deck, relics.
pub const POOLS: usize = 5;

/// What the checkpoint's batches hold (the manifest's `contract`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Contract {
    /// `dedup="all"`; off otherwise.
    pub dedup: bool,
    /// The memory records (`mem_*`).
    pub xmem: bool,
    /// The domain calculator's values ([`super::domain_calc`]).
    pub domain_calc: bool,
    /// The adapter's tactical block: every frame must carry it.
    pub tactical_calc: bool,
}

/// Where a record goes in the encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// Into the attention.
    Core,
    /// A pool's average.
    Pool(u8),
    /// A power or a fight counter: added to its owner.
    Power,
    /// A move forecast: added to its monster.
    Move,
    /// An encounter pool entry: added to the global record.
    Encounter,
    /// The privileged records: the public outputs do not read them.
    Private,
}

/// `TokenKind.ORACLE` (the adapter has no name for it and never writes it).
const ORACLE: i32 = 20;

fn role(kind: i32, zone: i32) -> Role {
    const CARD: i32 = Tok::Card as i32;
    const RELIC: i32 = Tok::Relic as i32;
    const POWER: i32 = Tok::Power as i32;
    const STAT: i32 = Tok::CombatStat as i32;
    const MOVE: i32 = Tok::Move as i32;
    const ENCOUNTER: i32 = Tok::EncounterPool as i32;
    const FUTURE: i32 = Tok::FutureContent as i32;
    match kind {
        CARD => match zone {
            z if z == Zone::Draw as i32 => Role::Pool(0),
            z if z == Zone::Discard as i32 => Role::Pool(1),
            z if z == Zone::Exhaust as i32 => Role::Pool(2),
            z if z == Zone::Deck as i32 => Role::Pool(3),
            _ => Role::Core,
        },
        RELIC if zone == Zone::Ally as i32 => Role::Pool(4),
        POWER | STAT => Role::Power,
        MOVE => Role::Move,
        ENCOUNTER => Role::Encounter,
        FUTURE | ORACLE => Role::Private,
        _ => Role::Core,
    }
}

/// The signed log squash of every numeric feature (large values cut at 1e4).
fn squash(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    x.signum() * x.abs().min(1e4).ln_1p()
}

/// A record a candidate points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ref {
    None,
    /// A record in the attention: the candidate reads its encoded state.
    Core(u32),
    /// Any other record: the candidate reads its embedding.
    Plain(u32),
}

/// A memory record: its token and its role, owner and sub codes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mem {
    pub tok: u32,
    pub role: u8,
    pub owner: u8,
    pub sub: u8,
}

/// The global record's values from the header.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Glob {
    pub boss: [i64; 2],
    pub hist: [f32; 3],
    pub last: [i64; 2],
    pub stage: [f32; 2],
    pub draw: [f32; 2],
    pub shop: [f32; 2],
    pub v18: [f32; 2],
    pub v19: [f32; 2],
}

/// One encoded frame. Token numbers are within the frame.
#[derive(Clone, Debug, Default)]
pub struct Encoded {
    /// The frame's candidates, duplicates included.
    pub(super) cands: usize,
    pub(super) decision: i64,
    /// A decision outside a fight, in a run.
    pub(super) is_macro: bool,
    pub(super) tok_ints: Vec<[i32; TOK_INTS]>,
    pub(super) tok_feats: Vec<[f32; TOK_FEATS]>,
    pub(super) core: Vec<u32>,
    /// (power, its owner), (move, its monster).
    pub(super) power: Vec<(u32, u32)>,
    pub(super) moves: Vec<(u32, u32)>,
    /// (record, pool).
    pub(super) pool: Vec<(u32, u8)>,
    pub(super) pool_count: [f32; POOLS],
    pub(super) glob_tok: Vec<u32>,
    pub(super) glob: Glob,
    /// (option, the relic it gives).
    pub(super) gain: Vec<(u32, i64)>,
    /// (encounter pool entry, the global record).
    pub(super) encounter: Vec<(u32, u32)>,
    pub(super) mem: Vec<Mem>,
    /// The scored candidates: their own numbers, rows, references, sizes.
    pub(super) slot: Vec<u32>,
    pub(super) cand_ints: Vec<[i32; CAND_INTS]>,
    pub(super) cand_feats: Vec<[f32; CAND_FEATS]>,
    pub(super) a: Vec<Ref>,
    pub(super) b: Vec<Ref>,
    pub(super) mult: Vec<f32>,
    pub(super) glob_dc: [f32; GLOB_DC],
    pub(super) cand_dc: Vec<[f32; CAND_DC]>,
    pub(super) glob_tc: [f32; tac::GLOB],
    pub(super) cand_tc: Vec<[f32; tac::CAND]>,
    /// Working space.
    roles: Vec<Role>,
    calc: Calc,
}

impl Encoded {
    /// The frame's token records.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tok_ints.len()
    }

    /// The frame's candidates, duplicates included.
    #[must_use]
    pub fn candidates(&self) -> usize {
        self.cands
    }

    /// The candidates that are scored, by number, ascending.
    #[must_use]
    pub fn scored(&self) -> &[u32] {
        &self.slot
    }

    /// `glob_dc` and the scored candidates' `cand_dc` (zeros and none when
    /// the contract has no domain calculator).
    #[must_use]
    pub fn domain_calc(&self) -> (&[f32; GLOB_DC], &[[f32; CAND_DC]]) {
        (&self.glob_dc, &self.cand_dc)
    }

    /// Encode `f` in place of what this holds.
    ///
    /// # Errors
    ///
    /// A frame of another format or with arrays that disagree, a candidate
    /// that points past the frame, or no tactical block where the contract
    /// asks for one (a zero block would be a different input, silently).
    pub fn encode(&mut self, f: &Frame, contract: &Contract) -> Result<(), String> {
        let o = Obs::of(f)?;
        if o.header[0] != FORMAT_VERSION {
            return Err(format!(
                "a frame of format {}, want {FORMAT_VERSION}",
                o.header[0]
            ));
        }
        self.cands = o.cand_ints.len();
        self.decision = i64::from(o.header[1]);
        self.is_macro = o.header[11] == 0
            && ![Kind::Combat, Kind::GameOver, Kind::Stuck]
                .iter()
                .any(|&k| k as i32 == o.header[1]);
        self.glob = header_values(o.header);
        self.tokens_of(&o);
        self.mem.clear();
        if contract.xmem {
            self.memory(&o);
        }
        self.scored_of(f, &o, contract.dedup)?;
        self.glob_dc = [0.0; GLOB_DC];
        self.cand_dc.clear();
        if contract.domain_calc {
            self.calc.compute(&o);
            self.glob_dc = self.calc.glob;
            let rows = self.slot.iter().map(|&i| self.calc.cand[i as usize]);
            self.cand_dc.extend(rows);
        }
        self.glob_tc = [0.0; tac::GLOB];
        self.cand_tc.clear();
        if contract.tactical_calc {
            let rows = f.xc.as_chunks::<{ tac::CAND }>();
            match <&[f32; tac::GLOB]>::try_from(f.xg.as_slice()) {
                Ok(glob) if rows.0.len() == self.cands && rows.1.is_empty() => self.glob_tc = *glob,
                _ => {
                    return Err(format!(
                        "tactical block: {} global values and {} candidate values for {} candidates (the host's tactical switch is off?)",
                        f.xg.len(),
                        f.xc.len(),
                        self.cands
                    ))
                }
            }
            self.cand_tc
                .extend(self.slot.iter().map(|&i| rows.0[i as usize]));
        }
        Ok(())
    }

    /// The token arrays and where each record goes.
    fn tokens_of(&mut self, o: &Obs) {
        let n = o.tok_ints.len();
        self.tok_ints.clear();
        self.tok_ints.extend_from_slice(o.tok_ints);
        self.tok_feats.clear();
        self.tok_feats
            .extend(o.tok_feats.iter().map(|r| r.map(squash)));
        self.roles.clear();
        self.roles
            .extend(o.tok_ints.iter().map(|t| role(t[0], t[2])));
        for v in [&mut self.core, &mut self.glob_tok] {
            v.clear();
        }
        for v in [&mut self.power, &mut self.moves, &mut self.encounter] {
            v.clear();
        }
        self.pool.clear();
        self.gain.clear();
        self.pool_count = [0.0; POOLS];
        let owner = |t: &[i32; TOK_INTS]| u32::try_from(t[3]).ok().filter(|&p| (p as usize) < n);
        for (i, ((t, f), role)) in o
            .tok_ints
            .iter()
            .zip(o.tok_feats)
            .zip(&self.roles)
            .enumerate()
        {
            let i = i as u32;
            match role {
                Role::Core => self.core.push(i),
                Role::Pool(p) => {
                    self.pool.push((i, *p));
                    self.pool_count[*p as usize] += 1.0;
                }
                Role::Power => self.power.extend(owner(t).map(|p| (i, p))),
                Role::Move => self.moves.extend(owner(t).map(|p| (i, p))),
                Role::Encounter | Role::Private => {}
            }
            if t[0] == Tok::Global as i32 {
                self.glob_tok.push(i);
            }
            if t[0] == Tok::Option as i32 && f[15] > 0.0 {
                self.gain.push((i, f[15].round_ties_even() as i64));
            }
        }
        if let Some(&glob) = self.glob_tok.last() {
            let entries = self.roles.iter().enumerate();
            self.encounter.extend(
                entries
                    .filter(|(_, r)| **r == Role::Encounter)
                    .map(|(i, _)| (i as u32, glob)),
            );
        }
    }

    /// The memory records: the pools, the powers and counters, the moves.
    fn memory(&mut self, o: &Obs) {
        for (i, role) in self.roles.iter().enumerate() {
            let (t, f) = (&o.tok_ints[i], &o.tok_feats[i]);
            let first = || f[0].round_ties_even() as i64;
            let (role, sub) = match role {
                Role::Pool(p) => (*p, 9),
                Role::Power if t[0] == Tok::CombatStat as i32 => (6, 4 + first().clamp(0, 4)),
                Role::Power => (5, 9),
                Role::Move => (7, first().clamp(0, 3)),
                _ => continue,
            };
            let owner = match usize::try_from(t[3])
                .ok()
                .and_then(|p| Some((o.tok_ints.get(p)?, p)))
            {
                None => 0,
                Some((own, p)) if own[0] == Tok::Creature as i32 => {
                    if o.tok_feats[p][5] > 0.5 {
                        1
                    } else {
                        2 + own[4].clamp(0, 7)
                    }
                }
                Some((own, _))
                    if own[0] == Tok::Card as i32 || own[0] == Tok::SelectedCard as i32 =>
                {
                    10
                }
                Some(_) => 11,
            };
            self.mem.push(Mem {
                tok: i as u32,
                role,
                owner: owner as u8,
                sub: sub as u8,
            });
        }
    }

    /// The candidates that are scored.
    fn scored_of(&mut self, f: &Frame, o: &Obs, dedup: bool) -> Result<(), String> {
        self.slot.clear();
        self.mult.clear();
        if dedup {
            let classes = crate::model::candidate_classes(
                o.tok_ints.as_flattened(),
                o.tok_feats.as_flattened(),
                o.cand_ints.as_flattened(),
                o.cand_feats.as_flattened(),
            );
            self.slot.extend(classes.reps.iter().map(|&i| i as u32));
            self.mult.extend_from_slice(&classes.counts);
        } else {
            self.slot.extend(0..self.cands as u32);
            self.mult.resize(self.cands, 1.0);
        }
        self.cand_ints.clear();
        self.cand_feats.clear();
        self.a.clear();
        self.b.clear();
        for &i in &self.slot {
            let c = &o.cand_ints[i as usize];
            self.cand_ints.push(*c);
            self.cand_feats.push(o.cand_feats[i as usize].map(squash));
            for (col, out) in [(1, &mut self.a), (2, &mut self.b)] {
                let Ok(p) = u32::try_from(c[col]) else {
                    out.push(Ref::None);
                    continue;
                };
                out.push(match self.roles.get(p as usize) {
                    Some(Role::Core) => Ref::Core(p),
                    Some(_) => Ref::Plain(p),
                    None => {
                        return Err(format!(
                            "candidate {i} points at record {p} of {} (decision {})",
                            f.num_tokens(),
                            o.header[1]
                        ))
                    }
                });
            }
        }
        Ok(())
    }
}

/// The header's values for the global record, scaled as the reference does.
fn header_values(h: &[i32; HEADER_INTS]) -> Glob {
    let f = |i: usize| h[i] as f32;
    let space = if h[11] > 0 { f(27) } else { 0.0 };
    Glob {
        boss: [i64::from(h[16]), i64::from(h[17])],
        hist: [18, 19, 20].map(|i| squash(f(i))),
        last: [i64::from(h[21]), i64::from(h[22])],
        stage: [f(24), f(25)],
        draw: [f(26), space / 10.0],
        shop: [f(28) / 5.0, f(29) / 300.0],
        v18: [f(30) / 3.0, f(31) / 10.0],
        v19: [f(32) / 10.0, f(33) / 10.0],
    }
}
