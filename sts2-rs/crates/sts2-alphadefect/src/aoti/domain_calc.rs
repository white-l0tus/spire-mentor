//! The domain calculator's fixed-width features, as the training stack
//! computes them while it assembles a batch (`sts2rl/domain_calc.py`,
//! `ModelConfig.domain_calc`): 32 values for a frame ([`Calc::glob`],
//! `glob_dc`) and 8 per candidate ([`Calc::cand`], `cand_dc`).
//!
//! * `glob` 0–19: the next hand, drawn from the piles after ending this turn
//!   (a two-stage hypergeometric: the draw pile, then the reshuffled
//!   discards), in a fight only. 20–25: boss pace. 26–31: the deck's curve.
//! * `cand`: a candidate's card against the deck (copies, share of its type,
//!   cost, rarity), out of a fight only.
//!
//! Everything is read from one parsed format 27 frame ([`Obs`]): no batch, no
//! privileged column, no engine state. The arithmetic is `f64` with the
//! reference's order of operations, rounded to `f32` at the end.

use std::sync::OnceLock;

use fool_alphadefect_adapter::obs::{
    Frame, Tok, Zone, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS,
};

/// Values per frame.
pub const GLOB_DC: usize = 32;
/// Values per candidate.
pub const CAND_DC: usize = 8;

/// The cards of a deck view's imagined first hand.
const OOC_HAND: i64 = 5;
/// Floors per act, about.
const ACT_FLOORS: f64 = 17.0;
/// log(n!) is tabled up to here; larger counts are cut off.
const LOG_FACT_N: usize = 1024;

/// One parsed observation frame, by rows. All token references (an owner, a
/// candidate's A and B) are within the frame.
#[derive(Clone, Copy, Debug)]
pub struct Obs<'a> {
    pub header: &'a [i32; HEADER_INTS],
    pub tok_ints: &'a [[i32; TOK_INTS]],
    pub tok_feats: &'a [[f32; TOK_FEATS]],
    pub cand_ints: &'a [[i32; CAND_INTS]],
    pub cand_feats: &'a [[f32; CAND_FEATS]],
}

impl<'a> Obs<'a> {
    /// The encoder's frame by rows.
    ///
    /// # Errors
    ///
    /// The arrays disagree on the number of tokens or candidates.
    pub fn of(f: &'a Frame) -> Result<Self, String> {
        let o = Self {
            header: &f.header,
            tok_ints: f.ti[f.tok_base * TOK_INTS..].as_chunks().0,
            tok_feats: f.tf[f.tok_base * TOK_FEATS..].as_chunks().0,
            cand_ints: f.ci[f.cand_base * CAND_INTS..].as_chunks().0,
            cand_feats: f.cf[f.cand_base * CAND_FEATS..].as_chunks().0,
        };
        if o.tok_ints.len() != o.tok_feats.len() || o.cand_ints.len() != o.cand_feats.len() {
            return Err(format!(
                "frame arrays: {} token ints, {} token features, {} candidate ints, {} candidate features (rows)",
                o.tok_ints.len(),
                o.tok_feats.len(),
                o.cand_ints.len(),
                o.cand_feats.len()
            ));
        }
        Ok(o)
    }
}

/// A card's type, with the reference's codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum CardType {
    Unknown = 0,
    Attack = 1,
    Skill = 2,
    Power = 3,
    Curse = 4,
    Status = 5,
}

#[derive(Clone, Copy, Debug)]
struct Card {
    kind: CardType,
    rarity: f32,
    /// A basic card, a curse or a status.
    junk: bool,
}

/// The cards by vocabulary ID: their type and rarity in the content catalog
/// of the game build the models are trained on (`AlphaDefect-Public/engine/
/// catalog/v0.114.0/catalog.json`, kept here as `id, type, rarity`).
fn cards() -> &'static [Card] {
    static CARDS: OnceLock<Vec<Card>> = OnceLock::new();
    CARDS.get_or_init(|| {
        let mut lines = include_str!("cards_v0.114.0.tsv").lines();
        let size = lines
            .next()
            .and_then(|l| l.strip_prefix("vocab_size\t"))
            .and_then(|n| n.parse().ok())
            .expect("the card table's vocabulary size");
        let none = Card {
            kind: CardType::Unknown,
            rarity: 0.0,
            junk: false,
        };
        let mut out = vec![none; size];
        for line in lines {
            let mut col = line.split('\t');
            let (Some(id), Some(kind), Some(rarity)) = (col.next(), col.next(), col.next()) else {
                panic!("card table: {line:?}");
            };
            let kind = match kind {
                "Attack" => CardType::Attack,
                "Skill" => CardType::Skill,
                "Power" => CardType::Power,
                "Curse" => CardType::Curse,
                "Status" => CardType::Status,
                _ => CardType::Unknown,
            };
            let junk = rarity == "Basic" || matches!(kind, CardType::Curse | CardType::Status);
            let rarity = match rarity {
                "Basic" => 0.0,
                "Common" => 0.33,
                "Uncommon" => 0.67,
                "Rare" | "Ancient" => 1.0,
                "Token" => 0.25,
                "Status" => -0.5,
                "Curse" => -1.0,
                _ => 0.5,
            };
            out[id.parse::<usize>().expect("a card ID")] = Card { kind, rarity, junk };
        }
        out
    })
}

/// log(n!).
fn log_fact(n: i64) -> f64 {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = vec![0.0];
        let mut sum = 0.0;
        for i in 1..=LOG_FACT_N {
            sum += (i as f64).ln();
            t.push(sum);
        }
        t
    });
    t[n as usize]
}

/// log C(n, k), 0 <= k <= n.
fn log_choose(n: i64, k: i64) -> f64 {
    let n = n.min(LOG_FACT_N as i64);
    let k = k.min(n);
    log_fact(n) - log_fact(k) - log_fact(n - k)
}

/// The probability that `n` cards drawn from `total`, `hits` of them wanted,
/// hold none of those.
fn hyp0(total: i64, hits: i64, n: i64) -> f64 {
    let (hits, n) = (hits.min(total), n.min(total));
    if total - hits < n {
        return 0.0;
    }
    (log_choose(total - hits, n) - log_choose(total, n)).exp()
}

/// As [`hyp0`], exactly one.
fn hyp1(total: i64, hits: i64, n: i64) -> f64 {
    let (hits, n) = (hits.min(total), n.min(total));
    if hits < 1 || n < 1 || total - hits < n - 1 {
        return 0.0;
    }
    ((hits as f64).ln() + log_choose(total - hits, n - 1) - log_choose(total, n)).exp()
}

/// What is summed over a pile's cards.
#[derive(Clone, Copy, Debug, Default)]
struct Pile {
    n: f64,
    blocks: f64,
    attacks: f64,
    skills: f64,
    powers: f64,
    /// Curses and statuses.
    bad: f64,
    block: f64,
    damage: f64,
    /// The playable cards' cost, and their number.
    cost: f64,
    playable: f64,
    upgraded: f64,
    junk: f64,
}

impl Pile {
    fn add(&mut self, o: &Self) {
        self.n += o.n;
        self.blocks += o.blocks;
        self.attacks += o.attacks;
        self.skills += o.skills;
        self.powers += o.powers;
        self.bad += o.bad;
        self.block += o.block;
        self.damage += o.damage;
        self.cost += o.cost;
        self.playable += o.playable;
        self.upgraded += o.upgraded;
        self.junk += o.junk;
    }
}

/// The piles a card record can be in. A hand card that ends the turn in the
/// discard pile is in [`HAND_OUT`]; a retained or ethereal one in [`HAND_KEEP`].
const DRAW: usize = 0;
const HAND_OUT: usize = 1;
const HAND_KEEP: usize = 2;
const DISCARD: usize = 3;
const EXHAUST: usize = 4;
const DECK: usize = 5;
const PLAY: usize = 6;
const OTHER: usize = 7;

fn pile_of(zone: i32) -> usize {
    const Z: [(Zone, usize); 9] = [
        (Zone::Draw, DRAW),
        (Zone::DrawTop1, DRAW),
        (Zone::DrawTop2, DRAW),
        (Zone::DrawTop3, DRAW),
        (Zone::Hand, HAND_OUT),
        (Zone::Discard, DISCARD),
        (Zone::Exhaust, EXHAUST),
        (Zone::Deck, DECK),
        (Zone::Play, PLAY),
    ];
    Z.iter()
        .find(|(z, _)| *z as i32 == zone)
        .map_or(OTHER, |&(_, p)| p)
}

/// A card record's part in the calculation.
#[derive(Clone, Copy, Debug)]
struct CardRow {
    /// Its token row.
    tok: usize,
    /// Its vocabulary ID, cut to the table.
    id: usize,
    kind: CardType,
    cost: f64,
    unplayable: bool,
    upgraded: bool,
    pile: usize,
}

/// The calculator's output, and its working space: keep one per thread and
/// nothing is allocated after the first frames.
#[derive(Clone, Debug, Default)]
pub struct Calc {
    /// `glob_dc`: the frame's values.
    pub glob: [f32; GLOB_DC],
    /// `cand_dc`: a row per candidate of the frame.
    pub cand: Vec<[f32; CAND_DC]>,
    cards: Vec<CardRow>,
}

/// `v` with the reference's treatment of a value that is not finite.
fn clamp(v: f64, lo: f64, hi: f64) -> f32 {
    (if v.is_finite() { v } else { 0.0 }).max(lo).min(hi) as f32
}

impl Calc {
    /// The features of one format 27 frame, into [`Self::glob`] and
    /// [`Self::cand`].
    pub fn compute(&mut self, o: &Obs) {
        let h = |i: usize| f64::from(o.header[i]);
        let in_combat = f64::from(o.header[11] > 0);

        // ---- the cards, by pile
        let table = cards();
        let mut piles = [Pile::default(); 8];
        self.cards.clear();
        for (tok, (t, f)) in o.tok_ints.iter().zip(o.tok_feats).enumerate() {
            if t[0] != Tok::Card as i32 {
                continue;
            }
            let id = (t[1].max(0) as usize).min(table.len() - 1);
            let card = table[id];
            let f = |i: usize| f64::from(f[i]);
            // The current value where there is one, else the printed one.
            let now = |cur: f64, printed: f64| if cur > 0.0 { cur } else { printed }.max(0.0);
            let (damage, block) = (now(f(16), f(5)), now(f(17), f(6)));
            let unplayable = f(12) > 0.0;
            let cost = if f(1) > 0.0 {
                0.0
            } else {
                f(0).clamp(0.0, 5.0)
            };
            let upgraded = f(3) > 0.0;
            let mut pile = pile_of(t[2]);
            if pile == HAND_OUT && (f(10) > 0.0 || f(9) > 0.0) {
                pile = HAND_KEEP;
            }
            piles[pile].add(&Pile {
                n: 1.0,
                blocks: f64::from(block > 0.0),
                attacks: f64::from(card.kind == CardType::Attack),
                skills: f64::from(card.kind == CardType::Skill),
                powers: f64::from(card.kind == CardType::Power),
                bad: f64::from(matches!(card.kind, CardType::Curse | CardType::Status)),
                block,
                damage,
                cost: if unplayable { 0.0 } else { cost },
                playable: f64::from(!unplayable),
                upgraded: f64::from(upgraded),
                junk: f64::from(card.junk),
            });
            self.cards.push(CardRow {
                tok,
                id,
                kind: card.kind,
                cost,
                unplayable,
                upgraded,
                pile,
            });
        }
        let total = |ps: &[usize]| {
            let mut s = Pile::default();
            ps.iter().for_each(|&p| s.add(&piles[p]));
            s
        };
        let draw = piles[DRAW];
        // What a reshuffle holds: the discards and the hand's leavings.
        let reshuffled = total(&[DISCARD, HAND_OUT]);

        // ---- the other records
        let (mut energy_cap, mut potion_slots, mut incoming, mut incoming_next, mut potions) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for (t, f) in o.tok_ints.iter().zip(o.tok_feats) {
            let f = |i: usize| f64::from(f[i]);
            if t[0] == Tok::Global as i32 {
                (energy_cap, potion_slots) = (f(7), f(11));
            } else if t[0] == Tok::Creature as i32 {
                if t[2] == Zone::Enemy as i32 && f(3) > 0.0 {
                    incoming += f(8).max(0.0);
                }
            } else if t[0] == Tok::Move as i32 {
                if f(0).round_ties_even() == 1.0 {
                    incoming_next += f(1).clamp(0.0, 1.0) * f(6).max(0.0);
                }
            } else if t[0] == Tok::Potion as i32 && t[2] != Zone::Offer as i32 && f(0) >= 0.0 {
                potions += 1.0;
            }
        }
        incoming *= in_combat;
        incoming_next *= in_combat;

        // ---- the next hand: k1 cards from the draw pile, k2 after a reshuffle
        let hand = h(33).clamp(0.0, 10.0) * in_combat;
        let k1 = hand.min(draw.n);
        let k2 = (hand - k1).min(reshuffled.n);
        let int = |x: f64| x.round_ties_even() as i64;
        let some = |a: f64, b: f64| {
            let none =
                hyp0(int(draw.n), int(a), int(k1)) * hyp0(int(reshuffled.n), int(b), int(k2));
            if hand > 0.0 {
                1.0 - none
            } else {
                0.0
            }
        };
        let mean = |a: f64, b: f64| k1 * a / draw.n.max(1.0) + k2 * b / reshuffled.n.max(1.0);
        let block = mean(draw.block, reshuffled.block);
        let damage = mean(draw.damage, reshuffled.damage);
        let cost = mean(draw.cost, reshuffled.cost);
        let max_hp = h(9).max(1.0);
        let hp = (h(8) / max_hp).clamp(0.0, 1.0);
        let held = total(&[HAND_OUT, HAND_KEEP]).n;
        let (discard, exhaust) = (piles[DISCARD].n, piles[EXHAUST].n);
        let in_piles = (draw.n + discard + held + exhaust).max(1.0);

        // ---- boss pace
        let potion = (potions / potion_slots.max(1.0)).min(1.0);
        let final_act = o.header[17] > 0;
        let boss1 = f64::from(final_act && o.header[24] == 0);
        let boss2 = f64::from(final_act && o.header[24] >= 1);
        let act = ((h(7) - ACT_FLOORS * h(6)) / ACT_FLOORS).clamp(0.0, 1.0);

        // ---- the deck: its records, else every pile of the fight
        let use_deck = piles[DECK].n > 0.0;
        let deck = if use_deck {
            piles[DECK]
        } else {
            total(&[DRAW, HAND_OUT, HAND_KEEP, DISCARD, EXHAUST, PLAY])
        };
        let n = int(deck.n);
        let first = n.min(OOC_HAND);
        let curve = |v: f64| if deck.n > 0.0 { v } else { 0.0 };
        let mean_cost = deck.cost / deck.playable.max(1.0);

        // Shares stay in 0..1; a value that can pass 1 is cut at 3 (13 at 2).
        self.glob = [
            (some(draw.blocks, reshuffled.blocks), 1.0),
            (some(draw.attacks, reshuffled.attacks), 1.0),
            (some(draw.skills, reshuffled.skills), 1.0),
            (some(draw.powers, reshuffled.powers), 1.0),
            (some(draw.bad, reshuffled.bad), 1.0),
            (block.ln_1p() / 4.0, 3.0),
            (damage.ln_1p() / 4.0, 3.0),
            (cost / 5.0, 3.0),
            (cost / energy_cap.max(1.0), 3.0),
            (incoming / max_hp, 3.0),
            (incoming_next / max_hp, 3.0),
            ((incoming_next - block) / max_hp, 3.0),
            (f64::from(hand > draw.n) * in_combat, 1.0),
            (draw.n / hand.max(1.0) / 5.0 * in_combat, 2.0),
            (draw.n / in_piles * in_combat, 1.0),
            (discard / in_piles * in_combat, 1.0),
            (held / in_piles * in_combat, 1.0),
            (exhaust / in_piles * in_combat, 1.0),
            (hand / 10.0, 1.0),
            (in_combat, 1.0),
            (boss1 * hp, 1.0),
            (boss1 * potion, 1.0),
            (boss2 * hp, 1.0),
            (boss2 * potion, 1.0),
            (act * hp, 1.0),
            (act * potion, 1.0),
            (curve(hyp0(n, int(deck.blocks), first)), 1.0),
            (curve(hyp0(n, int(deck.attacks), first)), 1.0),
            (
                curve(1.0 - hyp0(n, int(deck.junk), first) - hyp1(n, int(deck.junk), first)),
                1.0,
            ),
            (deck.n / (10.0 + h(7) / 2.0), 3.0),
            (deck.upgraded / deck.n.max(1.0), 1.0),
            (mean_cost / 3.0, 3.0),
        ]
        .map(|(v, hi)| clamp(v, 0.0, hi));
        self.candidates(o, use_deck, deck.n, mean_cost);
    }

    /// `cand_dc`: the candidates whose record A is a card, out of a fight.
    fn candidates(&mut self, o: &Obs, use_deck: bool, deck_n: f64, mean_cost: f64) {
        self.cand.clear();
        self.cand.resize(o.cand_ints.len(), [0.0; CAND_DC]);
        if o.header[11] != 0 {
            return;
        }
        let in_deck = |c: &CardRow| {
            if use_deck {
                c.pile == DECK
            } else {
                c.pile < DECK || c.pile == PLAY
            }
        };
        for (c, out) in o.cand_ints.iter().zip(&mut self.cand) {
            let Ok(a) = usize::try_from(c[1]) else {
                continue;
            };
            let Ok(j) = self.cards.binary_search_by_key(&a, |c| c.tok) else {
                continue;
            };
            let me = self.cards[j];
            let (mut copies, mut upgraded, mut same_type) = (0.0, 0.0, 0.0);
            // The card itself is not one of its copies.
            for (i, c) in self.cards.iter().enumerate().filter(|(_, c)| in_deck(c)) {
                let other = f64::from(i != j);
                if c.id == me.id {
                    copies += other;
                    upgraded += f64::from(c.upgraded) * other;
                }
                if c.kind == me.kind {
                    same_type += other;
                }
            }
            let others = (deck_n - f64::from(in_deck(&me))).max(1.0);
            let known = me.kind != CardType::Unknown;
            *out = [
                clamp((copies - upgraded) / 5.0, 0.0, 2.0),
                clamp(upgraded / 5.0, 0.0, 2.0),
                clamp(copies / 5.0, 0.0, 2.0),
                clamp(if known { same_type / others } else { 0.0 }, 0.0, 1.0),
                clamp(
                    if me.unplayable {
                        0.0
                    } else {
                        (me.cost - mean_cost) / 3.0
                    },
                    -2.0,
                    2.0,
                ),
                clamp(f64::from(cards()[me.id].rarity), -1.0, 1.0),
                clamp(f64::from(me.kind == CardType::Power), 0.0, 1.0),
                1.0,
            ];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table is the catalog's (skipped without the AlphaDefect checkout).
    #[test]
    fn card_table_is_the_catalog() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../AlphaDefect-Public/engine/catalog/v0.114.0/catalog.json"
        );
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut want = format!("vocab_size\t{}\n", doc["vocab_size"]);
        let mut rows: Vec<_> = doc["entities"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["category"] == "CARD" && e["id"].as_i64().is_some_and(|i| i > 0))
            .map(|e| (e["id"].as_i64(), e["type"].as_str(), e["rarity"].as_str()))
            .collect();
        rows.sort_unstable();
        for (id, kind, rarity) in rows {
            want += &format!("{}\t{}\t{}\n", id.unwrap(), kind.unwrap(), rarity.unwrap());
        }
        assert_eq!(include_str!("cards_v0.114.0.tsv"), want);
    }

    #[test]
    fn hypergeometric() {
        // 10 cards, 3 wanted, 4 drawn: C(7,4)/C(10,4), 3 C(7,3)/C(10,4).
        assert!((hyp0(10, 3, 4) - 35.0 / 210.0).abs() < 1e-12);
        assert!((hyp1(10, 3, 4) - 105.0 / 210.0).abs() < 1e-12);
        assert_eq!(
            (hyp0(0, 0, 0), hyp0(5, 5, 1), hyp0(5, 5, 0)),
            (1.0, 0.0, 1.0)
        );
        assert_eq!((hyp1(5, 0, 3), hyp1(0, 0, 0)), (0.0, 0.0));
        assert!(hyp0(3000, 1500, 5).is_finite());
    }
}
