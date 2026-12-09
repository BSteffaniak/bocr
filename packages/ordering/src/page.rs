//! Internal per-cluster model and capture links shared by the solver stages.

use std::collections::BTreeMap;

use bocr_ocr_models::{PageLabel, QualityGrade};
use bocr_ordering_models::{FusedLine, Observation, ObservationId, PageKey, SpreadSide};

use crate::continuity::Boundary;

/// One physical page (cluster) during solving.
#[derive(Clone, Debug)]
pub struct Page {
    /// Cluster key (smallest member id).
    pub key: PageKey,
    /// Member observation ids, ascending.
    pub members: Vec<ObservationId>,
    /// Best shot.
    pub best: ObservationId,
    /// Fused lines.
    pub lines: Vec<FusedLine>,
    /// Best member grade.
    pub grade: QualityGrade,
    /// Boundary features of the fused text.
    pub boundary: Boundary,
    /// Smallest capture sequence number among members.
    pub min_seq: u64,
    /// Noisy-OR combined confidence per printed label read by members.
    pub votes: BTreeMap<PageLabel, f32>,
    /// Members captured as the left page of a spread (expect even).
    pub left_shots: u32,
    /// Members captured as the right page of a spread (expect odd).
    pub right_shots: u32,
    /// Label set by the user.
    pub user_label: Option<PageLabel>,
    /// Whether the text reads like the book (most alphabetic words are
    /// dictionary words). Junk captures are not given inferred labels.
    pub wordlike: bool,
    /// Whether a text shot showed the top of the page (see
    /// `PageSlot::top_seen`).
    pub top_seen: bool,
    /// Whether a text shot showed the bottom of the page.
    pub bottom_seen: bool,
}

/// Noisy-OR combined confidence per printed label read by `members`.
#[must_use]
pub fn number_votes(members: &[&Observation]) -> BTreeMap<PageLabel, f32> {
    let mut misses: BTreeMap<PageLabel, f32> = BTreeMap::new();
    for number in members.iter().filter_map(|obs| obs.printed_number.as_ref()) {
        let miss = misses.entry(number.label).or_insert(1.0);
        *miss *= 1.0 - number.confidence.clamp(0.0, 0.99);
    }
    misses
        .into_iter()
        .map(|(label, miss)| (label, 1.0 - miss))
        .collect()
}

impl Page {
    /// Builds the page from its member observations.
    #[must_use]
    pub fn new(
        members: &[&Observation],
        best: ObservationId,
        lines: Vec<FusedLine>,
        user_label: Option<PageLabel>,
    ) -> Self {
        let text = lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Self {
            key: members.iter().map(|obs| obs.id).min().unwrap_or_default(),
            members: members.iter().map(|obs| obs.id).collect(),
            best,
            lines,
            grade: members
                .iter()
                .map(|obs| obs.grade)
                .max()
                .unwrap_or(QualityGrade::Poor),
            boundary: Boundary::new(&text),
            min_seq: members.iter().map(|obs| obs.seq).min().unwrap_or_default(),
            votes: number_votes(members),
            left_shots: count_side(members, SpreadSide::Left),
            right_shots: count_side(members, SpreadSide::Right),
            user_label,
            wordlike: is_wordlike(&text),
            top_seen: false,
            bottom_seen: false,
        }
    }

    /// Whether the page was captured as a spread side whose parity matches
    /// `value` (`Some(true)`), contradicts it (`Some(false)`), or there is no
    /// side evidence (`None`).
    #[must_use]
    pub const fn parity_matches(&self, value: u32) -> Option<bool> {
        let (agree, disagree) = if value.is_multiple_of(2) {
            (self.left_shots, self.right_shots)
        } else {
            (self.right_shots, self.left_shots)
        };
        if agree == 0 && disagree == 0 {
            None
        } else {
            Some(agree >= disagree)
        }
    }
}

/// Whether at least half of the (up to 40 first) alphabetic words are
/// dictionary words; pages without such words count as wordlike.
fn is_wordlike(text: &str) -> bool {
    let words: Vec<&str> = text
        .split_whitespace()
        .filter(|word| bocr_lexicon::is_alphabetic(word))
        .take(40)
        .collect();
    let known = words
        .iter()
        .filter(|word| bocr_lexicon::is_word(word))
        .count();
    words.is_empty() || known * 2 >= words.len()
}

fn count_side(members: &[&Observation], side: SpreadSide) -> u32 {
    u32::try_from(members.iter().filter(|obs| obs.side == side).count()).unwrap_or(u32::MAX)
}

/// Weight factor for a following capture that revisits an earlier page.
const REVISIT_WEIGHT: f32 = 0.25;

/// A capture-adjacent page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor {
    /// Page index.
    pub page: usize,
    /// 1.0 for the nearest capture, 0.5 for the second nearest (× 0.25 for
    /// a following capture that revisits an earlier-captured page).
    pub weight: f32,
    /// Whether the neighbor was captured before this page.
    pub before: bool,
    /// 1 for the nearest capture, 2 for the second nearest.
    pub rank: u8,
}

/// Capture-order relations between pages.
#[derive(Clone, Debug, Default)]
pub struct Links {
    /// Capture neighbors per page (not same still, same page or partner).
    pub neighbors: Vec<Vec<Neighbor>>,
    /// Spread partners per page: `(page, delta)` where the partner's label
    /// should be this page's label + `delta`.
    pub partners: Vec<Vec<(usize, i64)>>,
}

impl Links {
    /// Builds links from observations and their page index (`None` = excluded).
    #[must_use]
    pub fn new(observations: &[&Observation], page_of: &[Option<usize>], pages: usize) -> Self {
        let mut order: Vec<(u64, ObservationId, usize, i64)> = observations
            .iter()
            .zip(page_of)
            .filter_map(|(obs, page)| page.map(|page| (obs.seq, obs.id, page, obs.still_id)))
            .collect();
        order.sort_unstable();

        let mut by_still: BTreeMap<i64, Vec<(SpreadSide, usize)>> = BTreeMap::new();
        for (obs, page) in observations.iter().zip(page_of) {
            if let Some(page) = page {
                by_still
                    .entry(obs.still_id)
                    .or_default()
                    .push((obs.side, *page));
            }
        }
        let mut partner_sets: Vec<BTreeMap<usize, i64>> = vec![BTreeMap::new(); pages];
        for shots in by_still.values() {
            for &(side, page) in shots {
                for &(other_side, other) in shots {
                    if other == page {
                        continue;
                    }
                    match (side, other_side) {
                        (SpreadSide::Left, SpreadSide::Right) => {
                            partner_sets[page].insert(other, 1);
                        }
                        (SpreadSide::Right, SpreadSide::Left) => {
                            partner_sets[page].insert(other, -1);
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut first_seq = vec![u64::MAX; pages];
        for &(seq, _, page, _) in &order {
            first_seq[page] = first_seq[page].min(seq);
        }
        let mut neighbor_maps: Vec<BTreeMap<(usize, bool), (f32, u8)>> =
            vec![BTreeMap::new(); pages];
        for (position, &(seq, _, page, still)) in order.iter().enumerate() {
            let mut visit =
                |candidates: &mut dyn Iterator<Item = &(u64, ObservationId, usize, i64)>,
                 before: bool| {
                    let mut rank = 1_u8;
                    for &(_, _, other, other_still) in candidates {
                        // Spread partners are handled as pairs, not neighbors.
                        if other == page
                            || other_still == still
                            || partner_sets[page].contains_key(&other)
                        {
                            continue;
                        }
                        // A page captured next that had already been captured
                        // earlier is a revisit (the user went back): weak
                        // evidence that it follows this page.
                        let revisit = !before && first_seq[other] < seq;
                        let base = if rank == 1 { 1.0 } else { 0.5 };
                        let weight = if revisit { base * REVISIT_WEIGHT } else { base };
                        let entry = neighbor_maps[page]
                            .entry((other, before))
                            .or_insert((0.0, rank));
                        if weight > entry.0 {
                            *entry = (weight, rank);
                        }
                        rank += 1;
                        if rank > 2 {
                            break;
                        }
                    }
                };
            visit(&mut order[..position].iter().rev(), true);
            visit(&mut order[position + 1..].iter(), false);
        }

        Self {
            neighbors: neighbor_maps
                .into_iter()
                .map(|map| {
                    map.into_iter()
                        .map(|((page, before), (weight, rank))| Neighbor {
                            page,
                            weight,
                            before,
                            rank,
                        })
                        .collect()
                })
                .collect(),
            partners: partner_sets
                .into_iter()
                .map(|map| map.into_iter().collect())
                .collect(),
        }
    }
}
