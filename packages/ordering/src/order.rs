//! Page ordering: anchors by label, unlabeled pages inserted into the gaps
//! between anchors, label inference for gap pages, and a continuity/capture
//! chain when nothing is labeled.

use std::collections::{BTreeMap, BTreeSet};

use bocr_ocr_models::PageLabel;
use bocr_ordering_models::Placement;

use crate::continuity;
use crate::labels::Resolved;
use crate::page::{Links, Page};

/// Largest number of units in one gap ordered by exhaustive permutation.
const MAX_PERMUTE: usize = 6;

/// Weight factor per hop when following unanchored capture neighbors.
const CHAIN_DECAY: f32 = 0.8;

/// Largest gap capacity for which labels are inferred.
const MAX_INFER_CAPACITY: u32 = 64;

/// A page in its solved position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    /// Page index.
    pub page: usize,
    /// Why it is there.
    pub placement: Placement,
    /// Confidence 0-1.
    pub confidence: f32,
    /// Final label.
    pub label: Option<PageLabel>,
    /// Whether the label was inferred.
    pub label_inferred: bool,
}

struct Solver<'a> {
    pages: &'a [Page],
    labels: &'a [Resolved],
    links: &'a Links,
    anchors: Vec<usize>,
    anchor_pos: Vec<Option<usize>>,
}

/// A group of unlabeled pages that move together (spread partners).
#[derive(Clone, Debug)]
struct Unit {
    pages: Vec<usize>,
    min_seq: u64,
}

impl Unit {
    fn first(&self) -> usize {
        self.pages[0]
    }

    fn last(&self) -> usize {
        self.pages[self.pages.len() - 1]
    }
}

impl Solver<'_> {
    fn cont(&self, a: usize, b: usize) -> f32 {
        continuity::score(&self.pages[a].boundary, &self.pages[b].boundary)
    }

    fn anchor_label(&self, position: usize) -> PageLabel {
        self.labels[self.anchors[position]]
            .label
            .unwrap_or(PageLabel::arabic(0))
    }

    /// Gap `g` lies before anchor `g` (gap `anchors.len()` is after the last).
    /// `None` = unbounded.
    fn capacity(&self, gap: usize) -> Option<u32> {
        if gap == 0 || gap == self.anchors.len() {
            return None;
        }
        let (prev, next) = (self.anchor_label(gap - 1), self.anchor_label(gap));
        (prev.style == next.style).then(|| next.value.saturating_sub(prev.value).saturating_sub(1))
    }

    fn fits(&self, gap: usize, label: PageLabel) -> bool {
        (gap == 0 || self.anchor_label(gap - 1) < label)
            && (gap == self.anchors.len() || label < self.anchor_label(gap))
    }

    /// Anchored capture neighbors of `page` as `(expected gap, weight)`,
    /// following chains of unanchored neighbors up to three steps.
    fn expectations(&self, page: usize) -> Vec<(usize, f32)> {
        let mut out = Vec::new();
        for &(partner, delta) in &self.links.partners[page] {
            if let Some(position) = self.anchor_pos[partner] {
                out.push((if delta > 0 { position } else { position + 1 }, 3.0));
            }
        }
        // Second-nearest anchored captures: one page may lie in between, so
        // split the weight over the adjacent and the next gap.
        for n in &self.links.neighbors[page] {
            if let (2, Some(position)) = (n.rank, self.anchor_pos[n.page]) {
                let (near, far) = if n.before {
                    (position + 1, position + 2)
                } else {
                    (position, position.saturating_sub(1))
                };
                out.push((near, n.weight / 2.0));
                if far <= self.anchors.len() {
                    out.push((far, n.weight / 2.0));
                }
            }
        }
        let mut frontier: Vec<(usize, f32, bool)> = self.links.neighbors[page]
            .iter()
            .filter(|n| n.rank == 1 || self.anchor_pos[n.page].is_none())
            .map(|n| (n.page, n.weight, n.before))
            .collect();
        let mut seen = BTreeSet::from([page]);
        for _ in 0..3 {
            let mut next = Vec::new();
            for (other, weight, before) in frontier {
                if !seen.insert(other) {
                    continue;
                }
                if let Some(position) = self.anchor_pos[other] {
                    out.push((if before { position + 1 } else { position }, weight));
                } else {
                    next.extend(
                        self.links.neighbors[other]
                            .iter()
                            .filter(|n| n.before == before)
                            .map(|n| (n.page, weight * n.weight * CHAIN_DECAY, before)),
                    );
                }
            }
            frontier = next;
        }
        out
    }

    fn units(&self) -> Vec<Unit> {
        let free: Vec<usize> = (0..self.pages.len())
            .filter(|page| self.anchor_pos[*page].is_none())
            .collect();
        let mut parent: Vec<usize> = (0..self.pages.len()).collect();
        let find = |parent: &mut Vec<usize>, mut x: usize| {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for &page in &free {
            for &(partner, _) in &self.links.partners[page] {
                if self.anchor_pos[partner].is_none() {
                    let (a, b) = (find(&mut parent, page), find(&mut parent, partner));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &page in &free {
            let root = find(&mut parent, page);
            groups.entry(root).or_default().push(page);
        }
        let mut units: Vec<Unit> = groups
            .into_values()
            .map(|mut pages| {
                pages.sort_by_key(|page| {
                    let p = &self.pages[*page];
                    let side = match p.left_shots.cmp(&p.right_shots) {
                        std::cmp::Ordering::Greater => 0,
                        std::cmp::Ordering::Equal => 1,
                        std::cmp::Ordering::Less => 2,
                    };
                    (side, p.min_seq, p.key)
                });
                let min_seq = pages
                    .iter()
                    .map(|page| self.pages[*page].min_seq)
                    .min()
                    .unwrap_or_default();
                Unit { pages, min_seq }
            })
            .collect();
        units.sort_by_key(|unit| (unit.min_seq, self.pages[unit.first()].key));
        units
    }

    /// Score of `unit` in `gap` split into (capture adjacency, continuity and
    /// label hints), without the capacity term.
    fn gap_score(&self, unit: &Unit, expectations: &[(usize, f32)], gap: usize) -> (f32, f32) {
        let adjacency: f32 = expectations
            .iter()
            .map(|&(expected, weight)| match expected.abs_diff(gap) {
                0 => weight,
                1 => weight * 0.4,
                _ => 0.0,
            })
            .sum();
        let prev = gap.checked_sub(1).map(|position| self.anchors[position]);
        let next = self.anchors.get(gap).copied();
        let into = prev.map_or(0.5, |prev| self.cont(prev, unit.first()));
        let out = next.map_or(0.5, |next| self.cont(unit.last(), next));
        // Inserting a page between consecutive numbers breaks their direct
        // join; where numbers are free, a missing page explains a break just
        // as well, so the baseline is neutral.
        let direct = match (prev, next, self.capacity(gap)) {
            (Some(prev), Some(next), Some(0)) => self.cont(prev, next),
            _ => 0.5,
        };
        let hint: f32 = unit
            .pages
            .iter()
            .filter_map(|page| {
                let label = self.labels[*page].label?;
                let read = self.pages[*page].votes.get(&label).copied().unwrap_or(0.0);
                self.fits(gap, label).then(|| 2.0f32.mul_add(read, 0.8))
            })
            .sum();
        (1.5 * adjacency, into + out - direct + hint)
    }

    /// Candidate gaps of `unit` with their (adjacency, other) scores.
    fn gap_options(&self, unit: &Unit) -> Vec<(usize, f32, f32)> {
        let expectations: Vec<(usize, f32)> = unit
            .pages
            .iter()
            .flat_map(|page| self.expectations(*page))
            .collect();
        let gaps = self.anchors.len() + 1;
        let mut candidates: BTreeSet<usize> = BTreeSet::new();
        for &(expected, _) in &expectations {
            candidates.extend(expected.saturating_sub(1)..=(expected + 1).min(gaps - 1));
        }
        for page in &unit.pages {
            if let Some(label) = self.labels[*page].label {
                let first = self
                    .anchors
                    .partition_point(|anchor| self.labels[*anchor].label < Some(label));
                candidates.extend(first.saturating_sub(1)..=(first + 1).min(gaps - 1));
            }
        }
        if candidates.is_empty() {
            candidates.extend(0..gaps);
        }
        candidates
            .into_iter()
            .map(|gap| {
                let (adjacency, other) = self.gap_score(unit, &expectations, gap);
                (gap, adjacency, other)
            })
            .collect()
    }

    /// Capacity term: free numbers left in the gap vs. the unit's size.
    fn capacity_score(remaining: Option<u32>, size: usize) -> f32 {
        let size = u32::try_from(size).unwrap_or(u32::MAX);
        match remaining {
            None => 0.0,
            Some(0) => -2.5,
            Some(free) if free >= size => 0.3,
            Some(_) => -0.5,
        }
    }

    /// Best gap for one unit given the remaining capacities:
    /// `(total, gap, confidence, placement)`.
    fn best_gap(
        options: &[(usize, f32, f32)],
        remaining: &[Option<u32>],
        size: usize,
    ) -> (f32, usize, f32, Placement) {
        let mut best: Option<(f32, usize, f32, f32)> = None;
        let mut second = f32::NEG_INFINITY;
        for &(gap, adjacency, other) in options {
            let total = adjacency + other + Self::capacity_score(remaining[gap], size);
            match best {
                Some((best_total, ..)) if total <= best_total => second = second.max(total),
                _ => {
                    if let Some((best_total, ..)) = best {
                        second = second.max(best_total);
                    }
                    best = Some((total, gap, adjacency, other));
                }
            }
        }
        let (total, gap, adjacency, other) = best.unwrap_or((0.0, 0, 0.0, 0.0));
        let margin = if second.is_finite() {
            total - second
        } else {
            1.0
        };
        let confidence = (1.0 - (-margin).exp()).clamp(0.05, 0.95);
        let placement = if other > adjacency {
            Placement::Continuity
        } else {
            Placement::CaptureOrder
        };
        (total, gap, confidence, placement)
    }

    /// Assigns units to gaps greedily, most confident placement first, so
    /// that earlier assignments use up the gaps' free numbers.
    fn assign(&self, units: &[Unit]) -> Vec<(usize, f32, Placement)> {
        let gaps = self.anchors.len() + 1;
        let mut remaining: Vec<Option<u32>> = (0..gaps).map(|gap| self.capacity(gap)).collect();
        let options: Vec<Vec<(usize, f32, f32)>> =
            units.iter().map(|unit| self.gap_options(unit)).collect();
        // Junk-like pages do not take up page numbers.
        let sizes: Vec<usize> = units
            .iter()
            .map(|unit| {
                unit.pages
                    .iter()
                    .filter(|page| self.pages[**page].wordlike)
                    .count()
            })
            .collect();
        let mut result = vec![(0, 0.0, Placement::CaptureOrder); units.len()];
        let mut pending: Vec<usize> = (0..units.len()).collect();
        while !pending.is_empty() {
            let mut pick: Option<(f32, usize, usize, f32, Placement)> = None;
            for (slot, &unit) in pending.iter().enumerate() {
                let (total, gap, confidence, placement) =
                    Self::best_gap(&options[unit], &remaining, sizes[unit]);
                if pick.is_none_or(|(best, ..)| total > best) {
                    pick = Some((total, slot, gap, confidence, placement));
                }
            }
            let Some((_, slot, gap, confidence, placement)) = pick else {
                break;
            };
            let unit = pending.remove(slot);
            let size = u32::try_from(sizes[unit]).unwrap_or(u32::MAX);
            if let Some(free) = remaining[gap].as_mut() {
                *free = free.saturating_sub(size);
            }
            result[unit] = (gap, confidence, placement);
        }
        result
    }

    fn order_gap(&self, gap: usize, mut units: Vec<&Unit>) -> Vec<Unit> {
        let prev = gap.checked_sub(1).map(|position| self.anchors[position]);
        let next = self.anchors.get(gap).copied();
        units.sort_by_key(|unit| (unit.min_seq, self.pages[unit.first()].key));
        if units.len() > 1 && units.len() <= MAX_PERMUTE {
            let score = |order: &[&Unit]| -> f32 {
                let mut total = prev.map_or(0.0, |prev| self.cont(prev, order[0].first()));
                total += next.map_or(0.0, |next| self.cont(order[order.len() - 1].last(), next));
                for pair in order.windows(2) {
                    total += self.cont(pair[0].last(), pair[1].first());
                    if pair[0].min_seq < pair[1].min_seq {
                        total += 0.4;
                    }
                }
                total
            };
            let mut best_order = units.clone();
            let mut best_score = score(&units);
            let mut indices: Vec<usize> = (0..units.len()).collect();
            while next_permutation(&mut indices) {
                let candidate: Vec<&Unit> = indices.iter().map(|i| units[*i]).collect();
                let candidate_score = score(&candidate);
                if candidate_score > best_score + 1e-6 {
                    best_score = candidate_score;
                    best_order = candidate;
                }
            }
            units = best_order;
        }
        units.into_iter().cloned().collect()
    }

    /// Pages before the first anchor or the first anchor of a new numeral
    /// style (value `v`) directly precede it: the last `min(n, v - 1)` of
    /// them get `v - k ..= v - 1` (e.g. an unnumbered
    /// chapter opener before page 2 is page 1); earlier ones stay unlabeled.
    fn infer_leading(&self, gap: usize, pages: &[usize]) -> Option<Vec<Option<PageLabel>>> {
        let first = self.anchor_label(gap);
        let n = pages.len();
        let k = n.min(usize::try_from(first.value.saturating_sub(1)).ok()?);
        if k == 0 {
            return None;
        }
        let k32 = u32::try_from(k).ok()?;
        Some(
            (0..n)
                .map(|i| {
                    (i >= n - k).then(|| PageLabel {
                        style: first.style,
                        value: first.value - k32 + u32::try_from(i - (n - k)).unwrap_or(0),
                    })
                })
                .collect(),
        )
    }

    /// Assigns increasing labels from the gap's free numbers to its pages.
    fn infer_labels(&self, gap: usize, pages: &[usize]) -> Option<Vec<Option<PageLabel>>> {
        if pages.is_empty() || gap == self.anchors.len() {
            return None;
        }
        // Before the first anchor, or at a roman -> arabic boundary: the
        // pages lead into the next anchor's numbering.
        if gap == 0 || self.anchor_label(gap - 1).style != self.anchor_label(gap).style {
            return self.infer_leading(gap, pages);
        }
        let capacity = self.capacity(gap)?;
        let n = pages.len();
        let c = usize::try_from(capacity).ok()?;
        if n == 0 || n > c || capacity > MAX_INFER_CAPACITY {
            return None;
        }
        let prev_anchor = self.anchors[gap - 1];
        let next_anchor = self.anchors[gap];
        let base = self.anchor_label(gap - 1);
        let value = |slot: usize| base.value + 1 + u32::try_from(slot).unwrap_or(0);
        let node = |i: usize, slot: usize| -> f32 {
            let page = &self.pages[pages[i]];
            let mut score = match page.parity_matches(value(slot)) {
                Some(true) => 1.0,
                Some(false) => -1.0,
                None => 0.0,
            };
            if self.labels[pages[i]].label.map(|label| label.value) == Some(value(slot)) {
                score += 1.5;
            }
            if i == 0 {
                let flow = self.cont(prev_anchor, pages[0]) - 0.5;
                score += if slot == 0 { flow } else { -flow };
            }
            if i == n - 1 {
                let flow = self.cont(pages[n - 1], next_anchor) - 0.5;
                score += if slot == c - 1 { flow } else { -flow };
            }
            score
        };
        // best[i][s]: best score with page i at slot s; from[i][s]: previous slot.
        let mut best = vec![vec![f32::NEG_INFINITY; c]; n];
        let mut from = vec![vec![0_usize; c]; n];
        for (slot, cell) in best[0].iter_mut().enumerate() {
            *cell = node(0, slot);
        }
        for i in 1..n {
            let flow = self.cont(pages[i - 1], pages[i]) - 0.5;
            let (done, rest) = best.split_at_mut(i);
            let previous_row = &done[i - 1];
            for slot in i..c {
                let mut choice = (f32::NEG_INFINITY, 0);
                for (previous, value) in previous_row.iter().enumerate().take(slot).skip(i - 1) {
                    let transition = if previous + 1 == slot {
                        flow + 0.1
                    } else {
                        -flow
                    };
                    if value + transition > choice.0 {
                        choice = (value + transition, previous);
                    }
                }
                rest[0][slot] = choice.0 + node(i, slot);
                from[i][slot] = choice.1;
            }
        }
        let mut slot = (0..c)
            .rev()
            .max_by(|a, b| best[n - 1][*a].total_cmp(&best[n - 1][*b]))?;
        let mut slots = vec![0; n];
        for i in (0..n).rev() {
            slots[i] = slot;
            slot = from[i][slot];
        }
        Some(
            slots
                .into_iter()
                .map(|slot| {
                    Some(PageLabel {
                        style: base.style,
                        value: value(slot),
                    })
                })
                .collect(),
        )
    }

    fn solve(&self) -> Vec<Placed> {
        let units = self.units();
        let gaps = self.anchors.len() + 1;
        let mut by_gap: Vec<Vec<&Unit>> = vec![Vec::new(); gaps];
        let mut unit_meta = BTreeMap::new();
        for (unit, (gap, confidence, placement)) in units.iter().zip(self.assign(&units)) {
            by_gap[gap].push(unit);
            for page in &unit.pages {
                unit_meta.insert(*page, (confidence, placement));
            }
        }
        let mut out = Vec::with_capacity(self.pages.len());
        for (gap, gap_units) in by_gap.into_iter().enumerate() {
            let ordered = self.order_gap(gap, gap_units);
            let flat: Vec<usize> = ordered.iter().flat_map(|unit| unit.pages.clone()).collect();
            let bookish: Vec<usize> = flat
                .iter()
                .copied()
                .filter(|page| self.pages[*page].wordlike)
                .collect();
            let inferred: Option<BTreeMap<usize, Option<PageLabel>>> = self
                .infer_labels(gap, &bookish)
                .map(|labels| bookish.iter().copied().zip(labels).collect());
            for page in &flat {
                let (confidence, placement) = unit_meta[page];
                let (label, label_inferred) = match inferred.as_ref().map(|labels| labels.get(page))
                {
                    Some(Some(Some(label))) => (Some(*label), true),
                    Some(_) => (None, false),
                    None => {
                        let resolved = self.labels[*page];
                        match resolved.label {
                            Some(label) if self.fits(gap, label) => {
                                (Some(label), resolved.inferred)
                            }
                            _ => (None, false),
                        }
                    }
                };
                out.push(Placed {
                    page: *page,
                    placement,
                    confidence,
                    label,
                    label_inferred,
                });
            }
            if let Some(&anchor) = self.anchors.get(gap) {
                let resolved = self.labels[anchor];
                out.push(Placed {
                    page: anchor,
                    placement: if resolved.inferred {
                        Placement::CorrectedNumber
                    } else {
                        Placement::Number
                    },
                    confidence: resolved.confidence,
                    label: resolved.label,
                    label_inferred: resolved.inferred,
                });
            }
        }
        out
    }

    /// No anchors: greedy chain from the earliest capture, preferring the
    /// next capture unless continuity clearly prefers another page.
    fn chain(&self) -> Vec<Placed> {
        let mut remaining = self.units();
        let mut out = Vec::with_capacity(self.pages.len());
        let mut last: Option<usize> = None;
        while !remaining.is_empty() {
            let pick = last.map_or(0, |last| {
                let mut best = (f32::NEG_INFINITY, 0);
                for (index, unit) in remaining.iter().enumerate() {
                    let bonus = if index == 0 { 0.8 } else { 0.0 };
                    let total = self.cont(last, unit.first()) + bonus;
                    if total > best.0 {
                        best = (total, index);
                    }
                }
                best.1
            });
            let unit = remaining.remove(pick);
            let flow = last.map(|last| self.cont(last, unit.first()));
            for page in &unit.pages {
                out.push(Placed {
                    page: *page,
                    placement: if pick == 0 {
                        Placement::CaptureOrder
                    } else {
                        Placement::Continuity
                    },
                    confidence: flow.map_or(0.4, |flow| 0.3f32.mul_add(flow, 0.2)),
                    label: self.labels[*page].label,
                    label_inferred: self.labels[*page].inferred,
                });
            }
            last = Some(unit.last());
        }
        out
    }
}

/// Lexicographic next permutation; false when `items` was the last one.
fn next_permutation(items: &mut [usize]) -> bool {
    let Some(pivot) = items.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        return false;
    };
    let Some(swap) = items.iter().rposition(|item| *item > items[pivot]) else {
        return false;
    };
    items.swap(pivot, swap);
    items[pivot + 1..].reverse();
    true
}

/// Orders all pages.
#[must_use]
pub fn order(pages: &[Page], labels: &[Resolved], links: &Links) -> Vec<Placed> {
    let mut anchors: Vec<usize> = (0..pages.len())
        .filter(|page| labels[*page].is_anchor())
        .collect();
    anchors.sort_by_key(|page| (labels[*page].label, pages[*page].min_seq, pages[*page].key));
    let mut anchor_pos = vec![None; pages.len()];
    for (position, page) in anchors.iter().enumerate() {
        anchor_pos[*page] = Some(position);
    }
    let solver = Solver {
        pages,
        labels,
        links,
        anchors,
        anchor_pos,
    };
    if solver.anchors.is_empty() {
        solver.chain()
    } else {
        solver.solve()
    }
}
