#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Page identity clustering, multi-shot fusion and page order solving for bocr.
//!
//! [`solve`] is a pure, deterministic function of observations and user
//! overrides (input order does not matter):
//!
//! 1. **Identity**: observations are fingerprinted (MinHash over word
//!    5-shingles of the normalized body text, plus order-aware overlap for
//!    partial shots: see [`Overlap`]) and clustered into physical pages with
//!    union-find (see [`Fingerprint`] and [`cluster`]).
//! 2. **Fusion**: each page's shots are aligned line by line (at any
//!    vertical offset) and merged word by word into the union of their text
//!    ([`fuse`]), joining lines hands cut on different sides;
//!    [`completeness`] estimates how much of each page that covers and
//!    [`page_coverage`] where on the page text is still unread.
//! 3. **Labels**: printed page numbers are voted per page, then validated
//!    and corrected using OCR digit confusions, spread parity, spread partners
//!    and capture neighbors.
//! 4. **Order**: confidently labeled pages anchor the order; unlabeled pages
//!    are inserted into the gaps between anchors by capture adjacency,
//!    spread partners and [`continuity`], and get inferred labels where the
//!    gap's free numbers allow. Without any anchors the pages are chained by
//!    capture order and continuity. User pins are applied last.
//! 5. **Gaps and issues**: numbers inside each numeral style's range with no
//!    page become [`Slot::Missing`]; issues are collected and prioritized.

mod completeness;
mod continuity;
mod coverage;
mod fusion;
mod geometry;
mod identity;
mod labels;
mod order;
mod page;
mod text;

#[cfg(feature = "testing")]
pub mod testing;

use std::collections::{BTreeMap, BTreeSet};

use bocr_ocr_models::{PageLabel, QualityGrade};
use bocr_ordering_models::{
    Issue, MissingKind, Observation, ObservationId, OrderOverride, OrderedBook, OverrideKind,
    PageSlot, Placement, Slot,
};

pub use completeness::{
    COMPLETE_ENOUGH, COMPLETENESS_MIN_PAGES, Completeness, OPENER_SHARE, completeness,
    page_text_clean,
};
pub use continuity::Boundary;
pub use coverage::{COVERAGE_COLUMNS, COVERAGE_ROWS_PER_LINE, SEEN_SHOTS, page_coverage};
pub use fusion::{
    ABSENT_MIN_SHOTS, CONSENSUS_MAX_BADNESS, CONSENSUS_MIN_CONFIDENCE, CONSENSUS_PLAUSIBLE_SHOTS,
    CONSENSUS_SHOTS, FRAGMENT_MAX_WORDS, INSERT_FLOOR_CONFIDENCE, INSERT_MAX_BADNESS,
    INSERT_MIN_CONFIDENCE, LINE_MATCH, MERGE_MIN_WORDS, PLAUSIBILITY_MARGIN, fuse,
};
pub use identity::{
    CONTAINMENT_MIN_J5, CONTAINMENT_STRONG_C5, Evidence, Fingerprint, J3_ROUTE_MIN_J5,
    LABEL_VETO_CONFIDENCE, LABEL_VETO_OVERRIDE_J5, MIN_SHINGLES, MISREAD_CHAIN_LINES,
    MISREAD_CHAIN_WORDS, MISREAD_LABEL_SIMILARITY, MISREAD_LABEL_SIZE_RATIO, MISREAD_MAJORITY,
    NOISY_LINE_CONFIDENCE, OVERSIZED_FACTOR, OVERSIZED_SAME_TEXT, Overlap, RUN_DIVERGE_LINES,
    RUN_EDGE_LINES, RUN_LINE_WORDS_PER_LINE, RUN_MAX_GAP, RUN_MAX_LINE_SKIP, RUN_MIN_EDGE_WORDS,
    RUN_MIN_LINE_WORDS, RUN_MIN_LINES, RUN_MIN_SHORT_LINE_WORDS, RUN_MIN_WORDS,
    SAME_LABEL_SIMILARITY, SAME_PAGE_CONTAINMENT, SAME_PAGE_SIMILARITY,
    UNREADABLE_LABEL_CONFIDENCE, UNREADABLE_MIN_LINES, UNREADABLE_SHARE, UNSURE_WORD_CONFIDENCE,
    evidence, fingerprint_score, is_unreadable, labels_conflict, lines_overwhelm, text_overwhelms,
};
pub use labels::{ANCHOR_CONFIDENCE, confusions};

use crate::labels::Resolved;
use crate::order::Placed;
use crate::page::{Links, Page};

/// Pages placed with confidence below this get an `UncertainOrder` issue.
pub const UNCERTAIN_ORDER: f32 = 0.5;

/// Continuity across a single missing page at or above which it is
/// `LikelyBlank`.
pub const LIKELY_BLANK_CONTINUITY: f32 = 0.9;

/// Continuity across a missing run at or below which it is `LikelyText`.
pub const LIKELY_TEXT_CONTINUITY: f32 = 0.35;

/// Probability that `a` and `b` show the same physical page.
///
/// Used for live "already captured" feedback. Observations from the same
/// still are never the same page. Scores ≥ 0.5 mean [`solve`] would cluster them together
/// (absent other observations and overrides).
#[must_use]
pub fn same_page_score(a: &Observation, b: &Observation) -> f32 {
    fingerprint_score(&Fingerprint::new(a), &Fingerprint::new(b))
}

/// Continuity 0-1: how well the text ending `prev` flows into the text
/// starting `next` (page body texts). See [`Boundary`] for the signals.
#[must_use]
pub fn continuity(prev: &str, next: &str) -> f32 {
    continuity::score(&Boundary::new(prev), &Boundary::new(next))
}

/// Overrides validated and grouped by kind, in id order.
#[derive(Default)]
struct Plan {
    detach: BTreeMap<ObservationId, i64>,
    merges: Vec<(i64, ObservationId, ObservationId)>,
    set_label: Vec<(i64, ObservationId, PageLabel)>,
    exclude: Vec<(i64, ObservationId)>,
    prefer: Vec<(i64, ObservationId)>,
    pins: Vec<(i64, ObservationId, Option<ObservationId>)>,
    acknowledged: BTreeSet<PageLabel>,
    conflicts: Vec<Vec<i64>>,
}

impl Plan {
    /// Observations the overrides name (never set aside as unreadable).
    fn named(&self) -> BTreeSet<ObservationId> {
        self.merges
            .iter()
            .flat_map(|(_, a, b)| [*a, *b])
            .chain(self.set_label.iter().map(|(_, target, _)| *target))
            .chain(self.prefer.iter().map(|(_, target)| *target))
            .chain(
                self.pins
                    .iter()
                    .flat_map(|(_, target, anchor)| [Some(*target), *anchor])
                    .flatten(),
            )
            .collect()
    }

    fn new(overrides: &[OrderOverride], known: &BTreeSet<ObservationId>) -> Self {
        let mut sorted: Vec<&OrderOverride> = overrides.iter().collect();
        sorted.sort_by_key(|o| o.id);
        let mut plan = Self::default();
        for o in sorted {
            match &o.kind {
                OverrideKind::Detach { target } if known.contains(target) => {
                    let (kept, dropped): (Vec<_>, Vec<_>) = plan
                        .merges
                        .iter()
                        .copied()
                        .partition(|(_, a, b)| a != target && b != target);
                    for (id, ..) in dropped {
                        plan.conflicts.push(vec![id, o.id]);
                    }
                    plan.merges = kept;
                    plan.detach.insert(*target, o.id);
                }
                OverrideKind::Merge { target, other }
                    if known.contains(target) && known.contains(other) =>
                {
                    for id in [target, other] {
                        if let Some(detach) = plan.detach.remove(id) {
                            plan.conflicts.push(vec![detach, o.id]);
                        }
                    }
                    plan.merges.push((o.id, *target, *other));
                }
                OverrideKind::SetLabel { target, label } if known.contains(target) => {
                    plan.set_label.push((o.id, *target, *label));
                }
                OverrideKind::Exclude { target } if known.contains(target) => {
                    plan.exclude.push((o.id, *target));
                }
                OverrideKind::PreferShot { target } if known.contains(target) => {
                    plan.prefer.push((o.id, *target));
                }
                OverrideKind::PlaceAfter { target, anchor }
                    if known.contains(target) && anchor.is_none_or(|a| known.contains(&a)) =>
                {
                    plan.pins.push((o.id, *target, *anchor));
                }
                OverrideKind::AcknowledgeMissing { label } => {
                    plan.acknowledged.insert(*label);
                }
                _ => log::debug!("ordering.override_ignored id={} unknown target", o.id),
            }
        }
        plan
    }
}

/// Clusters observations into physical pages (identity step of [`solve`],
/// honoring `Detach` and `Merge` overrides). Returns member ids per page,
/// ascending, pages ordered by key.
#[must_use]
pub fn cluster(
    observations: &[Observation],
    overrides: &[OrderOverride],
) -> Vec<Vec<ObservationId>> {
    let observations = sorted_observations(observations);
    let known: BTreeSet<ObservationId> = observations.iter().map(|o| o.id).collect();
    let plan = Plan::new(overrides, &known);
    let fingerprints: Vec<Fingerprint> = observations.iter().map(|o| Fingerprint::new(o)).collect();
    cluster_indices(&observations, &fingerprints, &plan)
        .into_iter()
        .map(|members| members.into_iter().map(|i| observations[i].id).collect())
        .collect()
}

fn sorted_observations(observations: &[Observation]) -> Vec<&Observation> {
    let mut sorted: Vec<&Observation> = observations.iter().collect();
    sorted.sort_by_key(|o| o.id);
    sorted.dedup_by_key(|o| o.id);
    sorted
}

fn cluster_indices(
    observations: &[&Observation],
    fingerprints: &[Fingerprint],
    plan: &Plan,
) -> Vec<Vec<usize>> {
    let index_of: BTreeMap<ObservationId, usize> = observations
        .iter()
        .enumerate()
        .map(|(i, o)| (o.id, i))
        .collect();
    let forced: Vec<(usize, usize)> = plan
        .merges
        .iter()
        .map(|(_, a, b)| (index_of[a], index_of[b]))
        .collect();
    let detached: BTreeSet<usize> = plan.detach.keys().map(|id| index_of[id]).collect();
    identity::cluster(fingerprints, &forced, &detached)
}

/// Latest override per cluster; reports conflicts when values differ.
fn latest_per_cluster<T: Copy + PartialEq>(
    entries: &[(i64, usize, T)],
    conflicts: &mut Vec<Vec<i64>>,
) -> BTreeMap<usize, T> {
    let mut grouped: BTreeMap<usize, Vec<(i64, T)>> = BTreeMap::new();
    for &(id, cluster, value) in entries {
        grouped.entry(cluster).or_default().push((id, value));
    }
    grouped
        .into_iter()
        .filter_map(|(cluster, values)| {
            let (_, last) = *values.last()?;
            if values.iter().any(|(_, value)| *value != last) {
                conflicts.push(values.iter().map(|(id, _)| *id).collect());
            }
            Some((cluster, last))
        })
        .collect()
}

/// Share of a stray shot's readable word triples found on other pages from
/// which it is set aside.
///
/// A stray shot forms a page alone, read [`QualityGrade::Poor`], with no page
/// number read with certainty: a view caught mid page-turn (pieces of two
/// pages) or a scrap of a page it could not join. Readable triples are three
/// dictionary words in a row. Real pages share at most 12% of their triples
/// with other pages (session 6); the mid-turn shot 62-83%.
pub const COVERED_SHARE: f32 = 0.5;
/// ... and when it has at least this many readable word triples.
pub const COVERED_MIN_TRIPLES: usize = 5;

/// Readable word triples of one line's words: three dictionary words in a
/// row, lowercased.
fn line_triples<'a>(words: impl Iterator<Item = &'a str>) -> Vec<String> {
    let words: Vec<Option<String>> = words
        .map(|word| {
            bocr_lexicon::is_word(word).then(|| {
                word.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
        })
        .collect();
    words
        .windows(3)
        .filter_map(|window| match window {
            [Some(a), Some(b), Some(c)] => Some(format!("{a} {b} {c}")),
            _ => None,
        })
        .collect()
}

/// Readable word triples of `observation`'s body (see [`line_triples`]).
fn readable_triples(observation: &Observation) -> BTreeSet<String> {
    observation
        .body
        .iter()
        .flat_map(|line| line_triples(line.words.iter().map(|word| word.text.as_str())))
        .collect()
}

/// Clusters (by index) of one shot that [`COVERED_SHARE`] sets aside.
fn covered_strays(
    observations: &[&Observation],
    clusters: &[Vec<usize>],
    named: &BTreeSet<ObservationId>,
) -> BTreeSet<usize> {
    let candidates: Vec<(usize, BTreeSet<String>)> = clusters
        .iter()
        .enumerate()
        .filter_map(|(c, members)| {
            let [only] = members.as_slice() else {
                return None;
            };
            let observation = observations[*only];
            let numbered = observation
                .printed_number
                .as_ref()
                .is_some_and(|number| number.confidence >= UNREADABLE_LABEL_CONFIDENCE);
            if numbered
                || observation.grade != QualityGrade::Poor
                || named.contains(&observation.id)
            {
                return None;
            }
            let triples = readable_triples(observation);
            (triples.len() >= COVERED_MIN_TRIPLES).then_some((c, triples))
        })
        .collect();
    if candidates.is_empty() {
        return BTreeSet::new();
    }
    let per_cluster: Vec<BTreeSet<String>> = clusters
        .iter()
        .map(|members| {
            members
                .iter()
                .flat_map(|m| readable_triples(observations[*m]))
                .collect()
        })
        .collect();
    candidates
        .into_iter()
        .filter(|(c, triples)| {
            let elsewhere = triples
                .iter()
                .filter(|triple| {
                    per_cluster
                        .iter()
                        .enumerate()
                        .any(|(other, set)| other != *c && set.contains(*triple))
                })
                .count();
            #[allow(clippy::cast_precision_loss)] // triple counts are small
            let share = elsewhere as f32 / triples.len() as f32;
            if share >= COVERED_SHARE {
                log::debug!(
                    "ordering.covered_stray observation={} share={share:.2}",
                    observations[clusters[*c][0]].id
                );
                return true;
            }
            false
        })
        .map(|(c, _)| c)
        .collect()
}

/// Solves the book: page identity, fused text, labels, order, gaps and issues.
///
/// Pure and deterministic; the order of `observations` and
/// `overrides` does not matter (observation ids must be unique; duplicates
/// are dropped).
#[must_use]
pub fn solve(observations: &[Observation], overrides: &[OrderOverride]) -> OrderedBook {
    let observations = sorted_observations(observations);
    let known: BTreeSet<ObservationId> = observations.iter().map(|o| o.id).collect();
    let mut plan = Plan::new(overrides, &known);
    let fingerprints: Vec<Fingerprint> = observations.iter().map(|o| Fingerprint::new(o)).collect();
    let clusters = cluster_indices(&observations, &fingerprints, &plan);

    let mut cluster_of: BTreeMap<ObservationId, usize> = BTreeMap::new();
    for (c, members) in clusters.iter().enumerate() {
        for &m in members {
            cluster_of.insert(observations[m].id, c);
        }
    }
    let mut conflicts = std::mem::take(&mut plan.conflicts);
    let excluded: BTreeMap<usize, i64> = plan
        .exclude
        .iter()
        .map(|(id, target)| (cluster_of[target], *id))
        .collect();
    let set_label: Vec<(i64, usize, PageLabel)> = plan
        .set_label
        .iter()
        .map(|(id, target, label)| (*id, cluster_of[target], *label))
        .collect();
    let user_labels = latest_per_cluster(&set_label, &mut conflicts);
    let prefer: Vec<(i64, usize, ObservationId)> = plan
        .prefer
        .iter()
        .map(|(id, target)| (*id, cluster_of[target], *target))
        .collect();
    let preferred = latest_per_cluster(&prefer, &mut conflicts);

    // Build pages for the clusters that are not excluded.
    let mut page_of_cluster = vec![None; clusters.len()];
    let mut pages = Vec::new();
    let named = plan.named();
    let mut unplaced = Vec::new();
    let covered = covered_strays(&observations, &clusters, &named);
    for (c, members) in clusters.iter().enumerate() {
        if excluded.contains_key(&c) {
            continue;
        }
        // A stray shot whose text is all on other pages adds nothing; mostly
        // unreadable shots that joined no readable one make no page.
        let unreadable = members.iter().all(|m| fingerprints[*m].unreadable)
            && members
                .iter()
                .all(|m| !named.contains(&observations[*m].id));
        if covered.contains(&c) || unreadable {
            unplaced.extend(members.iter().map(|m| observations[*m].id));
            continue;
        }
        page_of_cluster[c] = Some(pages.len());
        pages.push(build_page(
            &observations,
            &fingerprints,
            members,
            preferred.get(&c).copied(),
            user_labels.get(&c).copied(),
        ));
    }
    let page_of_obs: Vec<Option<usize>> = observations
        .iter()
        .map(|o| page_of_cluster[cluster_of[&o.id]])
        .collect();
    let links = Links::new(&observations, &page_of_obs, pages.len());
    let resolved = labels::resolve(&pages, &links);
    let mut placed = order::order(&pages, &resolved, &links);

    let page_of_id = |id: &ObservationId| page_of_cluster[cluster_of[id]];
    let mut pins = Vec::new();
    for &(id, target, anchor) in &plan.pins {
        let dropped = [Some(target), anchor]
            .into_iter()
            .flatten()
            .filter_map(|obs| excluded.get(&cluster_of[&obs]).copied())
            .collect::<Vec<_>>();
        if !dropped.is_empty() {
            conflicts.push([dropped, vec![id]].concat());
            continue;
        }
        let (Some(target), anchor) = (page_of_id(&target), anchor.map(|a| page_of_id(&a))) else {
            continue;
        };
        let anchor = anchor.flatten();
        pins.push((id, target, anchor));
    }
    apply_pins(&mut placed, &pins, &mut conflicts);

    log::debug!(
        "ordering.solved observations={} pages={} anchors={}",
        observations.len(),
        pages.len(),
        resolved.iter().filter(|r| r.is_anchor()).count()
    );
    let mut book = build_book(
        &mut pages,
        &resolved,
        &placed,
        &plan.acknowledged,
        conflicts,
    );
    unplaced.sort_unstable();
    log::debug!("ordering.unplaced count={}", unplaced.len());
    book.unplaced = unplaced;
    book
}

/// The page of cluster `members` (indices into `observations`): its text
/// fused from the shots read by the newest pipeline among them (older ones
/// count for its labels only), best shot `preferred` or the best text shot.
fn build_page(
    observations: &[&Observation],
    fingerprints: &[Fingerprint],
    members: &[usize],
    preferred: Option<ObservationId>,
    user_label: Option<PageLabel>,
) -> Page {
    // Mostly unreadable members (heavy smear, blur) give no text and no
    // page number vote when the page has readable ones.
    let readable: Vec<usize> = members
        .iter()
        .copied()
        .filter(|m| !fingerprints[*m].unreadable)
        .collect();
    let all_shots: Vec<&Observation> = members.iter().map(|m| observations[*m]).collect();
    let members: &[usize] = if readable.is_empty() {
        members
    } else {
        &readable
    };
    let shots: Vec<&Observation> = members.iter().map(|m| observations[*m]).collect();
    let newest = shots.iter().map(|o| o.pipeline_version).max().unwrap_or(0);
    let text_members: Vec<usize> = members
        .iter()
        .copied()
        .filter(|m| observations[*m].pipeline_version == newest)
        .collect();
    let text_shots: Vec<&Observation> = text_members.iter().map(|m| observations[*m]).collect();
    let best_text = text_shots
        .iter()
        .max_by(|a, b| {
            a.quality_score
                .total_cmp(&b.quality_score)
                .then(b.id.cmp(&a.id))
        })
        .map_or(0, |o| o.id);
    let best = preferred.unwrap_or(best_text);
    let base = if text_shots.iter().any(|o| o.id == best) {
        best
    } else {
        best_text
    };
    let hashes: Vec<&[u64]> = text_members
        .iter()
        .map(|m| fingerprints[*m].word_hashes.as_slice())
        .collect();
    let lines = fusion::fuse_hashed(&text_shots, base, &hashes);
    let (top_seen, bottom_seen) = coverage::ends_seen(&lines, &text_shots);
    let mut page = Page::new(&all_shots, best, lines, user_label);
    page.votes = page::number_votes(&shots);
    page.top_seen = top_seen;
    page.bottom_seen = bottom_seen;
    page
}

fn apply_pins(
    placed: &mut Vec<Placed>,
    pins: &[(i64, usize, Option<usize>)],
    conflicts: &mut Vec<Vec<i64>>,
) {
    let mut applied = Vec::new();
    for &(id, target, anchor) in pins {
        if anchor == Some(target) {
            conflicts.push(vec![id]);
            continue;
        }
        let Some(from) = placed.iter().position(|p| p.page == target) else {
            continue;
        };
        let mut moved = placed.remove(from);
        moved.placement = Placement::Pinned;
        moved.confidence = 1.0;
        let to = match anchor {
            None => 0,
            Some(anchor) => {
                let Some(position) = placed.iter().position(|p| p.page == anchor) else {
                    placed.insert(from, moved);
                    continue;
                };
                position + 1
            }
        };
        placed.insert(to, moved);
        applied.push((id, target, anchor));
    }
    for (i, &(id, target, anchor)) in applied.iter().enumerate() {
        let position = placed.iter().position(|p| p.page == target);
        let satisfied = anchor.map_or_else(
            || position == Some(0),
            |anchor| {
                placed
                    .iter()
                    .position(|p| p.page == anchor)
                    .zip(position)
                    .is_some_and(|(a, t)| t == a + 1)
            },
        );
        if !satisfied {
            let mine = [Some(target), anchor];
            let mut ids = vec![id];
            ids.extend(
                applied[i + 1..]
                    .iter()
                    .filter(|(_, t, a)| mine.contains(&Some(*t)) || mine.contains(a))
                    .map(|(later, ..)| *later),
            );
            conflicts.push(ids);
        }
    }
}

fn missing_kind(run: u32, flow: f32) -> MissingKind {
    if run >= 3 || flow <= LIKELY_TEXT_CONTINUITY {
        MissingKind::LikelyText
    } else if run == 1 && flow >= LIKELY_BLANK_CONTINUITY {
        MissingKind::LikelyBlank
    } else {
        MissingKind::Unknown
    }
}

fn build_book(
    pages: &mut [Page],
    resolved: &[Resolved],
    placed: &[Placed],
    acknowledged: &BTreeSet<PageLabel>,
    conflicts: Vec<Vec<i64>>,
) -> OrderedBook {
    let present: BTreeSet<PageLabel> = placed.iter().filter_map(|p| p.label).collect();
    let first_with: BTreeMap<PageLabel, usize> = placed
        .iter()
        .rev()
        .filter_map(|p| p.label.map(|label| (label, p.page)))
        .collect();
    let mut slots = Vec::new();
    let mut emitted = BTreeSet::new();
    let mut issues: Vec<(u8, usize, Issue)> = Vec::new();
    for p in placed {
        // Each page is placed once: its lines move into the slot.
        let lines = std::mem::take(&mut pages[p.page].lines);
        let page = &pages[p.page];
        let position = slots.len();
        slots.push(Slot::Page(PageSlot {
            key: page.key,
            members: page.members.clone(),
            best: page.best,
            label: p.label,
            label_inferred: p.label_inferred,
            placement: p.placement,
            confidence: p.confidence,
            grade: page.grade,
            suspect_lines: u32::try_from(lines.iter().filter(|line| line.suspect).count())
                .unwrap_or(u32::MAX),
            lines,
            top_seen: page.top_seen,
            bottom_seen: page.bottom_seen,
        }));
        issues.extend(page_issues(page, p, position));
        let Some(label) = p.label else { continue };
        if !emitted.insert(label) {
            continue;
        }
        let Some(next) = present
            .range(label.next()..)
            .next()
            .filter(|next| next.style == label.style)
        else {
            continue;
        };
        let run = next.value - label.value - 1;
        if run == 0 {
            continue;
        }
        let flow = continuity::score(&page.boundary, &pages[first_with[next]].boundary);
        let kind = missing_kind(run, flow);
        for value in label.value + 1..next.value {
            let missing = PageLabel {
                style: label.style,
                value,
            };
            let acknowledged = acknowledged.contains(&missing);
            if !acknowledged {
                let rank = if kind == MissingKind::LikelyText {
                    0
                } else {
                    4
                };
                issues.push((
                    rank,
                    slots.len(),
                    Issue::Missing {
                        label: missing,
                        kind,
                    },
                ));
            }
            slots.push(Slot::Missing {
                label: missing,
                kind,
                acknowledged,
            });
        }
    }

    issues.extend(duplicate_issues(pages, resolved, placed));
    issues.extend(conflict_issues(conflicts));
    issues.sort_by_key(|(rank, position, _)| (*rank, *position));
    OrderedBook {
        slots,
        issues: issues.into_iter().map(|(.., issue)| issue).collect(),
        unplaced: Vec::new(),
    }
}

/// `DuplicateLabel` issues: confident labels claimed by more than one page.
fn duplicate_issues(
    pages: &[Page],
    resolved: &[Resolved],
    placed: &[Placed],
) -> Vec<(u8, usize, Issue)> {
    let mut out = Vec::new();
    let position_of: BTreeMap<usize, usize> = placed
        .iter()
        .enumerate()
        .map(|(i, p)| (p.page, i))
        .collect();
    let mut claims: BTreeMap<PageLabel, Vec<usize>> = BTreeMap::new();
    for p in placed {
        let r = resolved[p.page];
        if let Some(label) = p.label
            && r.label == Some(label)
            && (r.user || r.is_anchor())
        {
            claims.entry(label).or_default().push(p.page);
        }
    }
    for (label, claimants) in claims {
        if claimants.len() > 1 {
            let position = claimants.iter().map(|c| position_of[c]).min().unwrap_or(0);
            let mut keys: Vec<_> = claimants.iter().map(|c| pages[*c].key).collect();
            keys.sort_unstable();
            out.push((2, position, Issue::DuplicateLabel { label, keys }));
        }
    }
    out
}

/// `OverrideConflict` issues, deduplicated and sorted.
fn conflict_issues(conflicts: Vec<Vec<i64>>) -> Vec<(u8, usize, Issue)> {
    let mut out = Vec::new();
    let mut conflicts = conflicts;
    for ids in &mut conflicts {
        ids.sort_unstable();
        ids.dedup();
    }
    conflicts.sort();
    conflicts.dedup();
    for ids in conflicts {
        out.push((6, usize::MAX, Issue::OverrideConflict { overrides: ids }));
    }
    out
}

/// `LowQuality` and `UncertainOrder` issues of one placed page.
fn page_issues(page: &Page, p: &Placed, position: usize) -> Vec<(u8, usize, Issue)> {
    let mut issues = Vec::new();
    match page.grade {
        QualityGrade::Poor => issues.push((
            1,
            position,
            Issue::LowQuality {
                key: page.key,
                grade: page.grade,
            },
        )),
        QualityGrade::Acceptable => issues.push((
            5,
            position,
            Issue::LowQuality {
                key: page.key,
                grade: page.grade,
            },
        )),
        QualityGrade::Good => {}
    }
    if p.confidence < UNCERTAIN_ORDER && p.placement != Placement::Pinned {
        issues.push((
            3,
            position,
            Issue::UncertainOrder {
                key: page.key,
                confidence: p.confidence,
            },
        ));
    }
    issues
}
