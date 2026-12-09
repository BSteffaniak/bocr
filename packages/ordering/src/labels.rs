//! Page label resolution: vote, validate and correct printed page numbers.
//!
//! Each page's candidate labels are the labels its shots read, their
//! single-digit OCR confusions (`1↔7`, `3↔8`, `5↔6`, `5↔8`, `6↔8`, ...) and the
//! labels implied by spread partners (left + 1 = right). Each candidate is
//! scored:
//!
//! | signal | score |
//! |---|---|
//! | noisy-OR confidence of the shots that read it | `+vote` |
//! | not read by any shot (confusion / partner) | `-0.35` |
//! | spread side parity (Arabic: left even, right odd) agrees / disagrees | `+0.3` / `-0.6` |
//! | partner's current label is exactly label ± 1 / is something else | `+0.8` / `-0.4` |
//! | capture neighbor 1/2/3 pages behind (captured before) or ahead (after), weight `w` 1 or 0.5 | `+0.2·w` / `+0.1·w` / `+0.05·w` each |
//! | neighbors exactly one page behind and one ahead (sandwich) | `+0.35` |
//! | ≥ 2 labeled capture neighbors, none supporting | `-0.15` (`-0.4` if > 6 pages from all while the neighbors before and after agree) |
//! | another page confidently read the same label | `-0.5` |
//!
//! Spread pairs (two pages whose only partner is each other) are resolved
//! jointly: the best consecutive pair `(L, L + 1)` (plus a 0.8 bonus) competes
//! with the best independent labels.
//!
//! Scoring runs up to four synchronous (Jacobi) rounds so partner and neighbor
//! evidence propagates without depending on page order. User `SetLabel`
//! overrides are final.

use std::collections::BTreeMap;

use bocr_ocr_models::{NumeralStyle, PageLabel};

use crate::page::{Links, Page};

/// Minimum label confidence for a page to anchor the order.
pub const ANCHOR_CONFIDENCE: f32 = 0.3;

/// Bonus for a spread pair whose labels are consecutive.
const PAIR_BONUS: f32 = 0.8;

/// Bonus when a capture just before is exactly one page earlier and one
/// just after exactly one page later.
const SANDWICH: f32 = 0.35;

/// Prior for a candidate no shot read (OCR confusion or partner-derived).
const UNREAD: f32 = 0.35;

/// Penalty instead of [`UNSUPPORTED`] when the label is also more than six
/// pages from every labeled capture neighbor while the neighbors before and
/// after are within six pages of each other.
const OUTLIER: f32 = 0.4;

/// Penalty when two or more labeled capture neighbors exist and none
/// supports the label (backtracking makes this weak evidence).
const UNSUPPORTED: f32 = 0.15;

/// Minimum score for any label to be assigned.
const MIN_SCORE: f32 = 0.2;

/// Single-digit OCR confusions.
const CONFUSIONS: [&[u32]; 10] = [
    &[8, 6, 9],
    &[7, 4],
    &[7],
    &[8, 5],
    &[1, 9],
    &[6, 8, 3],
    &[8, 5, 0],
    &[1, 2],
    &[3, 6, 5, 0, 9],
    &[8, 4, 0],
];

/// Values reachable from `value` by one confusable digit substitution.
#[must_use]
pub fn confusions(value: u32) -> Vec<u32> {
    // Decimal digits, most significant first (no allocation).
    let mut buffer = [0_u32; 10];
    let mut length = 0;
    let mut rest = value;
    loop {
        buffer[length] = rest % 10;
        length += 1;
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    buffer[..length].reverse();
    let digits = &buffer[..length];
    let mut out = Vec::new();
    for (position, digit) in digits.iter().enumerate() {
        for &replacement in CONFUSIONS[*digit as usize] {
            if position == 0 && replacement == 0 {
                continue;
            }
            let candidate = digits.iter().enumerate().fold(0_u32, |acc, (i, d)| {
                acc.saturating_mul(10)
                    .saturating_add(if i == position { replacement } else { *d })
            });
            if candidate != 0 {
                out.push(candidate);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// A page's resolved label.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Resolved {
    /// The label, if any.
    pub label: Option<PageLabel>,
    /// Confidence 0-1.
    pub confidence: f32,
    /// Whether the label differs from what the shots read (corrected or
    /// derived from a partner).
    pub inferred: bool,
    /// Whether the user set it.
    pub user: bool,
}

impl Resolved {
    /// Whether the page anchors the order.
    #[must_use]
    pub fn is_anchor(&self) -> bool {
        self.label.is_some() && self.confidence >= ANCHOR_CONFIDENCE
    }
}

fn top_vote(page: &Page) -> Option<(PageLabel, f32)> {
    page.votes.iter().map(|(label, vote)| (*label, *vote)).fold(
        None,
        |best: Option<(PageLabel, f32)>, (label, vote)| match best {
            Some((_, best_vote)) if best_vote >= vote => best,
            _ => Some((label, vote)),
        },
    )
}

fn offset(label: PageLabel, delta: i64) -> Option<PageLabel> {
    let value = i64::from(label.value) + delta;
    u32::try_from(value)
        .ok()
        .filter(|value| *value > 0)
        .map(|value| PageLabel {
            style: label.style,
            value,
        })
}

/// Labels read by the page and their single-digit confusions.
fn own_candidates(page: &Page) -> Vec<PageLabel> {
    let mut out: Vec<PageLabel> = page.votes.keys().copied().collect();
    for label in page.votes.keys() {
        if label.style == NumeralStyle::Arabic {
            out.extend(confusions(label.value).into_iter().map(PageLabel::arabic));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

struct Scorer<'a> {
    pages: &'a [Page],
    links: &'a Links,
    current: &'a [Resolved],
    /// [`own_candidates`] per page.
    own: &'a [Vec<PageLabel>],
    /// Labels confidently read by pages: label -> pages.
    claimed: BTreeMap<PageLabel, Vec<usize>>,
}

impl Scorer<'_> {
    /// Labels read by the page and their single-digit confusions.
    fn own_candidates(&self, index: usize) -> Vec<PageLabel> {
        self.own[index].clone()
    }

    fn candidates(&self, index: usize) -> Vec<PageLabel> {
        let mut out = self.own_candidates(index);
        for &(partner, delta) in &self.links.partners[index] {
            if let Some(label) = self.current[partner].label {
                // Front matter often ends on a verso next to arabic page 1,
                // so roman labels are never derived from a partner.
                if label.style == NumeralStyle::Arabic {
                    out.extend(offset(label, -delta));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Score from the page's own reads, parity, capture neighbors and
    /// competing claims (everything except spread partners).
    fn alone(&self, index: usize, label: PageLabel) -> f32 {
        let page = &self.pages[index];
        let mut score = page.votes.get(&label).copied().unwrap_or(-UNREAD);
        if label.style == NumeralStyle::Arabic {
            match page.parity_matches(label.value) {
                Some(true) => score += 0.3,
                Some(false) => score -= 0.6,
                None => {}
            }
        }
        let mut labeled = 0;
        let mut nearest = u32::MAX;
        let mut supported = false;
        let (mut exact_before, mut exact_after) = (false, false);
        for neighbor in &self.links.neighbors[index] {
            let Some(other) = self.current[neighbor.page].label else {
                continue;
            };
            if other.style != label.style {
                continue;
            }
            labeled += 1;
            nearest = nearest.min(other.value.abs_diff(label.value));
            // Scanning moves forward: a page captured just before should be
            // 1-3 pages earlier, one captured just after 1-3 pages later.
            let ahead = i64::from(label.value) - i64::from(other.value);
            let expected = if neighbor.before { ahead } else { -ahead };
            let support: f32 = match expected {
                1 => 0.2,
                2 => 0.1,
                3 => 0.05,
                _ => 0.0,
            };
            if support > 0.0 {
                score = support.mul_add(neighbor.weight, score);
                supported = true;
            }
            if expected == 1 && neighbor.weight >= 0.5 {
                if neighbor.before {
                    exact_before = true;
                } else {
                    exact_after = true;
                }
            }
        }
        // Sandwiched between the pages just before and just after it.
        if exact_before && exact_after {
            score += SANDWICH;
        }
        // The neighbors before and after agree with each other (no skip in
        // between), so a label far from both is the odd one out.
        let values = |before: bool| {
            self.links.neighbors[index]
                .iter()
                .filter(move |neighbor| neighbor.before == before)
                .filter_map(|neighbor| self.current[neighbor.page].label)
                .filter(|other| other.style == label.style)
                .map(|other| other.value)
        };
        let consistent =
            labeled >= 2 && values(true).any(|b| values(false).any(|a| a.abs_diff(b) <= 6));
        if labeled >= 2 && !supported {
            score -= if nearest > 6 && consistent {
                OUTLIER
            } else {
                UNSUPPORTED
            };
        }
        if self
            .claimed
            .get(&label)
            .is_some_and(|claimants| claimants.iter().any(|claimant| *claimant != index))
        {
            score -= 0.5;
        }
        score
    }

    fn partner_term(&self, index: usize, label: PageLabel) -> f32 {
        let mut score = 0.0;
        for &(partner, delta) in &self.links.partners[index] {
            let other = self.current[partner];
            if let Some(partner_label) = other.label {
                if partner_label.style != label.style {
                    continue;
                }
                if Some(partner_label) == offset(label, delta) {
                    score += PAIR_BONUS;
                } else if other.confidence >= 0.6 {
                    score -= 0.4;
                }
            }
        }
        score
    }

    /// Resolves one page on its own (`partners`: include partner evidence).
    fn resolve(&self, index: usize, partners: bool) -> Resolved {
        let page = &self.pages[index];
        let top = top_vote(page).map(|(label, _)| label);
        let candidates = if partners {
            self.candidates(index)
        } else {
            self.own_candidates(index)
        };
        let mut scored: Vec<(f32, PageLabel)> = candidates
            .into_iter()
            .map(|label| {
                let partner = if partners {
                    self.partner_term(index, label)
                } else {
                    0.0
                };
                (self.alone(index, label) + partner, label)
            })
            .collect();
        // Highest score; ties prefer the top-voted label, then the smallest.
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then((Some(b.1) == top).cmp(&(Some(a.1) == top)))
                .then(a.1.cmp(&b.1))
        });
        let Some(&(best, label)) = scored.first() else {
            return Resolved::default();
        };
        if best < MIN_SCORE {
            return Resolved::default();
        }
        let runner_up = scored.get(1).map_or(0.0, |(score, _)| score.max(0.0));
        let confidence = (best.min(1.0) * (0.6 + best - runner_up).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        Resolved {
            label: Some(label),
            confidence,
            inferred: Some(label) != top,
            user: false,
        }
    }

    /// Resolves a spread pair (`left` + 1 = `right`) jointly: the best
    /// consistent pair of labels (plus [`PAIR_BONUS`]) against the best
    /// independent labels.
    fn resolve_pair(&self, left: usize, right: usize) -> (Resolved, Resolved) {
        let independent_left = self.resolve(left, false);
        let independent_right = self.resolve(right, false);
        let independent_score = |index: usize, resolved: &Resolved| {
            resolved.label.map_or(0.0, |label| self.alone(index, label))
        };
        let independent = independent_score(left, &independent_left)
            + independent_score(right, &independent_right);

        let mut starts = self.own_candidates(left);
        starts.extend(
            self.own_candidates(right)
                .into_iter()
                .filter_map(|label| offset(label, -1)),
        );
        starts.sort_unstable();
        starts.dedup();
        let mut pairs: Vec<(f32, f32, f32, PageLabel)> = starts
            .into_iter()
            .filter(|label| {
                label.style == NumeralStyle::Arabic
                    || (self.pages[left].votes.contains_key(label)
                        && self.pages[right].votes.contains_key(&label.next()))
            })
            .map(|label| {
                let (a, b) = (self.alone(left, label), self.alone(right, label.next()));
                (a + b + PAIR_BONUS, a, b, label)
            })
            .collect();
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.3.cmp(&y.3)));
        let Some(&(total, a, b, label)) = pairs.first() else {
            return (independent_left, independent_right);
        };
        if total < independent {
            return (independent_left, independent_right);
        }
        let second = pairs.get(1).map_or(f32::NEG_INFINITY, |pair| pair.0);
        let margin = (total - second.max(independent)).clamp(0.0, 1.0);
        // Both pages share the pair's evidence: confidence from the pair's
        // mean score and its margin over the alternatives.
        let confidence =
            ((total / 2.0).clamp(0.0, 1.0) * (0.5 + margin).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let make = |index: usize, label: PageLabel, own: f32| {
            let top = top_vote(&self.pages[index]).map(|(label, _)| label);
            Resolved {
                label: (own + PAIR_BONUS >= MIN_SCORE).then_some(label),
                confidence,
                inferred: Some(label) != top,
                user: false,
            }
        };
        (make(left, label, a), make(right, label.next(), b))
    }
}

/// Spread pairs `(left, right)`: pages whose only partner is each other.
fn spread_pairs(pages: &[Page], links: &Links) -> Vec<(usize, usize)> {
    (0..pages.len())
        .filter_map(|left| match links.partners[left].as_slice() {
            [(right, 1)] if links.partners[*right].as_slice() == [(left, -1)] => {
                Some((left, *right))
            }
            _ => None,
        })
        .filter(|(left, right)| {
            pages[*left].user_label.is_none() && pages[*right].user_label.is_none()
        })
        .collect()
}

/// Resolves every page's label.
#[must_use]
pub fn resolve(pages: &[Page], links: &Links) -> Vec<Resolved> {
    let user = |page: &Page| {
        page.user_label.map(|label| Resolved {
            label: Some(label),
            confidence: 1.0,
            inferred: false,
            user: true,
        })
    };
    let mut current: Vec<Resolved> = pages
        .iter()
        .map(|page| {
            user(page).unwrap_or_else(|| {
                top_vote(page).map_or_else(Resolved::default, |(label, vote)| Resolved {
                    label: Some(label),
                    confidence: vote,
                    inferred: false,
                    user: false,
                })
            })
        })
        .collect();
    let pairs = spread_pairs(pages, links);
    let own: Vec<Vec<PageLabel>> = pages.iter().map(own_candidates).collect();
    for _ in 0..4 {
        let mut claimed: BTreeMap<PageLabel, Vec<usize>> = BTreeMap::new();
        for (index, (page, resolved)) in pages.iter().zip(&current).enumerate() {
            if let Some(label) = resolved.label {
                let read = page.votes.get(&label).copied().unwrap_or(0.0);
                if resolved.user || (resolved.confidence >= 0.6 && read >= 0.5) {
                    claimed.entry(label).or_default().push(index);
                }
            }
        }
        let scorer = Scorer {
            pages,
            links,
            current: &current,
            own: &own,
            claimed,
        };
        let mut next: Vec<Resolved> = pages
            .iter()
            .enumerate()
            .map(|(index, page)| user(page).unwrap_or_else(|| scorer.resolve(index, true)))
            .collect();
        for &(left, right) in &pairs {
            let (a, b) = scorer.resolve_pair(left, right);
            next[left] = a;
            next[right] = b;
        }
        if next == current {
            break;
        }
        current = next;
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusion_candidates() {
        let alternatives = confusions(188);
        assert!(alternatives.contains(&158));
        assert!(alternatives.contains(&168));
        assert!(!alternatives.contains(&188));
        assert_eq!(confusions(1), vec![4, 7]);
        assert!(!confusions(80).contains(&0));
    }
}
