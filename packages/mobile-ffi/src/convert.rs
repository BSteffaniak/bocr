//! Core → FFI conversions.

use bocr_capture::{RegionFeedback, RegionState};
use bocr_library_models::{Book, VoiceRecord};
use bocr_mobile_core::{
    BookListing, Coverage, CoverageState, Derived, ExportFormat, FrameFeedback, PageDetail,
    ScanEvent, overview,
};
use bocr_ocr_models::QualityGrade;
use bocr_ordering_models::{
    Issue, MissingKind, OrderOverride, OverrideKind, PageSlot, Placement, Slot,
};
use bocr_text_models::{Block, BookText};
use bocr_vision_models::{CaptureHint, PageSide, Quad};

use crate::types::{
    AnchorFfi, BlockFfi, BookFfi, BookOverviewFfi, BookSummaryFfi, BookTextFfi, CaptureHintFfi,
    ChapterFfi, CoverageCellFfi, CoverageFfi, CoverageStateFfi, DetailLineFfi, DetailWordFfi,
    ExportFormatFfi, FrameFeedbackFfi, GradeFfi, IssueFfi, IssueKindFfi, MissingKindFfi,
    OverrideFfi, PageDetailFfi, PageSideFfi, PageSlotFfi, PlacementFfi, QuadFfi, RegionFeedbackFfi,
    RegionStateFfi, ScanEventFfi, SentenceFfi, ShotFfi, SlotFfi, VoiceFfi,
};

pub fn book(book: Book) -> BookFfi {
    BookFfi {
        id: book.id,
        title: book.title,
        author: book.author,
        created_at_ms: book.created_at_ms,
        updated_at_ms: book.updated_at_ms,
    }
}

pub fn listing(listing: BookListing) -> BookSummaryFfi {
    BookSummaryFfi {
        cover_image_path: listing.summary.cover_image_path,
        book: book(listing.summary.book),
        page_count: listing.page_count,
        missing_count: listing.missing_count,
        issue_count: listing.issue_count,
        progress: listing.progress,
    }
}

pub const fn side(side: PageSide) -> PageSideFfi {
    match side {
        PageSide::Single => PageSideFfi::Single,
        PageSide::Left => PageSideFfi::Left,
        PageSide::Right => PageSideFfi::Right,
    }
}

pub fn quad(quad: &Quad) -> QuadFfi {
    QuadFfi {
        points: quad.corners.iter().flat_map(|p| [p.x, p.y]).collect(),
    }
}

pub const fn hint(hint: CaptureHint) -> CaptureHintFfi {
    match hint {
        CaptureHint::HoldStill => CaptureHintFfi::HoldStill,
        CaptureHint::ReduceGlare => CaptureHintFfi::ReduceGlare,
        CaptureHint::MoveBack => CaptureHintFfi::MoveBack,
        CaptureHint::MoveCloser => CaptureHintFfi::MoveCloser,
        CaptureHint::Occluded => CaptureHintFfi::Occluded,
        CaptureHint::TooDark => CaptureHintFfi::TooDark,
    }
}

pub const fn grade(grade: QualityGrade) -> GradeFfi {
    match grade {
        QualityGrade::Poor => GradeFfi::Poor,
        QualityGrade::Acceptable => GradeFfi::Acceptable,
        QualityGrade::Good => GradeFfi::Good,
    }
}

fn region(region: RegionFeedback) -> RegionFeedbackFfi {
    let (state, hint, label) = match region.state {
        RegionState::Settling => (RegionStateFfi::Settling, None, None),
        RegionState::Ready => (RegionStateFfi::Ready, None, None),
        RegionState::Processing => (RegionStateFfi::Processing, None, None),
        RegionState::Accepted { label } => (RegionStateFfi::Accepted, None, label),
        RegionState::Partial { label } => (RegionStateFfi::Partial, None, label),
        RegionState::Rejected(why) => (RegionStateFfi::Rejected, Some(self::hint(why)), None),
    };
    RegionFeedbackFfi {
        side: side(region.side),
        quad: quad(&region.quad),
        state,
        hint,
        tip: region.tip.map(self::hint),
        label,
        missing: region.missing.iter().map(quad).collect(),
        where_missing: region.where_missing,
    }
}

pub fn frame_feedback(feedback: FrameFeedback) -> FrameFeedbackFfi {
    FrameFeedbackFfi {
        regions: feedback.regions.into_iter().map(region).collect(),
        capture_request: feedback.capture_request,
        pending_ocr: feedback.pending_ocr,
        is_spread: feedback.is_spread,
        steady: feedback.steady,
        backlogged: feedback.backlogged,
    }
}

pub fn coverage(coverage: Coverage) -> CoverageFfi {
    CoverageFfi {
        cells: coverage
            .cells
            .into_iter()
            .map(|cell| CoverageCellFfi {
                label: cell.label,
                state: match cell.state {
                    CoverageState::Captured(QualityGrade::Good) => CoverageStateFfi::Good,
                    CoverageState::Captured(QualityGrade::Acceptable) => {
                        CoverageStateFfi::Acceptable
                    }
                    CoverageState::Captured(QualityGrade::Poor) => CoverageStateFfi::Poor,
                    CoverageState::Missing => CoverageStateFfi::Missing,
                    CoverageState::Acknowledged => CoverageStateFfi::Acknowledged,
                },
                page_key: cell.page_key,
            })
            .collect(),
        captured: coverage.captured,
        missing: coverage.missing,
        issues: coverage.issues,
    }
}

pub fn scan_event(event: ScanEvent) -> ScanEventFfi {
    match event {
        ScanEvent::QuickRead {
            trigger_id,
            side: region_side,
            label,
        } => ScanEventFfi::QuickRead {
            trigger_id,
            side: side(region_side),
            label,
        },
        ScanEvent::PageAccepted {
            observation_id,
            label,
            grade: shot_grade,
            improved,
            duplicate,
            complete,
            completeness_percent,
            unclear_lines,
        } => ScanEventFfi::PageAccepted {
            observation_id,
            label,
            grade: grade(shot_grade),
            improved,
            duplicate,
            complete,
            completeness_percent,
            unclear_lines,
        },
        ScanEvent::PageNeedsAttention {
            observation_id,
            label,
            reasons,
        } => ScanEventFfi::PageNeedsAttention {
            observation_id,
            label,
            reasons,
        },
        ScanEvent::CaptureFailed {
            trigger_id,
            message,
        } => ScanEventFfi::CaptureFailed {
            trigger_id,
            message,
        },
        ScanEvent::CoverageChanged(value) => ScanEventFfi::CoverageChanged {
            coverage: coverage(value),
        },
        ScanEvent::TargetFound { label } => ScanEventFfi::TargetFound { label },
        ScanEvent::StillRetaken { trigger_id, reason } => {
            ScanEventFfi::StillRetaken { trigger_id, reason }
        }
    }
}

const fn placement(placement: Placement) -> PlacementFfi {
    match placement {
        Placement::Pinned => PlacementFfi::Pinned,
        Placement::Number => PlacementFfi::Number,
        Placement::CorrectedNumber => PlacementFfi::CorrectedNumber,
        Placement::Continuity => PlacementFfi::Continuity,
        Placement::CaptureOrder => PlacementFfi::CaptureOrder,
    }
}

const fn missing_kind(kind: MissingKind) -> MissingKindFfi {
    match kind {
        MissingKind::LikelyText => MissingKindFfi::LikelyText,
        MissingKind::LikelyBlank => MissingKindFfi::LikelyBlank,
        MissingKind::Unknown => MissingKindFfi::Unknown,
    }
}

const PREVIEW_CHARS: usize = 160;

pub fn page_slot(page: &PageSlot, derived: &Derived) -> PageSlotFfi {
    let (text, _) = overview::page_text(derived, page);
    PageSlotFfi {
        key: page.key,
        label: overview::label_text(page.label),
        label_inferred: page.label_inferred,
        placement: placement(page.placement),
        confidence: page.confidence,
        grade: grade(page.grade),
        shot_count: u32::try_from(page.members.len()).unwrap_or(u32::MAX),
        best_observation: page.best,
        image_path: overview::page_image(derived, page),
        preview: text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(PREVIEW_CHARS)
            .collect(),
    }
}

fn issue(issue: &Issue, derived: &Derived) -> IssueFfi {
    let ordered = &derived.ordered;
    let label_of = |key| {
        ordered
            .pages()
            .find(|page| page.key == key)
            .and_then(|page| overview::label_text(page.label))
    };
    let (kind, page_key, label) = match issue {
        Issue::Missing { label, .. } => (IssueKindFfi::Missing, None, Some(label.to_string())),
        Issue::LowQuality { key, .. } => (IssueKindFfi::LowQuality, Some(*key), label_of(*key)),
        Issue::UncertainOrder { key, .. } => {
            (IssueKindFfi::UncertainOrder, Some(*key), label_of(*key))
        }
        Issue::DuplicateLabel { label, keys } => (
            IssueKindFfi::DuplicateLabel,
            keys.first().copied(),
            Some(label.to_string()),
        ),
        Issue::OverrideConflict { .. } => (IssueKindFfi::OverrideConflict, None, None),
    };
    IssueFfi {
        kind,
        page_key,
        label,
        message: overview::issue_message(issue, ordered),
    }
}

pub fn overview(book_record: Book, derived: &Derived) -> BookOverviewFfi {
    BookOverviewFfi {
        book: book(book_record),
        slots: derived
            .ordered
            .slots
            .iter()
            .map(|slot| match slot {
                Slot::Page(page) => SlotFfi::Page {
                    page: page_slot(page, derived),
                },
                Slot::Missing {
                    label,
                    kind,
                    acknowledged,
                } => SlotFfi::Missing {
                    label: label.to_string(),
                    kind: missing_kind(*kind),
                    acknowledged: *acknowledged,
                },
            })
            .collect(),
        issues: derived
            .ordered
            .issues
            .iter()
            .map(|entry| issue(entry, derived))
            .collect(),
        coverage: coverage(overview::coverage(&derived.ordered)),
    }
}

pub fn page_detail(detail: PageDetail, derived: &Derived) -> PageDetailFfi {
    let (width, height, lines, notes) = detail.reading.as_ref().map_or_else(
        || (0, 0, Vec::new(), Vec::new()),
        |reading| {
            let lines = reading
                .body()
                .map(|line| DetailLineFfi {
                    text: line.text(),
                    confidence: line.confidence,
                    words: line
                        .words
                        .iter()
                        .map(|word| DetailWordFfi {
                            text: word.text.clone(),
                            confidence: word.confidence,
                            left: word.bbox.left,
                            top: word.bbox.top,
                            right: word.bbox.right,
                            bottom: word.bbox.bottom,
                        })
                        .collect(),
                })
                .collect();
            let notes = reading
                .quality
                .issues
                .iter()
                .map(|issue| overview::quality_note(*issue).to_string())
                .collect();
            (reading.ocr.width, reading.ocr.height, lines, notes)
        },
    );
    PageDetailFfi {
        page: page_slot(&detail.page, derived),
        image_path: detail.image_path,
        image_width: width,
        image_height: height,
        lines,
        text: detail.text,
        edited: detail.edited,
        shots: detail
            .shots
            .into_iter()
            .map(|shot| ShotFfi {
                observation_id: shot.observation_id,
                image_path: shot.image_path,
                grade: grade(shot.grade),
                score: shot.score,
                captured_at_ms: shot.captured_at_ms,
                is_best: shot.is_best,
            })
            .collect(),
        quality_notes: notes,
    }
}

pub fn override_entry(added: &OrderOverride, derived: &Derived) -> OverrideFfi {
    let name = |id| {
        derived
            .ordered
            .page_of(id)
            .and_then(|page| page.label)
            .map_or_else(|| "a page".to_string(), |label| format!("page {label}"))
    };
    let description = match &added.kind {
        OverrideKind::PlaceAfter { target, anchor } => anchor.map_or_else(
            || format!("Moved {} to the start", name(*target)),
            |anchor| format!("Moved {} after {}", name(*target), name(anchor)),
        ),
        OverrideKind::SetLabel { target, label } => {
            format!("Numbered {} as {label}", name(*target))
        }
        OverrideKind::Exclude { target } => format!("Removed {}", name(*target)),
        OverrideKind::Detach { target } => format!("Split a shot off {}", name(*target)),
        OverrideKind::Merge { target, other } => {
            format!("Merged {} with {}", name(*target), name(*other))
        }
        OverrideKind::PreferShot { target } => format!("Chose a shot for {}", name(*target)),
        OverrideKind::AcknowledgeMissing { label } => {
            format!("Marked page {label} as intentionally missing")
        }
    };
    OverrideFfi {
        id: added.id,
        description,
    }
}

pub fn book_text(text: BookText) -> BookTextFfi {
    BookTextFfi {
        title: text.title,
        author: text.author,
        chapters: text
            .chapters
            .into_iter()
            .map(|chapter| ChapterFfi {
                title: chapter.title,
                blocks: chapter
                    .blocks
                    .into_iter()
                    .map(|block| match block {
                        Block::Paragraph(paragraph) => BlockFfi::Paragraph {
                            sentences: paragraph
                                .sentences
                                .into_iter()
                                .map(|sentence| SentenceFfi {
                                    anchor: AnchorFfi {
                                        page: sentence.anchor.page,
                                        offset: sentence.anchor.offset,
                                    },
                                    text: sentence.text,
                                    confidence: sentence.confidence,
                                })
                                .collect(),
                        },
                        Block::Gap(gap) => BlockFfi::Gap {
                            label: gap.label,
                            acknowledged: gap.acknowledged,
                        },
                        Block::SceneBreak => BlockFfi::SceneBreak,
                    })
                    .collect(),
            })
            .collect(),
    }
}

pub const fn export_format(format: ExportFormatFfi) -> ExportFormat {
    match format {
        ExportFormatFfi::PlainText => ExportFormat::PlainText,
        ExportFormatFfi::Markdown => ExportFormat::Markdown,
        ExportFormatFfi::Epub => ExportFormat::Epub,
        ExportFormatFfi::Pdf => ExportFormat::Pdf,
    }
}

pub fn voice(voice: &VoiceRecord) -> VoiceFfi {
    VoiceFfi {
        id: voice.id,
        name: voice.name.clone(),
        kind: voice.engine.clone(),
        speakers: bocr_mobile_core::speakers(voice),
    }
}
