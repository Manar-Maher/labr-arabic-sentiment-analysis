"""Public access to the approved, unchanged five-rating preprocessing pipeline.

Use load_shared_data for model notebooks. prepare_data/export_handoff are the
original opt-in preparation APIs, not steps to repeat before each model.
"""
from pathlib import Path

from . import labr_phase2 as _approved
from .labr_phase2 import (
    DEFAULT_DATA, EXPECTED_COUNTS, EXPORT_COLUMNS, HANDOFF_FILES, RATINGS, ROOT,
    Phase2Data, clean_arabic_text, describe_reviews, export_handoff,
    load_official_data, membership_fingerprint, overlap_report, prepare_data,
    review_groups, validate_handoff, validate_splits, verify_handoff_counts,
)

SHARED_DATA = Path(__file__).resolve().parent / "shared_data"


def verify_shared_data(folder=SHARED_DATA):
    """Verify frozen bytes, order, classes, groups, diagnostics and cleaner hashes."""
    manifest = validate_handoff(Path(folder))
    for name, expected in manifest["implementation_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or _approved._sha256(path) != expected:
            raise ValueError(f"Approved implementation fingerprint changed: {name}")
    return manifest


def load_shared_data(folder=SHARED_DATA):
    """Return verified train/validation/test DataFrames without cleaning or splitting.

    Only text is a model input; rating is the target. row_index and review_id
    are provenance. Test diagnostic_eligible selects an ordered test subset.
    """
    folder = Path(folder)
    verify_shared_data(folder)
    return {split: _approved._read_export(folder / f"{split}.tsv.gz", test=split == "test")
            for split in ("train", "validation", "test")}


__all__ = [
    "DEFAULT_DATA", "EXPECTED_COUNTS", "EXPORT_COLUMNS", "HANDOFF_FILES", "RATINGS",
    "ROOT", "SHARED_DATA", "Phase2Data", "clean_arabic_text", "describe_reviews",
    "export_handoff", "load_official_data", "membership_fingerprint", "overlap_report",
    "prepare_data", "review_groups", "validate_handoff", "validate_splits",
    "verify_handoff_counts", "verify_shared_data", "load_shared_data",
]
