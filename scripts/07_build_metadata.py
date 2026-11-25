#!/usr/bin/env python3
"""
Public metadata from the current SIGNO-PERU-ISO folder.

"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile

DEFAULT_DATASET = Path(r"C:\Users\Cesar\Desktop\Dataset_137\Dataset")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "metadata"
SPLIT_SUBJECTS = {
    "train": {1, 2, 4, 5, 6, 9, 10, 11, 14, 15, 17},
    "validation": {3, 8, 16},
    "test": {7, 12, 13},
}
EXPECTED_SPLITS = {"train": 11671, "validation": 2936, "test": 3572}
EXPECTED_SAMPLES = 18179
FIELDS = [
    "subject", "class", "sample", "frame_count", "split",
    "class_folder", "depth_frame_count", "rgb_depth_ids_equal", "common_frame_count",
    "relative_path", "exclude_from_labeled_experiments", "notes",
]
OUTPUT_NAMES = [
    "metadata.csv", "metadata_train.csv", "metadata_validation.csv", "metadata_test.csv",
    "summary_by_subject.csv", "summary_by_split.csv", "scan_issues.csv", "summary.json",
    "README_metadata.md",
]


@dataclass
class FrameInfo:
    count: int
    ids: set[int]
    duplicate_ids: list[int]
    names_without_id: list[str]


def directories(path):
    with os.scandir(path) as entries:
        return sorted((Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)),
                      key=lambda p: p.name.casefold())


def count_frames(folder, extensions):
    if not folder.is_dir():
        return FrameInfo(0, set(), [], [])
    ids, invalid, count = [], [], 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.is_file(follow_symlinks=False):
                continue
            path = Path(entry.name)
            if path.suffix.lower() not in extensions:
                continue
            count += 1
            match = re.search(r"(\d+)$", path.stem)
            if match:
                ids.append(int(match.group(1)))
            else:
                invalid.append(entry.name)
    counts = Counter(ids)
    return FrameInfo(count, set(ids), sorted(k for k, v in counts.items() if v > 1), sorted(invalid))


def atomic_text(destination, writer):
    destination = Path(destination)
    fd, temporary = tempfile.mkstemp(prefix=".metadata-", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer(handle)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_csv(path, rows, fields):
    def write(handle):
        output = csv.DictWriter(handle, fieldnames=fields)
        output.writeheader()
        output.writerows(rows)
    atomic_text(path, write)


def scan(dataset):
    rows, issues = [], []
    ignored = 0
    subjects = [p for p in directories(dataset) if re.fullmatch(r"SUBJECT_\d+", p.name)]
    subjects.sort(key=lambda p: int(p.name.split("_")[-1]))
    if not subjects:
        raise ValueError("No SUBJECT_# folders found. --dataset-root must point to the Dataset root.")
    for subject in subjects:
        subject_id = int(subject.name.split("_")[-1])
        split = next((name for name, ids in SPLIT_SUBJECTS.items() if subject_id in ids), "unassigned")
        subject_samples = 0
        for class_dir in directories(subject):
            samples = []
            for path in directories(class_dir):
                if re.fullmatch(r"sample_\d+", path.name):
                    samples.append(path)
                else:
                    ignored += 1
            samples.sort(key=lambda p: int(p.name.split("_")[-1]))
            for sample in samples:
                relative = (Path(subject.name) / class_dir.name / sample.name).as_posix()
                notes = []
                if split == "unassigned":
                    notes.append("subject_not_in_published_split")
                for modality in ("rgb", "depth"):
                    if not (sample / modality).is_dir():
                        notes.append(f"missing_{modality}_folder")
                try:
                    rgb = count_frames(sample / "rgb", {".jpg", ".jpeg", ".png"})
                    depth = count_frames(sample / "depth", {".png"})
                except OSError as exc:
                    # Do not publish an incomplete inventory after a permissions/read error.
                    raise OSError(f"Could not inspect {relative}: {exc}") from exc
                if not rgb.count:
                    notes.append("no_rgb_frames")
                if not depth.count:
                    notes.append("no_depth_frames")
                if rgb.count != depth.count:
                    notes.append("rgb_depth_frame_counts_differ")
                for modality, info in (("rgb", rgb), ("depth", depth)):
                    if info.duplicate_ids:
                        notes.append(f"duplicate_{modality}_frame_ids")
                    if info.names_without_id:
                        notes.append(f"{modality}_filenames_without_numeric_id")
                ids_equal = bool(rgb.ids) and rgb.ids == depth.ids and not (
                    rgb.duplicate_ids or depth.duplicate_ids or rgb.names_without_id or depth.names_without_id)
                if rgb.ids != depth.ids:
                    notes.append("rgb_depth_frame_ids_differ;pair_modalities_by_common_ids")
                canonical = "Pineapple" if class_dir.name == "Unlucky" else class_dir.name
                if class_dir.name == "Unlucky":
                    notes.append("stored_Unlucky_label_means_Pineapple_Pina")
                wrong_label = relative == "SUBJECT_15/Tongue/sample_3"
                if wrong_label:
                    notes.append("known_incorrect_class_assignment;exclude_from_labeled_experiments")
                row = {
                    "subject": subject.name, "class": canonical, "sample": sample.name,
                    "frame_count": rgb.count, "split": split, "class_folder": class_dir.name,
                    "depth_frame_count": depth.count, "rgb_depth_ids_equal": ids_equal,
                    "common_frame_count": len(rgb.ids & depth.ids), "relative_path": relative,
                    "exclude_from_labeled_experiments": wrong_label, "notes": ";".join(notes),
                }
                rows.append(row)
                subject_samples += 1
                # A label alias is informational, not a structural error.
                structural = [n for n in notes if not n.startswith("stored_Unlucky")]
                if structural:
                    issues.append({"relative_path": relative, "notes": ";".join(structural)})
        print(f"{subject.name}: {subject_samples:,} samples ({split})", flush=True)
    if not rows:
        raise ValueError("No sample_# folders found. No metadata files were generated.")
    return rows, issues, ignored


def export(rows, issues, ignored, output):
    subject_rows = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["subject"]].append(row)
    for subject, values in grouped.items():
        subject_rows.append({"subject": subject, "split": values[0]["split"],
                             "classes": len({r["class"] for r in values}), "samples": len(values),
                             "rgb_frames": sum(r["frame_count"] for r in values),
                             "depth_frames": sum(r["depth_frame_count"] for r in values)})
    split_counts = Counter(r["split"] for r in rows)
    split_rows = []
    for split in (*SPLIT_SUBJECTS, "unassigned"):
        values = [r for r in rows if r["split"] == split]
        split_rows.append({"split": split, "subjects": len({r["subject"] for r in values}),
                           "classes": len({r["class"] for r in values}), "samples": len(values),
                           "rgb_frames": sum(r["frame_count"] for r in values),
                           "depth_frames": sum(r["depth_frame_count"] for r in values)})
    save_csv(output / "metadata.csv", rows, FIELDS)
    for split in SPLIT_SUBJECTS:
        save_csv(output / f"metadata_{split}.csv", [r for r in rows if r["split"] == split], FIELDS)
    save_csv(output / "summary_by_subject.csv", subject_rows, list(subject_rows[0]))
    save_csv(output / "summary_by_split.csv", split_rows, list(split_rows[0]))
    save_csv(output / "scan_issues.csv", issues, ["relative_path", "notes"])
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "samples": len(rows), "subjects": len(grouped), "classes": len({r["class"] for r in rows}),
        "rgb_frames": sum(r["frame_count"] for r in rows),
        "depth_frames": sum(r["depth_frame_count"] for r in rows),
        "split_samples": {name: split_counts[name] for name in (*SPLIT_SUBJECTS, "unassigned")},
        "expected_published_samples": EXPECTED_SAMPLES, "expected_published_split_samples": EXPECTED_SPLITS,
        "matches_published_sample_counts": len(rows) == EXPECTED_SAMPLES and all(
            split_counts[name] == expected for name, expected in EXPECTED_SPLITS.items()) and not split_counts["unassigned"],
        "known_wrong_label_samples_retained": sum(r["exclude_from_labeled_experiments"] for r in rows),
        "samples_with_issues": len(issues), "ignored_non_sample_directories": ignored,
        "frame_count_definition": "Number of RGB image files; images are not decoded or validated",
        "exclusion_policy": "All stored sample folders retained, including flagged known-label issues",
    }
    atomic_text(output / "summary.json", lambda f: json.dump(summary, f, ensure_ascii=False, indent=2))
    atomic_text(output / "README_metadata.md", lambda f: f.write(README))
    return summary


README = """# SIGNO-PERU-ISO metadata

`metadata.csv` is the complete sample inventory. The three `metadata_<split>.csv`
files contain the same columns for the published subject-independent partition.
The CSV files use UTF-8 with BOM and comma-separated columns.

Required fields: `subject`, `class`, `sample`, `frame_count`, `split`.
`frame_count` counts RGB image files, not decoded or validated frames.
`depth_frame_count` counts depth PNG files separately. No duration is
inferred, because frame IDs and nominal frame rate are not capture timestamps.

`class` is the canonical English label. `class_folder` preserves the stored
folder name: `Unlucky` corresponds to **Pineapple / Piña**, not the meaning
unlucky. `relative_path` is a portable sample path; no absolute PC paths appear.

`rgb_depth_ids_equal` compares numeric frame identifiers, including duplicate
and unrecognized-name checks. `common_frame_count` counts unique IDs present
in both modalities; it does not prove temporal or geometric registration.
The known SUBJECT_2/Analyze/sample_2 discrepancy is reported if still present.
Matching IDs were previously checked visually for that sample. RGB-only use
does not require matching its length to the depth sequence.

`exclude_from_labeled_experiments` flags the known incorrectly labeled
SUBJECT_15/Tongue/sample_3. This sample is **retained in the inventory** and
published split totals. No sample is automatically excluded by this script.
`notes` records known issues and structural discrepancies. `scan_issues.csv`
collects samples requiring attention; the Unlucky alias alone is informational.
Missing landmarks are not evaluated or used to exclude samples by this utility.

`summary_by_subject.csv` and `summary_by_split.csv` report the measured counts.
`summary.json` compares sample totals with the publication (18,179; train
11,671; validation 2,936; test 3,572), without forcing those expected totals.
Unassigned subjects remain in the complete CSV and are reported in summaries.

Training subjects: 1,2,4,5,6,9,10,11,14,15,17.
Validation subjects: 3,8,16.
Test subjects: 7,12,13.

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", "--input-root", dest="dataset_root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", "--output-root", dest="output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", "--overwrite-reports", dest="overwrite", action="store_true", help="Replace only this script's named metadata reports")
    args = parser.parse_args()
    dataset, output = args.dataset_root.resolve(), args.output_dir.resolve()
    if not dataset.is_dir():
        parser.error(f"Dataset directory not found: {dataset}")
    if dataset == output or dataset in output.parents or output in dataset.parents:
        parser.error("Dataset and output must be separate, non-nested directory trees")
    if not args.overwrite and any((output / name).exists() for name in OUTPUT_NAMES):
        parser.error("Metadata reports already exist. Add --overwrite to update them.")
    rows, issues, ignored = scan(dataset)
    output.mkdir(parents=True, exist_ok=True)
    summary = export(rows, issues, ignored, output)
    print(f"\nTotal: {len(rows):,} samples; {summary['subjects']} subjects; {summary['classes']} classes")
    for split in SPLIT_SUBJECTS:
        print(f"{split}: {summary['split_samples'][split]:,}")
    print(f"Saved to: {output}")
    if not summary["matches_published_sample_counts"]:
        print("NOTICE: Measured counts differ from published totals; inspect summary.json and scan_issues.csv.")
    print("Dataset files were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
