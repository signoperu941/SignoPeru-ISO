"""
Shared I/O for the SIGNO-PERU-ISO scripts.

"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SAMPLE_RE = re.compile(r"(?:sample|muestra)_(\d+)", re.I)
SUBJECT_RE = re.compile(r"(?:SUBJECT[_ ]|SUJETO[_ ])\s*(\d+)", re.I)
FRAME_RE = re.compile(r"(\d+)$")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
SPLITS = {
    "train": {1, 2, 4, 5, 6, 9, 10, 11, 14, 15, 17},
    "validation": {3, 8, 16},
    "test": {7, 12, 13},
}
ROOT = Path(__file__).resolve().parents[1]


def natural_key(value):
    return tuple((1, int(x)) if x.isdigit() else (0, x.casefold())
                 for x in re.split(r"(\d+)", str(value)))


def frame_id(path):
    match = FRAME_RE.search(Path(path).stem)
    if not match:
        raise ValueError(f"Missing numeric frame identifier: {path}")
    return int(match.group(1))


def frame_paths(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    paths.sort(key=lambda p: (frame_id(p), p.name.casefold()))
    ids = [frame_id(p) for p in paths]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate frame IDs/extensions in {folder}; resolve explicitly.")
    return paths


@dataclass(frozen=True)
class Sample:
    path: Path
    relative: Path
    subject: str
    class_name: str
    sample_name: str

    @property
    def subject_id(self):
        match = SUBJECT_RE.fullmatch(self.subject)
        if not match:
            raise ValueError(f"Unrecognized subject: {self.subject}")
        return int(match.group(1))


def iter_samples(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    candidates = ([root] if SAMPLE_RE.fullmatch(root.name) else [])
    candidates += [p for p in root.rglob("*") if p.is_dir() and SAMPLE_RE.fullmatch(p.name)]
    for path in sorted(candidates, key=lambda p: natural_key(str(p))):
        subjects = [p.name for p in path.parents if SUBJECT_RE.fullmatch(p.name)]
        if not subjects:
            continue
        if not any((path / name).is_dir() for name in ("rgb", "depth", "landmarks")):
            continue
        relative = path.relative_to(root)
        if relative == Path("."):
            relative = Path(subjects[0]) / path.parent.name / path.name
        yield Sample(path, relative, subjects[0], path.parent.name, path.name)


def selected_samples(root, subjects=None, classes=None, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    count = 0
    for sample in iter_samples(root):
        if subjects and sample.subject not in subjects:
            continue
        if classes and sample.class_name not in classes:
            continue
        yield sample
        count += 1
        if limit and count >= limit:
            break


def add_selection(parser):
    parser.add_argument("--subjects", nargs="+", help="Exact subject folder names")
    parser.add_argument("--classes", nargs="+", help="Exact class folder names")
    parser.add_argument("--limit", type=int, help="Process the first N selected samples")


def add_io(parser):
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip complete output sample directories from an earlier run")
    add_selection(parser)


def checked_roots(input_root, output_root, extra_inputs=()):
    source, target = Path(input_root).resolve(), Path(output_root).resolve()
    for read_root in [source, *[Path(p).resolve() for p in extra_inputs]]:
        if not read_root.is_dir():
            raise NotADirectoryError(read_root)
        if target == read_root or target in read_root.parents or read_root in target.parents:
            raise ValueError("Input and output trees must be separate, non-nested directories")
    target.mkdir(parents=True, exist_ok=True)
    return source, target


@contextmanager
def sample_output(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".processing-", dir=destination.parent))
    try:
        yield temporary
        if destination.exists():
            raise FileExistsError(destination)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def skip_existing(destination, required, enabled):
    if not destination.exists():
        return False
    if not enabled:
        raise FileExistsError(f"Output exists: {destination}; use a new output tree or --skip-existing")
    if not all((destination / p).exists() for p in required):
        raise ValueError(f"Incomplete existing output: {destination}; use a new output tree")
    return True


def copy_folder(source, destination):
    source, destination = Path(source), Path(destination)
    if source.is_dir():
        shutil.copytree(source, destination)


def read_image(path, unchanged=False):
    import cv2
    import numpy as np
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), flag)
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    return img


def write_image(path, image, parameters=()):
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image, list(parameters))
    if not ok:
        raise IOError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    fieldnames = fieldnames or (list(rows[0]) if rows else [])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def record_run(output_root, stage, args, records):
    versions = {}
    for name in ("numpy", "mediapipe", "ultralytics", "opencv-python", "opencv-contrib-python",
                 "opencv-python-headless", "pykinect-azure", "Pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    serial_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(Path(output_root) / "_reports" / f"{stage}_{stamp}.json", {
        "stage": stage, "arguments": serial_args, "runtime_packages": versions,
        "records": records, "failed_samples": sum(r.get("status") == "error" for r in records),
    })


def class_catalog(path=None):
    with Path(path or ROOT / "class_labels.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def catalog_lookup(path=None):
    result = {}
    for row in class_catalog(path):
        for key in ("class_folder", "canonical_label", "spanish_gloss"):
            result[row[key]] = row
    return result


def subject_profile(sample, requested="auto"):
    if requested != "auto":
        return requested
    if not sample.subject.upper().startswith("SUBJECT_"):
        raise ValueError("Automatic profiles require final SUBJECT_# IDs; run stage 02 first")
    return "subject17" if sample.subject_id == 17 else "main"


def run_batch(args, stage, process, *, extra_inputs=()):
    source, target = checked_roots(args.input_root, args.output_root, extra_inputs)
    records = []
    for sample in selected_samples(source, args.subjects, args.classes, args.limit):
        row = {"sample": sample.relative.as_posix()}
        try:
            row.update(process(sample, target))
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        records.append(row)
        print(f"{row.get('status', 'ok')}: {row['sample']}" + (f" - {row['error']}" if "error" in row else ""))
    if not records:
        raise ValueError("No matching sample directories found")
    record_run(target, stage, args, records)
    return 1 if any(r.get("status") == "error" for r in records) else 0


def cli_main(function):
    try:
        raise SystemExit(function())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
