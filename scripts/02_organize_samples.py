import argparse
import json
import re
import shutil
from pathlib import Path

from _common import (SAMPLE_RE, add_io, catalog_lookup, cli_main, copy_folder,
                     run_batch, sample_output, skip_existing)


def destination_relative(sample, labels, subject_map):
    if re.fullmatch(r"SUBJECT_\d+", sample.subject):
        subject = sample.subject
    else:
        if sample.subject not in subject_map:
            raise ValueError(f"Explicit subject mapping required for {sample.subject}")
        subject = subject_map[sample.subject]
    if not re.fullmatch(r"SUBJECT_\d+", subject):
        raise ValueError(f"Invalid target subject: {subject}")
    row = labels.get(sample.class_name)
    if row is None:
        raise ValueError(f"Unknown class: {sample.class_name}")
    number = int(SAMPLE_RE.fullmatch(sample.sample_name).group(1))
    # Keep the published folder Unlucky; the catalog corrects its meaning to Pineapple.
    return Path(subject) / row["class_folder"] / f"sample_{number}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_io(parser)
    parser.add_argument("--subject-map", type=Path, help="JSON mapping legacy SUJETO names to final SUBJECT_#")
    parser.add_argument("--class-catalog", type=Path)
    args = parser.parse_args()
    labels = catalog_lookup(args.class_catalog)
    subjects = json.loads(args.subject_map.read_text(encoding="utf-8")) if args.subject_map else {}
    if len(subjects.values()) != len(set(subjects.values())):
        raise ValueError("Subject mapping must be one-to-one")
    seen = set()

    def process(sample, target):
        relative = destination_relative(sample, labels, subjects)
        if relative in seen:
            raise ValueError(f"Target sample collision: {relative}")
        seen.add(relative)
        destination = target / relative
        if skip_existing(destination, ("rgb", "depth"), args.skip_existing):
            return {"status": "skipped", "destination": relative.as_posix()}
        if not (sample.path / "rgb").is_dir() or not (sample.path / "depth").is_dir():
            raise ValueError("Both rgb/ and depth/ folders are required")
        with sample_output(destination) as temporary:
            for modality in ("rgb", "depth"):
                copy_folder(sample.path / modality, temporary / modality)
        return {"status": "ok", "destination": relative.as_posix()}

    return run_batch(args, "02_organize", process)


if __name__ == "__main__":
    cli_main(main)
