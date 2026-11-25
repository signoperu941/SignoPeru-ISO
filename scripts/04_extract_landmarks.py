"""
Extract 33 pose + 21 left hand + 21 right hand landmarks from cropped RGB.

No facial mesh is exported.
Missing detections are retained, no sample is excluded by this script.
"""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

from _common import (add_io, cli_main, frame_paths, read_image, run_batch,
                     sample_output, skip_existing, subject_profile)

PROFILES = {
    "main": {"model_complexity": 1, "static_image_mode": False, "smooth_landmarks": True,
             "missing": "nan", "pixel_mode": "truncate"},
    "subject17": {"model_complexity": 2, "static_image_mode": False, "smooth_landmarks": True,
                  "missing": "nan", "pixel_mode": "float"},
    "repair": {"model_complexity": 1, "static_image_mode": True, "smooth_landmarks": False,
               "missing": "zero", "pixel_mode": "float"},
}


def pack_landmarks(landmarks, count, width, height, profile):
    import numpy as np
    fill = 0.0 if profile["missing"] == "zero" else np.nan
    array = np.full((count, 5), fill, dtype=np.float32)
    if landmarks is not None:
        if len(landmarks.landmark) != count:
            raise ValueError(f"Expected {count} landmarks")
        for i, point in enumerate(landmarks.landmark):
            x, y = point.x * width, point.y * height
            if profile["pixel_mode"] == "truncate":
                x, y = int(x), int(y)
            array[i] = [point.x, point.y, point.z, x, y]
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_io(parser)
    parser.add_argument("--profile", choices=("auto", *PROFILES), default="auto")
    parser.add_argument("--profile-csv", type=Path,
                        help="Optional exact per-sample overrides: relative_path,profile")
    parser.add_argument("--reset-per-sample", action="store_true",
                        help="Optional new behavior: reset tracking between samples (not historical default)")
    args = parser.parse_args()
    overrides = {}
    if args.profile_csv:
        with args.profile_csv.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                key = Path(row["relative_path"].replace("\\", "/")).as_posix()
                if row["profile"] not in PROFILES or key in overrides:
                    raise ValueError(f"Invalid or duplicate profile override: {row}")
                overrides[key] = row["profile"]
    import cv2
    import mediapipe as mp
    import numpy as np
    if not hasattr(mp, "solutions"):
        raise RuntimeError("This code requires MediaPipe legacy solutions.Holistic; see recorded versions")

    def new_model(stack, profile):
        return stack.enter_context(mp.solutions.holistic.Holistic(
            static_image_mode=profile["static_image_mode"],
            model_complexity=profile["model_complexity"],
            smooth_landmarks=profile["smooth_landmarks"],
            enable_segmentation=False, refine_face_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5))

    with ExitStack() as persistent_stack:
        models = {}

        def process(sample, target):
            destination = target / sample.relative
            if skip_existing(destination, ("landmarks/landmarks_pose_hands.npz",), args.skip_existing):
                return {"status": "skipped"}
            paths = frame_paths(sample.path / "rgb")
            if not paths:
                raise ValueError("No RGB frames")
            name = overrides.get(sample.relative.as_posix(), subject_profile(sample, args.profile))
            profile = PROFILES[name]
            if not args.reset_per_sample and name not in models:
                models[name] = new_model(persistent_stack, profile)
            lists = {"pose": [], "left_hand": [], "right_hand": []}
            sizes = []
            with ExitStack() as local_stack:
                model = new_model(local_stack, profile) if args.reset_per_sample else models[name]
                for path in paths:
                    image = read_image(path)
                    h, w = image.shape[:2]
                    sizes.append((w, h))
                    results = model.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    for key, count, detected in (
                        ("pose", 33, results.pose_landmarks),
                        ("left_hand", 21, results.left_hand_landmarks),
                        ("right_hand", 21, results.right_hand_landmarks),
                    ):
                        lists[key].append(pack_landmarks(detected, count, w, h, profile))
            arrays = {key: np.stack(values) for key, values in lists.items()}
            with sample_output(destination) as temporary:
                folder = temporary / "landmarks"
                folder.mkdir()
                np.savez_compressed(folder / "landmarks_pose_hands.npz",
                    subject=sample.subject, class_name=sample.class_name, sample_name=sample.sample_name,
                    frame_names=np.array([p.name for p in paths], dtype=str),
                    frame_sizes_wh=np.asarray(sizes, dtype=np.int32), extraction_profile=name,
                    **arrays)
            return {"status": "ok", "profile": name, "parameters": profile,
                    "frames": len(paths), "pose_shape": list(arrays["pose"].shape),
                    "nan_values": sum(int(np.isnan(a).sum()) for a in arrays.values()),
                    "reset_per_sample": args.reset_per_sample}

        return run_batch(args, "04_landmarks", process)


if __name__ == "__main__":
    cli_main(main)
