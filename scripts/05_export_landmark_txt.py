"""
Export TXT formats from pose/hands.

"""
import argparse
from pathlib import Path

from _common import (add_io, cli_main, run_batch, sample_output, skip_existing, subject_profile)


def flatten_arrays(pose, left_hand, right_hand, zero_missing=False):
    import numpy as np
    arrays = [np.asarray(a, dtype=np.float32) for a in (pose, left_hand, right_hand)]
    for array, count in zip(arrays, (33, 21, 21)):
        if array.ndim != 3 or array.shape[1:] != (count, 5):
            raise ValueError(f"Invalid landmark shape: {array.shape}; expected (T,{count},5)")
    if len({a.shape[0] for a in arrays}) != 1 or arrays[0].shape[0] == 0:
        raise ValueError("Landmark arrays have inconsistent or empty frame axes")
    points = np.concatenate(arrays, axis=1)
    if zero_missing:
        points = np.nan_to_num(points, nan=0.0)
    t = points.shape[0]
    return points[:, :, :3].reshape(t, 225), points[:, :, 3:5].reshape(t, 150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_io(parser)
    parser.add_argument("--profile", choices=("auto", "main", "subject17", "repair"), default="auto")
    args = parser.parse_args()
    import numpy as np

    def process(sample, target):
        destination = target / sample.relative
        required = ("landmarks/skeleton_real.txt", "landmarks/skeleton_pixel.txt")
        if skip_existing(destination, required, args.skip_existing):
            return {"status": "skipped"}
        npz = sample.path / "landmarks" / "landmarks_pose_hands.npz"
        with np.load(npz, allow_pickle=False) as data:
            profile = subject_profile(sample, args.profile)
            if args.profile == "auto" and "extraction_profile" in data.files:
                profile = str(data["extraction_profile"].item())
            if profile not in ("main", "subject17", "repair"):
                raise ValueError(f"Unsupported NPZ extraction profile: {profile}")
            real, pixel = flatten_arrays(data["pose"], data["left_hand"], data["right_hand"],
                                         zero_missing=profile == "subject17")
        with sample_output(destination) as temporary:
            folder = temporary / "landmarks"
            folder.mkdir()
            np.savetxt(folder / "skeleton_real.txt", real, fmt="%.6f", delimiter=" ")
            np.savetxt(folder / "skeleton_pixel.txt", pixel, fmt="%.4f", delimiter=" ")
        return {"status": "ok", "profile": profile, "frames": real.shape[0],
                "real_columns": 225, "pixel_columns": 150,
                "nan_values_real": int(np.isnan(real).sum()),
                "nan_values_pixel": int(np.isnan(pixel).sum())}

    return run_batch(args, "05_txt", process)


if __name__ == "__main__":
    cli_main(main)
