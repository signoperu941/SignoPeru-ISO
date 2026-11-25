"""
RGB JPEG quality 95

"""
import argparse
import shutil
from pathlib import Path

from _common import (add_io, cli_main, copy_folder, frame_paths, read_image,
                     run_batch, sample_output, skip_existing, write_image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_io(parser)
    parser.add_argument("--landmarks-root", type=Path, required=True,
                        help="Output of stage 05, matching the RGB sample paths")
    args = parser.parse_args()
    import cv2

    def process(sample, target):
        destination = target / sample.relative
        required = ("rgb", "depth", "landmarks/skeleton_real.txt", "landmarks/skeleton_pixel.txt")
        if skip_existing(destination, required, args.skip_existing):
            return {"status": "skipped"}
        paths = frame_paths(sample.path / "rgb")
        depth = frame_paths(sample.path / "depth")
        if not paths or not depth:
            raise ValueError("Nonempty RGB and depth folders are required")
        landmarks = args.landmarks_root.resolve() / sample.relative / "landmarks"
        for name in ("skeleton_real.txt", "skeleton_pixel.txt"):
            if not (landmarks / name).is_file() or (landmarks / name).stat().st_size == 0:
                raise FileNotFoundError(landmarks / name)
        encoded, copied = 0, 0
        with sample_output(destination) as temporary:
            (temporary / "rgb").mkdir()
            for path in paths:
                out = temporary / "rgb" / (path.stem + ".jpg")
                if path.suffix.lower() in (".jpg", ".jpeg"):
                    shutil.copy2(path, out)
                    copied += 1
                else:
                    write_image(out, read_image(path), (cv2.IMWRITE_JPEG_QUALITY, 95))
                    encoded += 1
            copy_folder(sample.path / "depth", temporary / "depth")
            (temporary / "landmarks").mkdir()
            for name in ("skeleton_real.txt", "skeleton_pixel.txt"):
                shutil.copy2(landmarks / name, temporary / "landmarks" / name)
        return {"status": "ok", "rgb_jpeg_encoded": encoded, "rgb_jpeg_copied": copied,
                "jpeg_quality": 95, "depth_operation": "byte_copy", "landmarks_operation": "byte_copy"}

    return run_batch(args, "06_jpeg", process, extra_inputs=(args.landmarks_root,))


if __name__ == "__main__":
    cli_main(main)
