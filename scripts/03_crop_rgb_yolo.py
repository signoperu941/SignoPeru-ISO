"""
Spatial RGB crop

Largest detected person per frame -> temporal union -> fixed box for the sample.
Depth is copied byte-for-byte, not cropped or registered to color.
Local yolov8n.pt weights are required.
"""
import argparse
import hashlib
from pathlib import Path

from _common import (add_io, cli_main, copy_folder, frame_paths, read_image,
                     run_batch, sample_output, skip_existing, subject_profile, write_image)


def union_crop_box(boxes, width, height, margin_w, margin_h):
    if not boxes:
        return (0, 0, width - 1, height - 1), True
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    new_w, new_h = (x2 - x1) * margin_w, (y2 - y1) * margin_h
    box = (int(max(0, cx - new_w / 2)), int(max(0, cy - new_h / 2)),
           int(min(width - 1, cx + new_w / 2)), int(min(height - 1, cy + new_h / 2)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"Invalid crop box: {box}")
    return box, False


def largest_person_box(result):
    import numpy as np
    if result.boxes is None or len(result.boxes) == 0:
        return None
    xyxy = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    people = xyxy[classes == 0]
    if not len(people):
        return None
    areas = (people[:, 2] - people[:, 0]) * (people[:, 3] - people[:, 1])
    return people[int(np.argmax(areas))].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_io(parser)
    parser.add_argument("--weights", type=Path, required=True, help="Local YOLOv8n .pt file")
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA device such as 0")
    parser.add_argument("--profile", choices=("auto", "main", "subject17"), default="auto")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    from ultralytics import YOLO
    import torch
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = YOLO(str(args.weights))
    weights_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()

    def process(sample, target):
        destination = target / sample.relative
        if skip_existing(destination, ("rgb", "depth"), args.skip_existing):
            return {"status": "skipped"}
        paths = frame_paths(sample.path / "rgb")
        depth = frame_paths(sample.path / "depth")
        if not paths or not depth:
            raise ValueError("Nonempty rgb/ and depth/ are required")
        profile = subject_profile(sample, args.profile)
        mw, mh = (1.15, 1.10) if profile == "subject17" else (1.25, 1.25)
        first = read_image(paths[0])
        height, width = first.shape[:2]
        boxes = []
        for path in paths:
            image = read_image(path)
            if image.shape[:2] != (height, width):
                raise ValueError("Frame dimensions vary within this sample")
            result = model.predict(source=image, imgsz=640, conf=0.25, device=device, verbose=False)[0]
            box = largest_person_box(result)
            if box is not None:
                boxes.append(box)
        box, fallback = union_crop_box(boxes, width, height, mw, mh)
        x1, y1, x2, y2 = box
        # RGB is saved losslessly as PNG; JPEG conversion comes AFTER landmarks.
        output_names = [p.stem + ".png" for p in paths]
        if len(set(output_names)) != len(paths):
            raise ValueError("Output RGB filename collision")
        with sample_output(destination) as temporary:
            for path, name in zip(paths, output_names):
                write_image(temporary / "rgb" / name, read_image(path)[y1:y2, x1:x2])
            copy_folder(sample.path / "depth", temporary / "depth")
        return {"status": "ok", "profile": profile, "box_xyxy_exclusive": box,
                "source_size_wh": [width, height], "rgb_frames": len(paths),
                "depth_frames": len(depth), "full_frame_fallback": fallback,
                "margin_width": mw, "margin_height": mh, "confidence": 0.25,
                "imgsz": 640, "weights_sha256": weights_hash, "depth_operation": "byte_copy"}

    return run_batch(args, "03_crop_rgb", process)


if __name__ == "__main__":
    cli_main(main)
