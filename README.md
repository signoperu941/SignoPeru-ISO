# SIGNO-PERU-ISO

Acquisition, preprocessing and metadata scripts for SIGNO-PERU-ISO, a multimodal
Peruvian Sign Language dataset with **137 classes, 17 signers and 18,179 samples**.
SUBJECT_17 covers 70 classes. The published partition contains 11,671 training,
2,936 validation and 3,572 test samples, with no signer shared between subsets.

## Repository contents

- `scripts/01_record_kinect.py`: Azure Kinect recording interface.
- `scripts/02_organize_samples.py`: organization of previously segmented samples.
- `scripts/03_crop_rgb_yolo.py`: spatial RGB cropping with YOLOv8n.
- `scripts/04_extract_landmarks.py`: MediaPipe body and hand landmark extraction.
- `scripts/05_export_landmark_txt.py`: export to the two TXT formats.
- `scripts/06_convert_rgb_jpg.py`: RGB conversion to JPEG, quality 95.
- `scripts/07_build_metadata.py`: read-only metadata and split generation.
- `scripts/_common.py`: shared utilities required by processing scripts.
- `class_labels.csv`: class IDs, stored folder names, canonical labels and Spanish glosses.
- `metadata/`: generated sample inventory, split CSVs, summaries and issue flags.
- `requirements-recording.txt` and `requirements-processing.txt`: software dependencies.
- `Data User Agreement (DUA)_SIGNO_PERU_ISO_Dataset.pdf`: terms governing dataset access and use.

## Dataset files

Samples follow `SUBJECT_#/CLASS/sample_#/` and contain:

| Folder | Files in the processed release | Format |
| --- | ---: | --- |
| `rgb/` | 476,279 images | Cropped JPEG frames |
| `depth/` | 476,279 images | Uncropped 512 x 512, 16-bit PNG frames |
| `landmarks/` | 36,358 text files | `skeleton_pixel.txt` and `skeleton_real.txt` |

Processed sample files occupy approximately 88.75 GB before ZIP packaging.
Landmark files contain 75 points per RGB frame: 33 pose and 21 per hand,
ordered pose/left/right. Pixel TXT has 150 columns; normalized XY/relative Z
TXT has 225. Coordinates refer to cropped RGB, not metric world coordinates.
Depth is not spatially registered to cropped RGB; facial mesh points are omitted.

## Use

Use Python 3.10+ and separate environments for recording and processing:

```console
python -m pip install -r requirements-recording.txt
python -m pip install -r requirements-processing.txt
```

Recording requires an Azure Kinect DK and native Sensor/Body Tracking SDKs;
processing requires local YOLOv8n weights. Run scripts with `--help` for their
arguments. Temporal segmentation and visual filtering were manual.

To generate metadata from an existing dataset:

```console
python scripts/07_build_metadata.py --dataset-root "C:\path\to\Dataset"
```

Outputs are saved in this repository's `metadata/` directory. Use `--overwrite`
to update them. The first five CSV fields are `subject`, `class`, `sample`,
`frame_count` and `split`. `frame_count` counts RGB image files; depth counts
and matching frame IDs are reported separately. Dataset files are not modified.

## Access and known issues

The processed dataset is distributed through Zenodo under restricted access
and a Data Use Agreement (DUA). Original acquisition recordings and uncropped
RGB frames are not available upon request. No participant videos or images
are included in this code repository.

The [Data User Agreement (DUA)](./Data%20User%20Agreement%20%28DUA%29_SIGNO_PERU_ISO_Dataset.pdf) is publicly available in this repository. Please review it for the conditions governing access to and use of the dataset.

- `Unlucky` is the stored folder for **Pineapple / Piña**; metadata records both labels.
- `SUBJECT_2/Analyze/sample_2`: RGB/depth frame IDs differ. Pair common IDs for
  multimodal use; RGB-only use can retain the RGB sequence. Matching IDs were
  previously checked visually for this sample.
- `SUBJECT_15/Tongue/sample_3`: incorrect class assignment; exclude it from
  labeled experiments. It remains in the stored inventory and is flagged in metadata.

Missing landmark estimates are retained. Stored inventory counts include all
samples; experimental exclusions must be reported separately.
