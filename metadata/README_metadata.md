# SIGNO-PERU-ISO metadata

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
