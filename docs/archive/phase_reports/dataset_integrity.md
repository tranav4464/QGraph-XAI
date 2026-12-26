# Phase 3: Kvasir v2 dataset and data-integrity report

**Status:** Phase 3 dataset integrity preparation complete, 3 November 2026 (Asia/Calcutta); the full-model CUDA feasibility gate remains open. No model tuning or test evaluation has begun.  
**Controlling inputs:** [Phase 0](phase_0_abstract_implementation_specification.md), [Phase 1](phase_1_literature_prior_art_review.md), [Phase 2](phase_2_gap_and_feasibility_analysis.md).  
**Task:** All eight Kvasir v2 image-level GI classes, preserving the assigned QGraph-XAI abstract's two backbones, spatial graph/GNN, four-qubit VQC and XAI evaluation.

## Source and permitted use

- Official dataset page: [Simula Kvasir](https://datasets.simula.no/kvasir/).
- Exact archive URL: [kvasir-dataset-v2.zip](https://datasets.simula.no/downloads/kvasir/kvasir-dataset-v2.zip), not v1, v3, or the feature ZIP.
- Official HEAD on 2 November 2026: HTTP 200, `Content-Length: 2489312085`, `Last-Modified: Fri, 29 Sep 2017 14:07:42 GMT`, `ETag: "945fe355-55a548c59c780"`. These headers identify the server response but are **not** a cryptographic checksum.
- Official page states research/educational use only and requires citing [Pogorelov et al., 2017](https://doi.org/10.1145/3083187.3083212). This project is research. Any later redistribution of the raw archive must follow those terms.

## Readiness observations

| Check | Observation | Interpretation |
|---|---|---|
| Storage | C: had 82,676,117,504 free bytes when Phase 3 began, exceeding the Phase 2 25 GB planning target. | Archive, extraction and audit artifacts can be attempted; recheck after acquisition. |
| GPU | Driver utility detected `NVIDIA GeForce RTX 4050 Laptop GPU`, 6,141 MiB total and 5,920 MiB free, driver 591.74. | Hardware identity/VRAM verified; CUDA/PyTorch gradient/memory benchmark still outstanding. |
| Python | 3.10.11; OpenCV available; PyTorch/PennyLane stack absent in the inspected interpreter. | Data audit can run; model feasibility remains unmeasured. |
| Download | Official ZIP completed into `data/raw/kvasir-dataset-v2.zip`. | Exact byte count, SHA-256 and ZIP CRC passed. |

## Reproducible audit procedure

The [Phase 3 pipeline](../../../scripts/build_duplicate_aware_split.py) ran `inspect` against the complete ZIP. Archive length was **2,489,312,085 bytes**, with SHA-256 `1c7129a377a7730d019e1d18808e26bb33d5b0af986bfd067783ba986d297fc4`; ZIP CRC passed. This checksum identifies our downloaded copy; the official page did not provide an independent SHA-256 to compare against. The pipeline recorded every image's archive path, label, SHA-256, 64-bit pHash, dimensions, bytes and decode status in `data/phase3/inventory.csv` and `audit.json`. It screened near-duplicate pairs at pHash Hamming distance â‰¤5 with a six-block index, exported candidate pairs and created visual contact sheets. Exact SHA-256 duplicates were grouped automatically; the reviewed decisions are preserved in [the adjudication script](../../../scripts/phase_3_review_decisions.py) and `data/phase3/near_duplicate_candidates.csv`.

**Inventory:** 8,000 images, exactly 1,000 per class, **zero decode failures** and no non-image archive members. Dimensions: 5,137 at 720Ã—576; 2,122 at 1280Ã—1024; 734 at 1920Ã—1072; three at 1350Ã—1080; three at 1350Ã—1064; one at 576Ã—576. There were **12 byte-identical pairs** and **149 pHash candidates** with different bytes. Visual review found 39 repeated or near-repeated pairs and 110 visually distinct false matches. The green ScopeGuide panel caused many false pHash matches. One byte-identical pair appears under *dyed-lifted-polyps* and *dyed-resection-margins*: both images were quarantined because the archive cannot resolve the conflicting label. See `data/phase3/quarantine.csv`. This leaves **7,998 eligible images**; no image was relabelled.

After adjudication, the corrected Phase 2 group-stratified algorithm produced **5,598 train, 1,200 validation, and 1,200 test images**, with exactly 150 validation and 150 test images in each of the eight classes. The two classes with one quarantined image each have 699 train images; all other classes have 700. There are 7,949 duplicate groups, none crossing splits. The independent [split verifier](verify_data_split.py) checked membership, label/hash agreement, same-pair grouping, class counts and manifest hashes, then wrote `data/phase3/split_lock.json`. The test manifest SHA-256 is `3598d52a413cb94091fba45f66800ae0b245b592b05184678f37178d97b78a8c`; all hashes are in the lock and split report. This test set must remain uninspected for model selection. Kvasir-SEG overlaps the polyp class and will never be treated as an independent classification dataset; any mask matching is limited to held-out test polyps for localization analysis.

**Splitter correction before model use:** The original Phase 2 greedy objective unexpectedly yielded 3,200/2,399/2,399 in a dry run. Those rejected manifests and report are retained under `data/phase3/rejected_split_v0.2/`. The Phase 2 protocol was amended on 3 November 2026 to use per-class remaining-fraction allocation; the corrected split was then verified and locked. No model was trained and no test score was observed before this correction. Do not compare these split versions as interchangeable.

## Fixed image processing contract for Phase 4

Every decoder output is converted from OpenCV BGR to RGB. For validation/test, preserve aspect ratio while resizing the shorter side to 256 pixels, then centre-crop 224 Ã— 224; record the interpolation implementation/version. Convert pixels to `[0,1]` float and normalize using ImageNet channel means `(0.485, 0.456, 0.406)` and SDs `(0.229, 0.224, 0.225)`. Train-only augmentation uses a seeded random resized 224 Ã— 224 crop and horizontal flip; vertical flip is **held pending orientation/shortcut review** because anatomical landmarks and ScopeGuide may make it invalid. No colour or label-specific transform is chosen using test outcomes. Both backbones receive the same transformed image. The Phase 2 optional 300-pixel B3 sensitivity run is validation-only and must be a documented protocol amendment.

The class-stratified overview sheets in `data/phase3/class_overviews/` show conspicuous differences in camera overlay style and green ScopeGuide-panel presence by class. An all-image exploratory screen resized each image to 224Ã—224 and measured green HSV pixels in the lower-left 112Ã—78 region (`H 35â€“95, Sâ‰¥60, Vâ‰¥40`; positive if â‰¥5% of that region). Its results are in `data/phase3/artifact_stats.csv` and `artifact_summary.json`:

| Class | Screen positive / 1,000 |
|---|---:|
| Dyed/lifted polyps | 770 |
| Dyed resection margins | 803 |
| Esophagitis | 0 |
| Normal cecum | 983 |
| Normal pylorus | 0 |
| Normal Z-line | 0 |
| Polyps | 522 |
| Ulcerative colitis | 332 |

The screen is **not** a validated overlay segmentation method; green tissue and other image content could cause false positives. Nevertheless, the visual sheets confirm class-linked frame/overlay styles, and the large differences make shortcut learning plausible. Phase 4 must include a train-only artifact-feature control and a fixed lower-left overlay masking sensitivity experiment, with the same mask applied to all classes. A drop after masking is not by itself proof of shortcut reliance because tissue may also be masked; compare with an area-matched non-overlay mask. The masked-overlay and Â±20% brightness/contrast analyses belong to later *model evaluation*; no test scores or model choices were used in this data audit. There is no basis yet to claim the archive has patient/exam identifiers or a patient-disjoint split. These artifacts make external/generalization claims especially fragile.

## Pending evidence and completion gate

1. **Done:** complete archive length, SHA-256 and ZIP CRC.
2. **Done:** all-image inventory, class counts, dimensions, decoding, exact and near-duplicate screen.
3. **Done:** candidate visual adjudication and cross-label exact-duplicate quarantine.
4. **Done:** locked manifests and independent no-leakage verification.
5. **Done:** all-image green-panel screen, visual overview and limitations documented.
6. **Pending for model readiness:** CUDA/model-gradient/VRAM benchmark using identified **real training-split images**, per the user's 3 November 2026 correction, before declaring the full hybrid implementable on the laptop.

**Gate:** Dataset/split integrity **PROCEED** to baseline preparation, with the artifact control required. Full-hybrid laptop feasibility remains **HOLD** until the real train-image CUDA/gradient/VRAM benchmark. The locked test set exists and must not influence training or model choices.


