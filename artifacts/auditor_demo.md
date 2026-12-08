# LLM Data Auditor - Demo Run

- Provider: `openai`
- Model: `muse-spark-1.3-contributor`
- Index documents: 202
- Embedder: `sentence-transformer:sentence-transformers/all-MiniLM-L6-v2`

## Q1. Give me a statistical health check of the dataset: how many images and boxes are there, and what does the box-area distribution look like?

**Dataset Health Check – Robotic-Arm (Grounding DINO auto-labelled)**

**1. Counts [overview]:**
- Images: **168**
- Annotations (boxes): **283**
- Categories: **1** – `robotic arm: 283`
- Images without annotations: **0**
- Annotations / image: mean **1.68**, std **0.90**, min **1.0**, p50 **1.0**, p75 **2.0**, p95 **3.0**, max **6.0**
- Image size: width **900 – 4096 px** (mean 2298.6), height **766 – 4096 px** (mean 2095.1)
- Validation: valid, 0 errors.
- Source note: annotations were produced zero-shot with Grounding DINO and converted to COCO xywh boxes [overview].

**2. Box-area distribution (relative = fraction of image area):**
- Mean **0.3232**, std **0.2767**
- min **0.00234**, p05 **0.01807**, p25 **0.09495**, p50 **0.26245**, p75 **0.43716**, p95 **0.94868**, max **0.99850**
- Histogram:
  - <0.1%: **0**
  - 0.1-0.5%: **3**
  - 0.5-1%: **5**
  - 1-5%: **37**
  - 5-10%: **28**
  - >10%: **210**

> Distribution is heavily right-skewed to **large boxes** [box-area-stats]. Median 26.2% and 210/283 boxes >10% means most boxes cover a large portion of the image. p95 94.9% and max 99.85% indicate near-full-image boxes – typical failure mode of zero-shot grounding.

**3. Other size / shape flags:**
- Tiny boxes (<0.5% area): **3**
- Extreme aspect-ratio (>10): **1**
- Aspect-ratio: min **1.003**, p50 **1.418**, p75 **1.793**, p95 **3.396**, max **12.145**, mean **1.711**

**Health interpretation:**
- Positive: no empty images, good density (1-2 per image), almost no tiny/fragment boxes.
- Concern: dominance of very large boxes suggests over-inclusive / whole-scene labelling. Recommend manual review of >90% area boxes before training.

Limitation: single-class dataset, no train/val split info in this check.


**Tool calls**

- `dataset_overview({})` -> `{"num_images": 168, "num_annotations": 283, "categories": {"robotic arm": 283}, "images_without_annotations": 0, "annotations_per_image": {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}, "image_width": {"min": 900.0, "max": 4096.0, "mean": 2298.589285714286}, "image_height": {"min": 766.0, "max": 4096.0, "mean": 2095.0833333333335}, "licences": {"CC BY-SA 4.0": 96, "Public domain": 12, "CC BY-SA 3.0": 27, "CC BY 4.0": 5, "CC BY 2.0": 13, "CC BY-SA 2.0": 4, "CC BY 3.0": 4, "CC0": 6, "CC BY-SA 3.0 de": 1}, "validation_valid": true, "validation_errors": [], "validation_warnings": []}`
- `box_area_stats({"relative": true})` -> `{"relative": true, "quantiles": {"min": 0.002339052924806028, "p05": 0.018068592047747793, "p25": 0.09495346815586353, "p50": 0.26244623986879984, "p75": 0.43715687554539967, "p95": 0.9486764250294657, "max": 0.9985026611328125, "mean": 0.323213077786498, "std": 0.27671187525585006}, "histogram_relative": {"<0.1%": 0, "0.1-0.5%": 3, "0.5-1%": 5, "1-5%": 37, "5-10%": 28, ">10%": 210}, "tiny_boxes_relative_lt_0_005": 3, "extreme_aspect_ratio_gt_10": 1, "aspect_ratio": {"min": 1.0036972960906325, "p05": 1.0169069267979505, "p25": 1.1840726925667366, "p50": 1.4180652015660968, "p75": 1.7926671022381093, "p95": 3.3957370089192254, "max": 12.145422462113347, "mean": 1.7106736068623998, "std": 1.0800227963158027}}`

**Retrieved documents**
- `box-area-stats` (score 0.559)
- `suspicious-boxes` (score 0.469)
- `overview` (score 0.414)
- `image-109` (score 0.408)
- `image-124` (score 0.406)

## Q2. Find suspiciously small bounding boxes and name the images they belong to.

**Suspicious boxes audit** [suspicious-boxes]

Tool thresholds: `area < 0.5%` of image area, `aspect ratio > 10.0`
- Total annotations checked: **283**
- Flagged: **4 / 283 = 1.41%**
- Small-area: **3**
- Extreme aspect-ratio: **1**

### Suspiciously small - 3 boxes

**1. Image 88 - `6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg`**
- ann 137: bbox `[1943.79, 2266.47, 104.13, 167.5]`, area **0.2339%**, aspect **1.609**, score 0.2848, reason `small_area`
- ann 136: bbox `[1799.55, 2283.59, 118.65, 270.29]`, area **0.4301%**, aspect **2.278**, score 0.3213, reason `small_area`

Same image contains 2/3 small boxes.

**2. Image 74 - `17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg`**
- ann 110: bbox `[306.76, 729.54, 52.74, 147.84]`, area **0.2789%**, aspect **2.803**, score 0.3606, reason `small_area`

### Other flag - not small, extreme shape

**3. Image 32 - `b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg`**
- ann 47: bbox `[899.06, 2.5, 96.34, 1170.09]`, area **3.5835%**, aspect **12.145**, score 0.3616, reason `extreme_aspect_ratio`

Limitation: tool + metadata only - cannot confirm if small boxes are distant robots vs Grounding DINO false positives without visual review. All 3 small boxes have low confidence 0.28-0.36.


**Tool calls**

- `find_suspicious_boxes({"area_pct_threshold": 0.005, "aspect_ratio_threshold": 10.0, "limit": 20})` -> `{"total_annotations": 283, "num_flagged": 4, "fraction_flagged": 0.014134275618374558, "area_pct_threshold": 0.005, "aspect_ratio_threshold": 10.0, "small_count": 3, "extreme_aspect_count": 1, "examples": [{"image_id": 88, "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg", "annotation_id": 137, "bbox": [1943.79, 2266.47, 104.13, 167.5], "area_px": 17441.77, "area_pct": 0.002339, "aspect_ratio": 1.609, "score": 0.2848, "reason": "small_area"}, {"image_id": 74, "file_name": "17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg", "annotation_id": 110, "bbox": [306.76, 729.54, 52.74, 147.84], "area_px": 7797.08, "area_pct": 0.002789, "aspect_ratio": 2.803, "score": 0.3606, "reason": "small_area"}, {"image_id": 88, "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg", "annotation_id": 136, "bbox": [1799.55, 2283.59, 118.65, 270.29], "area_px": 32069.91, "area_pct": 0.004301, "aspect_ratio": 2.278, "score": 0.3213, "reason": "small_area"}, {"image_id": 32, "file_name": "b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg", "annotation_id": 47, "bbox": [899.06, 2.5, 96.34, 1170.09], "area_px": 112726.47, "area_pct": 0.035835, "aspect_ratio": 12 ...`

**Retrieved documents**
- `suspicious-boxes` (score 0.674)
- `image-137` (score 0.515)
- `image-129` (score 0.499)
- `image-139` (score 0.495)
- `image-138` (score 0.487)

## Q3. Is there any class imbalance or image-level annotation imbalance?

**Class imbalance: No — not applicable**

- Dataset is single-class: `{'robotic arm': 283}` with `class_imbalance_ratio: 1.0` [class-balance].
- Verified by tools: 168 images, 283 annotations, 0 images without annotations.
- As noted: "The dataset is single-class, so class imbalance is not applicable; image-level density is the relevant balance signal." [class-balance]

**Image-level annotation imbalance: Mild right-skew, not severe**

Density per image from tools:
- `mean: 1.6845238095238095, std: 0.9006603460555572`
- `min: 1.0, p05: 1.0, p25: 1.0, p50: 1.0, p75: 2.0, p95: 3.0, max: 6.0`
- Consistent with validation: `annotations_per_image_mean: 1.6845238095238095, annotations_per_image_max: 6` [validation-report]

Interpretation:
- Majority of images have 1 annotation (median = 1.0).
- 75% have ≤2, 95% have ≤3.
- Tail: few dense images — e.g. image_id 15 with 6 annotations, image_id 28,64,98,104 with 4 each.
- Sparse tail: many images with 1, e.g. image_id 164,165,167,168,169.

Conclusion: No class imbalance to mitigate. Image-level density is skewed toward 1 box/image with a small dense tail up to 6, which is expected for this task and does not indicate a health issue.

Limitation: Tools report counts only; cannot assess semantic diversity / duplicate scenes from these stats.


**Tool calls**

- `class_balance({})` -> `{"class_counts": {"robotic arm": 283}, "class_imbalance_ratio": 1.0, "single_class": true, "note": "Only one class is present, so class imbalance is not applicable. Image-level density is reported instead.", "annotation_density": {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}, "images_without_annotations": 0, "densest_images": [{"image_id": 15, "annotations": 6}, {"image_id": 28, "annotations": 4}, {"image_id": 64, "annotations": 4}, {"image_id": 98, "annotations": 4}, {"image_id": 104, "annotations": 4}], "sparsest_images": [{"image_id": 164, "annotations": 1}, {"image_id": 165, "annotations": 1}, {"image_id": 167, "annotations": 1}, {"image_id": 168, "annotations": 1}, {"image_id": 169, "annotations": 1}]}`
- `dataset_overview({})` -> `{"num_images": 168, "num_annotations": 283, "categories": {"robotic arm": 283}, "images_without_annotations": 0, "annotations_per_image": {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}, "image_width": {"min": 900.0, "max": 4096.0, "mean": 2298.589285714286}, "image_height": {"min": 766.0, "max": 4096.0, "mean": 2095.0833333333335}, "licences": {"CC BY-SA 4.0": 96, "Public domain": 12, "CC BY-SA 3.0": 27, "CC BY 4.0": 5, "CC BY 2.0": 13, "CC BY-SA 2.0": 4, "CC BY 3.0": 4, "CC0": 6, "CC BY-SA 3.0 de": 1}, "validation_valid": true, "validation_errors": [], "validation_warnings": []}`

**Retrieved documents**
- `class-balance` (score 0.593)
- `image-111` (score 0.398)
- `image-110` (score 0.384)
- `image-132` (score 0.380)
- `validation-report` (score 0.377)

## Q4. Did the detector overfit? Compare training and validation loss across epochs.

Yes — **overfitting signal = true**.

**Loss divergence:**

* `train_loss`: 33.69 epoch-1 → 3.99 epoch-27, drop 29.69
* `val_loss`: 5.44 epoch-1 → 4.83 epoch-27, drop 0.60
* `final_generalisation_gap`: 0.84 [train 3.99 vs val 4.83]
* Interpretation returned: `Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint.`

Training falls monotonically after epoch-7 with minor noise:
5.54 → 5.26 → 5.23 → 5.05 → 4.88 → 4.70 [training-epoch-12] → 4.63 [training-epoch-14] → 4.51 [training-epoch-17] → 4.18 [training-epoch-19] → 4.18 [training-epoch-21] → 4.07 [training-epoch-23] → 3.91 → 3.99.

Validation plateaus / oscillates ~4.7-5.1 after epoch-12:
4.97 → 4.90 [training-epoch-12] → 4.85 → 5.37 [training-epoch-14] → 4.74 [training-epoch-17] → 4.90 [training-epoch-19] → 4.99 [training-epoch-21] → 4.92 [training-epoch-23] → 4.75 → 5.05 → 4.83.

No sustained val improvement while train keeps improving.

**Best checkpoint:**

* best mAP@0.5 0.186 at epoch-17
* best val-loss epoch-18
* final epoch-26: val mAP 0.152, precision 0.0159, recall 0.76 with 1190 detections for 25 ground-truth — high recall / very low precision pattern also seen in retrieved epochs, e.g. epoch-22 precision 0.0139 recall 0.64 [training-epoch-21], epoch-20 precision 0.0125 recall 0.56 [training-epoch-19], epoch-15 precision 0.0124 recall 0.72 [training-epoch-14].

Retain epoch-17/18, do not use final epoch.


**Tool calls**

- `training_summary({})` -> `{"epochs": 27, "best_epoch": 17, "best_val_loss": 4.9606874199474555, "best_loss_epoch": 18, "best_val_map50": 0.18601056933403015, "best_map_epoch": 17, "final": {"epoch": 26, "learning_rate": 0.00015027699154908415, "train_loss": 3.9980318403955715, "train_objectness": 1.157906969981407, "train_box": 0.5680249689230278, "train_positives": 232.0, "val_loss": 4.838055049671846, "val_map50": 0.15280155837535858, "val_precision": 0.0159663874655962, "val_recall": 0.7599999904632568, "val_detections": 1190, "val_ground_truth": 25, "epoch_seconds": 20.3462872505188}, "train_loss_drop": 29.68931466074132, "val_loss_drop": 0.6041895081015198, "final_generalisation_gap": 0.8400232092762745, "overfitting_signal": true, "interpretation": "Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint."}`
- `training_summary({"metric": "train_loss"})` -> `{"epochs": 27, "best_epoch": 17, "best_val_loss": 4.9606874199474555, "best_loss_epoch": 18, "best_val_map50": 0.18601056933403015, "best_map_epoch": 17, "final": {"epoch": 26, "learning_rate": 0.00015027699154908415, "train_loss": 3.9980318403955715, "train_objectness": 1.157906969981407, "train_box": 0.5680249689230278, "train_positives": 232.0, "val_loss": 4.838055049671846, "val_map50": 0.15280155837535858, "val_precision": 0.0159663874655962, "val_recall": 0.7599999904632568, "val_detections": 1190, "val_ground_truth": 25, "epoch_seconds": 20.3462872505188}, "train_loss_drop": 29.68931466074132, "val_loss_drop": 0.6041895081015198, "final_generalisation_gap": 0.8400232092762745, "overfitting_signal": true, "interpretation": "Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint.", "series": [{"epoch": 1, "value": 33.68734650113689}, {"epoch": 2, "value": 7.468869052716156}, {"epoch": 3, "value": 6.464067921709659}, {"epoch": 4, "value": 6.080940246582031}, {"epoch": 5, "value": 5.7018729537280635}, {"epoch": 6, "value": 5.407131928116528}, {"epoch": 7, "value": 5.541457895022719}, {"epoch": 8, "value": 5.269 ...`
- `training_summary({"metric": "val_loss"})` -> `{"epochs": 27, "best_epoch": 17, "best_val_loss": 4.9606874199474555, "best_loss_epoch": 18, "best_val_map50": 0.18601056933403015, "best_map_epoch": 17, "final": {"epoch": 26, "learning_rate": 0.00015027699154908415, "train_loss": 3.9980318403955715, "train_objectness": 1.157906969981407, "train_box": 0.5680249689230278, "train_positives": 232.0, "val_loss": 4.838055049671846, "val_map50": 0.15280155837535858, "val_precision": 0.0159663874655962, "val_recall": 0.7599999904632568, "val_detections": 1190, "val_ground_truth": 25, "epoch_seconds": 20.3462872505188}, "train_loss_drop": 29.68931466074132, "val_loss_drop": 0.6041895081015198, "final_generalisation_gap": 0.8400232092762745, "overfitting_signal": true, "interpretation": "Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint.", "series": [{"epoch": 1, "value": 5.442244557773366}, {"epoch": 2, "value": 10.501571991864372}, {"epoch": 3, "value": 5.875599244061639}, {"epoch": 4, "value": 5.0292067527771}, {"epoch": 5, "value": 5.311146792243509}, {"epoch": 6, "value": 5.6564609864178825}, {"epoch": 7, "value": 5.294165274676154}, {"epoch": 8, "value": 5.9309 ...`

**Retrieved documents**
- `training-epoch-21` (score 0.625)
- `training-epoch-19` (score 0.623)
- `training-epoch-12` (score 0.622)
- `training-epoch-14` (score 0.621)
- `training-epoch-17` (score 0.620)
