# LLM Data Auditor - Demo Run

- Provider: `offline`
- Model: `deterministic-offline-planner`
- Index documents: 202
- Embedder: `sentence-transformer:sentence-transformers/all-MiniLM-L6-v2`

## Q1. Give me a statistical health check of the dataset: how many images and boxes are there, and what does the box-area distribution look like?

**Offline deterministic audit.** No LLM API key was configured, so this answer was produced by the built-in planner using the same retrieval index and Python tools an LLM would call.

- Dataset: **168 images**, **283 boxes**, categories {'robotic arm': 283}, 0 images without boxes.
- Image sizes: width 900-4096 px, height 766-4096 px.
- Box area (relative): median 26.2446%, p05 1.8069%, p95 94.8676%; tiny (<0.5%): 3, extreme aspect (>10): 1.
- Suspicious boxes: **4 / 283** (1.41%) flagged. Small-area: 3, extreme-aspect: 1.

| Image | File | Area % | Aspect | Reason |
|---:|---|---:|---:|---|
| 88 | 6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg | 0.2339% | 1.61 | small_area |
| 74 | 17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg | 0.2789% | 2.80 | small_area |
| 88 | 6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg | 0.4301% | 2.28 | small_area |
| 32 | b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg | 3.5835% | 12.14 | extreme_aspect_ratio |
- Class balance: {'robotic arm': 283}; Only one class is present, so class imbalance is not applicable. Image-level density is reported instead. Densest images: [{'image_id': 15, 'annotations': 6}, {'image_id': 28, 'annotations': 4}, {'image_id': 64, 'annotations': 4}].
- Training: best epoch **17** (val loss 4.9607, mAP@0.5 0.1860); final train/val loss 3.9980/4.8381; generalisation gap 0.8400. Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint.

**Retrieved evidence**
- [box-area-stats] (score 0.559) Box-area statistics. Relative area (fraction of image): {"min": 0.002339052924806028, "p05": 0.018068592047747793, "p25": 0.09495346815586353, "p50": 0.26244623986879984, "p75": 0.43715687554539967, "p95": 0.9486764250294657, "max": 0.9985026611328125, "mean": 0.323213077786498, "std": 0.27671187525585006}. Pixel area:
- [suspicious-boxes] (score 0.469) Suspicious bounding boxes. 4 of 283 boxes (1.41%) are either smaller than 0.5% of the image area or have an aspect ratio above 10. Examples: image 88 (6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg) box [1943.79, 2266.47, 104.13, 167.5] area 0.2339% aspect 1.61; image 74 (17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.
- [overview] (score 0.414) Dataset overview. The COCO file contains 168 images, 283 bounding-box annotations and 1 categories. Class counts: {'robotic arm': 283}. Images without annotations: 0. Annotations per image: {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.90066034
- [image-109] (score 0.408) Image 109, file b596f689a4d50331_Assay_plate_carousel.jpg.jpg, 2048x1152 px, licence Public domain, source https://commons.wikimedia.org/wiki/File:Assay_plate_carousel.jpg. Annotation 177: bbox [970.0, 0.0, 537.3, 1146.8], area 616137.3 px (26.1153% of image), aspect 2.13, confidence 0.4984. Annotation 178: bbox [1665.

**Tools used:** `box_area_stats`, `find_suspicious_boxes`, `class_balance`, `training_summary`, `dataset_overview`

**Tool calls**

- `box_area_stats({"relative": true})` -> `{"relative": true, "quantiles": {"min": 0.002339052924806028, "p05": 0.018068592047747793, "p25": 0.09495346815586353, "p50": 0.26244623986879984, "p75": 0.43715687554539967, "p95": 0.9486764250294657, "max": 0.9985026611328125, "mean": 0.323213077786498, "std": 0.27671187525585006}, "histogram_relative": {"<0.1%": 0, "0.1-0.5%": 3, "0.5-1%": 5, "1-5%": 37, "5-10%": 28, ">10%": 210}, "tiny_boxes_relative_lt_0_005": 3, "extreme_aspect_ratio_gt_10": 1, "aspect_ratio": {"min": 1.0036972960906325, "p05": 1.0169069267979505, "p25": 1.1840726925667366, "p50": 1.4180652015660968, "p75": 1.7926671022381093, "p95": 3.3957370089192254, "max": 12.145422462113347, "mean": 1.7106736068623998, "std": 1.0800227963158027}}`
- `find_suspicious_boxes({"limit": 10})` -> `{"total_annotations": 283, "num_flagged": 4, "fraction_flagged": 0.014134275618374558, "area_pct_threshold": 0.005, "aspect_ratio_threshold": 10.0, "small_count": 3, "extreme_aspect_count": 1, "examples": [{"image_id": 88, "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg", "annotation_id": 137, "bbox": [1943.79, 2266.47, 104.13, 167.5], "area_px": 17441.77, "area_pct": 0.002339, "aspect_ratio": 1.609, "score": 0.2848, "reason": "small_area"}, {"image_id": 74, "file_name": "17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg", "annotation_id": 110, "bbox": [306.76, 729.54, 52.74, 147.84], "area_px": 7797.08, "area_pct": 0.002789, "aspect_ratio": 2.803, "score": 0.3606, "reason": "small_area"}, {"image_id": 88, "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg", "annotation_id": 136, "bbox": [1799.55, 2283.59, 118.65, 270.29], "area_px": 32069.91, "area_pct": 0.004301, "aspect_ratio": 2.278, "score": 0.3213, "reason": "small_area"}, {"image_id": 32, "file_name": "b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg", "annotation_id": 47, "bbox": [899.06, 2.5, 96.34, 1170.09], "area_px": 112726.47, "area_pct": 0.035835, "aspect_ratio": 12 ...`
- `class_balance({})` -> `{"class_counts": {"robotic arm": 283}, "class_imbalance_ratio": 1.0, "single_class": true, "note": "Only one class is present, so class imbalance is not applicable. Image-level density is reported instead.", "annotation_density": {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}, "images_without_annotations": 0, "densest_images": [{"image_id": 15, "annotations": 6}, {"image_id": 28, "annotations": 4}, {"image_id": 64, "annotations": 4}, {"image_id": 98, "annotations": 4}, {"image_id": 104, "annotations": 4}], "sparsest_images": [{"image_id": 164, "annotations": 1}, {"image_id": 165, "annotations": 1}, {"image_id": 167, "annotations": 1}, {"image_id": 168, "annotations": 1}, {"image_id": 169, "annotations": 1}]}`
- `training_summary({})` -> `{"epochs": 27, "best_epoch": 17, "best_val_loss": 4.9606874199474555, "best_loss_epoch": 18, "best_val_map50": 0.18601056933403015, "best_map_epoch": 17, "final": {"epoch": 26, "learning_rate": 0.00015027699154908415, "train_loss": 3.9980318403955715, "train_objectness": 1.157906969981407, "train_box": 0.5680249689230278, "train_positives": 232.0, "val_loss": 4.838055049671846, "val_map50": 0.15280155837535858, "val_precision": 0.0159663874655962, "val_recall": 0.7599999904632568, "val_detections": 1190, "val_ground_truth": 25, "epoch_seconds": 20.3462872505188}, "train_loss_drop": 29.68931466074132, "val_loss_drop": 0.6041895081015198, "final_generalisation_gap": 0.8400232092762745, "overfitting_signal": true, "interpretation": "Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint."}`
- `dataset_overview({})` -> `{"num_images": 168, "num_annotations": 283, "categories": {"robotic arm": 283}, "images_without_annotations": 0, "annotations_per_image": {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}, "image_width": {"min": 900.0, "max": 4096.0, "mean": 2298.589285714286}, "image_height": {"min": 766.0, "max": 4096.0, "mean": 2095.0833333333335}, "licences": {"CC BY-SA 4.0": 96, "Public domain": 12, "CC BY-SA 3.0": 27, "CC BY 4.0": 5, "CC BY 2.0": 13, "CC BY-SA 2.0": 4, "CC BY 3.0": 4, "CC0": 6, "CC BY-SA 3.0 de": 1}, "validation_valid": true, "validation_errors": [], "validation_warnings": []}`

**Retrieved documents**
- `box-area-stats` (score 0.559)
- `suspicious-boxes` (score 0.469)
- `overview` (score 0.414)
- `image-109` (score 0.408)
- `image-124` (score 0.406)

## Q2. Find suspiciously small bounding boxes and name the images they belong to.

**Offline deterministic audit.** No LLM API key was configured, so this answer was produced by the built-in planner using the same retrieval index and Python tools an LLM would call.

- Box area (relative): median 26.2446%, p05 1.8069%, p95 94.8676%; tiny (<0.5%): 3, extreme aspect (>10): 1.
- Suspicious boxes: **4 / 283** (1.41%) flagged. Small-area: 3, extreme-aspect: 1.

| Image | File | Area % | Aspect | Reason |
|---:|---|---:|---:|---|
| 88 | 6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg | 0.2339% | 1.61 | small_area |
| 74 | 17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg | 0.2789% | 2.80 | small_area |
| 88 | 6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg | 0.4301% | 2.28 | small_area |
| 32 | b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg | 3.5835% | 12.14 | extreme_aspect_ratio |

**Retrieved evidence**
- [suspicious-boxes] (score 0.674) Suspicious bounding boxes. 4 of 283 boxes (1.41%) are either smaller than 0.5% of the image area or have an aspect ratio above 10. Examples: image 88 (6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg) box [1943.79, 2266.47, 104.13, 167.5] area 0.2339% aspect 1.61; image 74 (17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.
- [image-137] (score 0.515) Image 137, file c6d4046bd07a1a84_OTTO_1500_.jpg.jpg, 2048x1365 px, licence CC BY-SA 4.0, source https://commons.wikimedia.org/wiki/File:OTTO_1500_.jpg. Annotation 234: bbox [51.9, 687.7, 1926.4, 554.6], area 1068309.9 px (38.2151% of image), aspect 3.47, confidence 0.8714.
- [image-129] (score 0.499) Image 129, file b46d2417e4e6b524_IMAG0582.jpg.jpg, 2048x1535 px, licence CC BY-SA 3.0, source https://commons.wikimedia.org/wiki/File:IMAG0582.jpg. Annotation 217: bbox [1319.3, 396.4, 272.8, 322.9], area 88070.3 px (2.8015% of image), aspect 1.18, confidence 0.7531.
- [image-139] (score 0.495) Image 139, file 2fa09fc309e8bce8_Aligning_robots_69600417_.jpg.jpg, 2272x1704 px, licence CC BY-SA 2.0, source https://commons.wikimedia.org/wiki/File:Aligning_robots_(69600417).jpg. Annotation 236: bbox [131.0, 163.6, 730.4, 1103.1], area 805719.1 px (20.8116% of image), aspect 1.51, confidence 0.431. Annotation 237: 

**Tools used:** `box_area_stats`, `find_suspicious_boxes`

**Tool calls**

- `box_area_stats({"relative": true})` -> `{"relative": true, "quantiles": {"min": 0.002339052924806028, "p05": 0.018068592047747793, "p25": 0.09495346815586353, "p50": 0.26244623986879984, "p75": 0.43715687554539967, "p95": 0.9486764250294657, "max": 0.9985026611328125, "mean": 0.323213077786498, "std": 0.27671187525585006}, "histogram_relative": {"<0.1%": 0, "0.1-0.5%": 3, "0.5-1%": 5, "1-5%": 37, "5-10%": 28, ">10%": 210}, "tiny_boxes_relative_lt_0_005": 3, "extreme_aspect_ratio_gt_10": 1, "aspect_ratio": {"min": 1.0036972960906325, "p05": 1.0169069267979505, "p25": 1.1840726925667366, "p50": 1.4180652015660968, "p75": 1.7926671022381093, "p95": 3.3957370089192254, "max": 12.145422462113347, "mean": 1.7106736068623998, "std": 1.0800227963158027}}`
- `find_suspicious_boxes({"limit": 10})` -> `{"total_annotations": 283, "num_flagged": 4, "fraction_flagged": 0.014134275618374558, "area_pct_threshold": 0.005, "aspect_ratio_threshold": 10.0, "small_count": 3, "extreme_aspect_count": 1, "examples": [{"image_id": 88, "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg", "annotation_id": 137, "bbox": [1943.79, 2266.47, 104.13, 167.5], "area_px": 17441.77, "area_pct": 0.002339, "aspect_ratio": 1.609, "score": 0.2848, "reason": "small_area"}, {"image_id": 74, "file_name": "17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg", "annotation_id": 110, "bbox": [306.76, 729.54, 52.74, 147.84], "area_px": 7797.08, "area_pct": 0.002789, "aspect_ratio": 2.803, "score": 0.3606, "reason": "small_area"}, {"image_id": 88, "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg", "annotation_id": 136, "bbox": [1799.55, 2283.59, 118.65, 270.29], "area_px": 32069.91, "area_pct": 0.004301, "aspect_ratio": 2.278, "score": 0.3213, "reason": "small_area"}, {"image_id": 32, "file_name": "b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg", "annotation_id": 47, "bbox": [899.06, 2.5, 96.34, 1170.09], "area_px": 112726.47, "area_pct": 0.035835, "aspect_ratio": 12 ...`

**Retrieved documents**
- `suspicious-boxes` (score 0.674)
- `image-137` (score 0.515)
- `image-129` (score 0.499)
- `image-139` (score 0.495)
- `image-138` (score 0.487)

## Q3. Is there any class imbalance or image-level annotation imbalance?

**Offline deterministic audit.** No LLM API key was configured, so this answer was produced by the built-in planner using the same retrieval index and Python tools an LLM would call.

- Class balance: {'robotic arm': 283}; Only one class is present, so class imbalance is not applicable. Image-level density is reported instead. Densest images: [{'image_id': 15, 'annotations': 6}, {'image_id': 28, 'annotations': 4}, {'image_id': 64, 'annotations': 4}].

**Retrieved evidence**
- [class-balance] (score 0.593) Class balance. Categories: {'robotic arm': 283}. Class imbalance ratio: 1.0. Annotation density per image: {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}. The dataset is single-class, so class imbalance is not applicable; image
- [image-111] (score 0.398) Image 111, file eab81c80d916b687_BiolityRoboticsPrototypeMark2_photo1.jpg.jpg, 2048x1024 px, licence CC BY-SA 4.0, source https://commons.wikimedia.org/wiki/File:BiolityRoboticsPrototypeMark2_photo1.jpg. Annotation 183: bbox [1719.0, 33.6, 218.6, 980.7], area 214389.8 px (10.2229% of image), aspect 4.49, confidence 0.3
- [image-110] (score 0.384) Image 110, file e9b1bc1b46ecb040_BiolityRoboticsPrototypeMark1_photo3.jpg.jpg, 2048x1024 px, licence CC BY-SA 4.0, source https://commons.wikimedia.org/wiki/File:BiolityRoboticsPrototypeMark1_photo3.jpg. Annotation 181: bbox [606.2, 382.8, 586.3, 552.7], area 324060.1 px (15.4524% of image), aspect 1.06, confidence 0.4
- [image-132] (score 0.380) Image 132, file 8dd1214b9f8f49b7_IntelliCart1.jpg.jpg, 2048x1536 px, licence Public domain, source https://commons.wikimedia.org/wiki/File:IntelliCart1.jpg. Annotation 225: bbox [515.1, 465.3, 1127.3, 818.0], area 922102.7 px (29.3129% of image), aspect 1.38, confidence 0.3624. Annotation 226: bbox [1174.5, 275.9, 331.

**Tools used:** `class_balance`

**Tool calls**

- `class_balance({})` -> `{"class_counts": {"robotic arm": 283}, "class_imbalance_ratio": 1.0, "single_class": true, "note": "Only one class is present, so class imbalance is not applicable. Image-level density is reported instead.", "annotation_density": {"min": 1.0, "p05": 1.0, "p25": 1.0, "p50": 1.0, "p75": 2.0, "p95": 3.0, "max": 6.0, "mean": 1.6845238095238095, "std": 0.9006603460555572}, "images_without_annotations": 0, "densest_images": [{"image_id": 15, "annotations": 6}, {"image_id": 28, "annotations": 4}, {"image_id": 64, "annotations": 4}, {"image_id": 98, "annotations": 4}, {"image_id": 104, "annotations": 4}], "sparsest_images": [{"image_id": 164, "annotations": 1}, {"image_id": 165, "annotations": 1}, {"image_id": 167, "annotations": 1}, {"image_id": 168, "annotations": 1}, {"image_id": 169, "annotations": 1}]}`

**Retrieved documents**
- `class-balance` (score 0.593)
- `image-111` (score 0.398)
- `image-110` (score 0.384)
- `image-132` (score 0.380)
- `validation-report` (score 0.377)

## Q4. Did the detector overfit? Compare training and validation loss across epochs.

**Offline deterministic audit.** No LLM API key was configured, so this answer was produced by the built-in planner using the same retrieval index and Python tools an LLM would call.

- Training: best epoch **17** (val loss 4.9607, mAP@0.5 0.1860); final train/val loss 3.9980/4.8381; generalisation gap 0.8400. Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint.

**Retrieved evidence**
- [training-epoch-21] (score 0.625) Training epoch 22. Train loss 4.1895740423629535, objectness loss 1.2077583234701583, box loss 0.5963631450240292, validation loss 4.995101255529067, validation mAP@0.5 0.15144215524196625, precision 0.013925151899456978, recall 0.6399999856948853, learning rate 0.0002505, epoch time 24.89206290245056 s.
- [training-epoch-19] (score 0.623) Training epoch 20. Train loss 4.185407108335353, objectness loss 1.2293077760667943, box loss 0.5912198682329548, validation loss 4.9073768643771905, validation mAP@0.5 0.15717139840126038, precision 0.012522361241281033, recall 0.5600000023841858, learning rate 0.0002915663502750431, epoch time 22.479976892471313 s.
- [training-epoch-12] (score 0.622) Training epoch 13. Train loss 4.70287754286581, objectness loss 1.3291148819140535, box loss 0.6747525218707412, validation loss 4.900989280027502, validation mAP@0.5 0.08570411801338196, precision 0.015799256041646004, recall 0.6800000071525574, learning rate 0.00041948175212062243, epoch time 20.173157691955566 s.
- [training-epoch-14] (score 0.621) Training epoch 15. Train loss 4.630954785133476, objectness loss 1.2970284828499181, box loss 0.6667852695308515, validation loss 5.3758925409878, validation mAP@0.5 0.1343330442905426, precision 0.012430938892066479, recall 0.7200000286102295, learning rate 0.0003869635654515456, epoch time 22.72990345954895 s.

**Tools used:** `training_summary`

**Tool calls**

- `training_summary({})` -> `{"epochs": 27, "best_epoch": 17, "best_val_loss": 4.9606874199474555, "best_loss_epoch": 18, "best_val_map50": 0.18601056933403015, "best_map_epoch": 17, "final": {"epoch": 26, "learning_rate": 0.00015027699154908415, "train_loss": 3.9980318403955715, "train_objectness": 1.157906969981407, "train_box": 0.5680249689230278, "train_positives": 232.0, "val_loss": 4.838055049671846, "val_map50": 0.15280155837535858, "val_precision": 0.0159663874655962, "val_recall": 0.7599999904632568, "val_detections": 1190, "val_ground_truth": 25, "epoch_seconds": 20.3462872505188}, "train_loss_drop": 29.68931466074132, "val_loss_drop": 0.6041895081015198, "final_generalisation_gap": 0.8400232092762745, "overfitting_signal": true, "interpretation": "Validation loss has started to rise while training loss continues to fall; early stopping should retain the best checkpoint."}`

**Retrieved documents**
- `training-epoch-21` (score 0.625)
- `training-epoch-19` (score 0.623)
- `training-epoch-12` (score 0.622)
- `training-epoch-14` (score 0.621)
- `training-epoch-17` (score 0.620)
