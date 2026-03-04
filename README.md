Aerial GCP Detection Submission



1\. **Approach \& Architecture**

I formulated this as an object detection and regression task. I utilized Transfer Learning with the YOLO11n (Nano) architecture. 

**Reason**: I chose a Nano model to balance the 6-hour time constraint with the need for high-speed inference.



2\. **Training Strategy \& Loss Functions**

**Loss Profile:** The model uses CIoU (Complete Intersection over Union) loss for precise bounding box regression (solving for the marker center) and Cross-Entropy loss for shape classification.

**Resolution**: I trained at `imgsz=1024`. Standard 640px downscaling was rejected because it would have rendered the small GCP markers into single, unidentifiable pixels.

**Augmentation:** I utilized Mosaic augmentation for the first 80% of training to improve scale-robustness, closing the mosaic dataloader for the final epochs to stabilize coordinate precision.



3\. **Dataset Challenges \& Mitigations**

**Documentation Discrepancy**: The prompt stated a resolution of `2048x1365`. However, my EDA revealed images with variable resolutions (exceeding 3000px).

**Dynamic Normalization**: My initial pipeline failed because static division by 2048 created out-of-bounds coordinates (> 1.0). I refactored the pipeline to use `PIL` to dynamically fetch the true `width/height` of every image before normalization.

**Missing Labels**: 3 images lacked the `verified\_shape` key. I implemented a defensive parser that defaulted missing keys to the 'Cross' class to preserve the $(x, y)$ training data.



4\. How to Reproduce Predictions

1\. Install requirements: `pip install ultralytics pillow`

2\. Download `best.pt` from the link in the `weights/` folder.

3\. The inference script in the provided notebook scans the `test\_dataset` directory recursively.

4\. It extracts the center coordinates $(x, y)$ from the highest-confidence bounding box and saves them to `predictions.json`.

