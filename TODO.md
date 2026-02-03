# TODO: Refactor VideoProcessor.recv for Dual-Stream Pipeline with Selfie Segmentation

- [x] Add import for MediaPipe Selfie Segmentation in app.py
- [x] Initialize Selfie Segmentation in VideoProcessor.__init__
- [x] Modify recv function to process frame with Selfie Segmentation
- [x] Create segmented_frame by applying mask (background black)
- [x] Pass segmented_frame to pose_landmarker.detect for pose estimation
- [x] Overlay skeleton landmarks and drawing onto original raw img
- [x] Ensure final output shows original img with overlays, no segmentation mask
