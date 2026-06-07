## Multi-Camera Multi-Vehicle Tracking System

<p align="center">
  <a href="https://arxiv.org/abs/2605.15779"><img src="https://img.shields.io/badge/arXiv-2605.15779-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2605.15779"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-orange.svg" alt="Hugging Face Paper"></a>
  <a href="https://huggingface.co/datasets/jye9/Multi-Camera-Multi-Vehicle-Tracking-System"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue.svg" alt="Hugging Face Dataset"></a>
  <a href="https://huggingface.co/jye9/Multi-Camera-Multi-Vehicle-Tracking-System"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow.svg" alt="Hugging Face Model"></a>
</p>

A production-ready pipeline for multi-target, multi-camera vehicle tracking using Ultralytics YOLO for detection and Supervision for tracking/annotation. The system processes multiple UAV videos in parallel, assigns global IDs across cameras, annotates bounding boxes/labels/trajectories, and exports per-camera videos and CSVs with rich metadata (including speed and direction).

<p align="center">
  <img src="assets/Pipeline.png" alt="Multi-Camera Multi-Vehicle Tracking Pipeline" width="100%"/>
</p>

### Key Features

- **Multi-camera processing**: Track vehicles across UAV1, UAV2, and UAV3 simultaneously.
- **Global ID assignment**: Stable IDs per vehicle with simple cross-camera matching in overlap regions.
- **Accurate overlays**: Supervision Box/Label/Trace annotators for clean visuals, plus camera/region overlays.
- **Speed and direction**: Per-vehicle speed (km/h) via pixel-to-meter scaling and direction estimation.
- **Structured outputs**: Per-camera annotated MP4 videos and CSVs with detection, tracking, and custom fields.
- **Parallelization**: Threaded frame processing across cameras for efficient throughput.

### Video Data Assets

The video data assets used in this project (`uav1_1min.mp4`, `uav2_1min.mp4`, `uav3_1min.mp4`) are available for download:

* **Hugging Face Dataset**: [Multi-Camera-Multi-Vehicle-Tracking-System (UAV Dataset)](https://huggingface.co/datasets/jye9/Multi-Camera-Multi-Vehicle-Tracking-System) (Recommended)
* **Google Drive Folder**: [Download Video Assets](https://drive.google.com/drive/folders/1360UAG3-CvcRBY5wfM2L_9VRMTiupVJz?usp=sharing)

After downloading, place the videos in the `videos/` directory (or update the paths in `config.py` or via CLI).

## Demo

<p align="center">
  <img src="assets/uav1.jpg" alt="UAV1" width="32%"/>
  <img src="assets/uav2.jpg" alt="UAV2" width="32%"/>
  <img src="assets/uav3.jpg" alt="UAV3" width="32%"/>
<br/>
<em>Tip: Observe the red car with ID 70 tracked consistently across all UAV cameras.</em>
</p>

## Project Structure

```
.
├── main.py                          # CLI entrypoint (args, tracker orchestration)
├── multi_camera_tracker.py          # Tracker class and orchestration (imports setup/processing)
├── multi_camera_tracker_setup.py    # Camera setup (annotators, sinks, trackers)
├── multi_camera_tracker_processing.py # Core frame processing, drawing, CSV appends
├── helper/
│   ├── csv_sink.py                  # CSV writer (schema + custom fields)
│   ├── angle.py                     # Direction helpers
│   └── extract_*                    # Utilities for image extraction (optional)
├── models_zoo/3UAVs.pt              # YOLO model weights (example)
├── videos/                          # Input videos
├── output_videos/                   # Annotated output videos
├── csv/                             # Per-camera CSV outputs
├── config.py                        # Defaults, scales, polygons, thresholds
└── requirements.txt                 # Python dependencies
```

## Requirements

- Python 3.9+
- OpenCV 4.x
- Ultralytics (YOLO)
- Supervision

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.py` to set defaults:

- **Video**: `VIDEO_WIDTH`, `VIDEO_HEIGHT`, `VIDEO_FPS`, `TOTAL_FRAMES` (informational)
- **Polygons**: `SOURCE_UAV1`, `SOURCE_UAV2`, `SOURCE_UAV3` (camera FoV polygon)
- **Scale factors**: `UAV{1,2,3}_X_SCALE`, `UAV{1,2,3}_Y_SCALE` in pixels/meter for speed estimation
- **Paths**:
  - Inputs: `DEFAULT_SOURCE_VIDEO_PATH_UAV1/2/3`
  - Outputs: `DEFAULT_TARGET_VIDEO_PATH_UAV1/2/3`
  - CSVs: `DEFAULT_TARGET_CSV_PATH_UAV1/2/3`
  - Model: `DEFAULT_MODEL_PATH` (e.g., `models_zoo/3UAVs.pt`)
- **Model thresholds**: `DEFAULT_CONFIDENCE_THRESHOLD`, `DEFAULT_IOU_THRESHOLD`

Tip: You can also override all of these via CLI flags (see below) without editing the file.

## Running

Basic run (uses defaults from `config.py`):

```bash
python main.py
```

Specify custom inputs/outputs/model/thresholds:

```bash
python main.py \
  --source_video_path_uav1 videos/uav1_1min.mp4 \
  --target_video_path_uav1 output_videos/1mins_UAV1_output.mp4 \
  --target_csv_path_uav1 csv/1mins_UAV1.csv \
  --source_video_path_uav2 videos/uav2_1min.mp4 \
  --target_video_path_uav2 output_videos/1mins_UAV2_output.mp4 \
  --target_csv_path_uav2 csv/1mins_UAV2.csv \
  --source_video_path_uav3 videos/uav3_1min.mp4 \
  --target_video_path_uav3 output_videos/1mins_UAV3_output.mp4 \
  --target_csv_path_uav3 csv/1mins_UAV3.csv \
  --model_path models_zoo/3UAVs.pt \
  --confidence_threshold 0.5 \
  --iou_threshold 0.5
```

### CLI Arguments

- `--source_video_path_uav{1,2,3}`: Input video paths
- `--target_video_path_uav{1,2,3}`: Output annotated video paths (MP4)
- `--target_csv_path_uav{1,2,3}`: Output CSV paths
- `--model_path`: YOLO weights file path
- `--confidence_threshold`: Detection confidence threshold
- `--iou_threshold`: NMS IOU threshold

## Outputs

### Annotated Videos

Per-camera MP4s with:

- Supervision BoxAnnotator: bounding boxes
- LabelAnnotator: IDs, speed, direction
- TraceAnnotator: trajectories
- Camera/overlap region overlays and counters

Default locations:

- `output_videos/1mins_UAV1_output.mp4`
- `output_videos/1mins_UAV2_output.mp4`
- `output_videos/1mins_UAV3_output.mp4`

### CSV Schema

Generated via `helper/csv_sink.py` with dynamic custom fields. Base header:

```text
x_min, y_min, x_max, y_max, class_id, confidence, tracker_id, speed, <dynamic fields>
```

Custom fields added by the pipeline include at least:

- `frame_index`
- `global_id`
- `camera_id`
- `status` (e.g., active/new_entry/exiting)

Note: Additional keys may be introduced; the sink writes a consistent header per file instance.

## How It Works (High-Level)

1. Load YOLO model and initialize per-camera trackers (ByteTrack via Supervision)
2. Sequentially initialize each camera's first frame to bootstrap IDs
3. Process all cameras in parallel per frame index:
   - Detect, filter by confidence, NMS
   - Track to obtain `tracker_id`
   - Compute anchor points, speed, direction (using per-camera X/Y scales)
   - Maintain global ID mapping and simple cross-camera matching within defined overlap regions
   - Append detection rows to CSV with custom metadata
   - Annotate frame with boxes, labels, traces, regions, counters, and timecode

## Performance Tips

- Ensure GPU acceleration is enabled for Ultralytics
- Use release builds of OpenCV
- Adjust `confidence_threshold`/`iou_threshold` to control detection volume
- Tweak scales `UAV{1,2,3}_X_SCALE/Y_SCALE` for accurate speed
- Reduce trace length (`TraceAnnotator`) for lighter rendering

## Troubleshooting

- "Scalar value for argument 'color' is not numeric": Ensure Supervision annotators are used (we use `BoxAnnotator`/`LabelAnnotator`), not manual `cv2.rectangle` with non-numeric colors.
- Tuple/shape issues on boxes: We now rely on `sv.Detections` directly (`detections.xyxy`). Make sure your model outputs standard Ultralytics results.
- Blank outputs: Verify input paths and that videos contain frames; check logs for "Warning: Camera ... has no frames".
- Incorrect speed: Calibrate `UAV*_X_SCALE`/`UAV*_Y_SCALE` to your scene/altitude.

## Notes on Regions

- Source polygons (`SOURCE_UAV*`) outline each camera FoV for context drawing.
- Overlap regions are auto-drawn and used for simple cross-camera ID matching; positioning logic is implemented in `multi_camera_tracker_processing.py`.

## Development

Run a short clip and inspect logs printed every 100 frames. Output videos and CSVs are written as the run proceeds. Code is structured to keep setup (`multi_camera_tracker_setup.py`) separate from processing (`multi_camera_tracker_processing.py`).

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Supervision](https://github.com/roboflow/supervision)

## Citation

If you find this work, code, or the dataset useful for your research, please cite our paper:

```bibtex
@article{ye2026topology,
  title={A Topology-Aware Spatiotemporal Handover Framework for Continuous Multi-UAV Tracking},
  author={Ye, Jianlin and Kyrkou, Christos and Kolios, Panayiotis},
  journal={arXiv preprint arXiv:2605.15779},
  year={2026}
}
```

## License

This project is licensed under the [Academic and Non-Commercial Research License](LICENSE). It is provided strictly for academic research and non-commercial educational purposes.
