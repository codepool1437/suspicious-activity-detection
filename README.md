# Suspicious Detection

> An experimental computer vision workspace for object detection, pose-based cues and multi-object tracking in recorded video.

**Status: Research prototype — work in progress.** The project explores detection and tracking pipelines using four independent modules. It starts with a small set of observable categories while the broader behaviour-analysis approach is still being evaluated.

Clothing, bags, ordinary phone movements and tracking IDs are **not evidence of suspicious intent or criminal activity**. Results can contain false positives and false negatives, and should only be used for authorized research footage and human review. This is not a production security system or a validated theft detector.

## Features

| Module | Implementation |
| --- | --- |
| Person tracking | YOLO12n and BoT-SORT; displays track IDs across frames |
| Bag detection | YOLO12n; COCO backpack, handbag and suitcase classes |
| Phone pocketing | YOLO11s object detection, YOLO11n-Pose and an experimental wrist/hip proximity heuristic |
| Hoodie detection | Custom YOLO weights for two training labels (Normal / Hoodie) |

The Streamlit workspace supports module selection, video upload, annotated frame previews, progress feedback, downloadable output and review of previously processed clips. Modules run independently; the confidence slider applies to the tracking, bag and hoodie modules, while the phone module retains its original fixed thresholds.

## Architecture

```mermaid
flowchart LR
  A[Video clip] --> B[Streamlit workspace]
  B --> C[Selected module]
  C --> D[YOLO / Pose / BoT-SORT]
  D --> E[OpenCV annotations]
  E --> F[Processed video download]
  E --> G[Frame preview]
```

## Technology

Python · Streamlit · Ultralytics YOLO · OpenCV · NumPy · BoT-SORT

## Local setup

Run from the repository root. Python 3.12 is recommended; a GPU is helpful for longer videos, but short CPU demonstrations are possible.

```powershell
git clone https://github.com/codepool1437/suspicious-activity-detection.git
cd suspicious-activity-detection
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run frontend/app.py
```

If a virtual environment already works, reuse it instead of recreating it.

Choose a module, upload a short authorized clip, select **Start analysis** and download the result. The pretrained YOLO12n, YOLO11s and YOLO11n-Pose weights may download on first use. The existing custom hoodie checkpoint is included at `Model/Hoodie-detection/weights/best.pt`.

To review a previously processed video without inference, open **Review saved output** and upload an MP4/H.264 or WebM file. The processing module's original MP4V output may require a compatible local video player. See [deployment notes](DEPLOYMENT.md).

## Repository layout

```text
frontend/
  app.py                    # Streamlit UI and inference orchestration
  workspace.css             # Workspace styling
Model/Hoodie-detection/
  data.yaml                 # Original dataset configuration and attribution
  weights/best.pt           # Custom trained checkpoint
  training_results/         # Original aggregate metrics, curves and training settings
advanced_botsort.py         # Original standalone tracking experiment
bags.py                     # Original standalone bag experiment
hoodie_detection.py         # Original standalone hoodie experiment
pocket_detection.py         # Original standalone phone/pose experiment
custom_botsort.yaml         # Original tracker settings
.streamlit/config.toml      # Streamlit theme and upload configuration
requirements.txt           # Python dependencies
packages.txt                # Cloud system dependencies
DEPLOYMENT.md                # Local and hosted setup
```

The standalone scripts are retained as research source material; they contain example local input paths and are not imported by the web application. Adapt those paths if running them separately. Pretrained downloads, sample footage, virtual environments and training montage images are intentionally excluded from the repository.

## Training and evaluation

The existing custom checkpoint, dataset metadata and aggregate training artifacts are retained for reproducibility. The dataset configuration records its Roboflow source and license. The retained training logs and plots document the original training run; they do not establish performance on new real-world footage.

## Next steps

- Improve diversity and annotation consistency of training data.
- Evaluate precision, recall, false positives and tracking stability on independent footage.
- Investigate temporal behaviour-based cues rather than drawing conclusions from appearance alone.
- Continue improving the interface and human review workflow.

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for Streamlit Community Cloud setup and limitations. Video inference is computationally intensive and public cloud processing occurs on the server, not on a visitor's device.
