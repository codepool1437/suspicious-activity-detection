import streamlit as st
import cv2
import tempfile
import os
import math
import numpy as np
from ultralytics import YOLO
from PIL import Image

from pathlib import Path
from html import escape

st.set_page_config(page_title="Suspicious Detection | Research workspace", layout="wide", page_icon="◈")
st.markdown("<style>" + Path(__file__).with_name("workspace.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

MODULES = {
    "1. Customer Tracking (BoT-SORT)": ("Person tracking", "YOLO12n · BoT-SORT", "Follow detections across frames with session-specific tracking IDs.", "TRACKING"),
    "2. Bag Detection": ("Bag detection", "YOLO12n · COCO", "Inspect detected backpacks, handbags and suitcases with bounding boxes and confidence scores.", "OBJECT DETECTION"),
    "3. Action: Pocketing (Cell Phone)": ("Phone pocketing", "YOLO11s · YOLO11n-Pose", "Experimental wrist, hip and phone proximity cues. These are heuristic observations, not proof of intent.", "EXPERIMENTAL"),
    "4. Hoodie Detection": ("Hoodie detection", "Custom YOLO weights", "Review predictions from the existing custom clothing detector. Clothing alone never indicates wrongdoing.", "CUSTOM MODEL"),
}

# Resolve paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOODIE_MODEL_PATH = os.path.join(BASE_DIR, "Model", "Hoodie-detection", "weights", "best.pt")
BOTSORT_YAML_PATH = os.path.join(BASE_DIR, "custom_botsort.yaml")

# Heuristic parameters
POCKET_DISTANCE_THRESHOLD = 50.0  
PHONE_DISTANCE_THRESHOLD = 80.0   
FRAMES_THRESHOLD = 10            

# Helper Functions
def calculate_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def get_box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def is_point_near_box(px, py, box, margin=20):
    x1, y1, x2, y2 = box
    return (x1 - margin <= px <= x2 + margin) and (y1 - margin <= py <= y2 + margin)


# ================================
# MODEL LOADING (Cached for speed)
# ================================
@st.cache_resource
def load_hoodie_model():
    if os.path.exists(HOODIE_MODEL_PATH):
        return YOLO(HOODIE_MODEL_PATH)
    return None

@st.cache_resource
def load_general_model():
    return YOLO("yolo12n.pt") # For Tracking / Bag

@st.cache_resource
def load_small_model():
    return YOLO("yolo11s.pt") # For Phones

@st.cache_resource
def load_pose_model():
    return YOLO("yolo11n-pose.pt") # For Actions


# Interface controls; module keys and confidence values are unchanged.
with st.sidebar:
    st.markdown('<div class="side-brand"><span class="brand-icon">◈</span><span>Suspicious Detection</span></div>', unsafe_allow_html=True)
    st.caption("COMPUTER VISION / RESEARCH")
    st.divider()
    st.markdown("#### Analysis module")
    app_mode = st.radio("Select AI module", list(MODULES), format_func=lambda item: MODULES[item][0], label_visibility="collapsed")
    conf_threshold = st.slider("Confidence threshold", 0.1, 1.0, 0.4)
    if app_mode == "3. Action: Pocketing (Cell Phone)":
        st.caption("Phone and pose module uses its existing fixed heuristic thresholds; this slider applies to the other modules.")
    else:
        st.caption("Minimum detection confidence for this module.")
    st.divider()
    st.markdown("#### Project scope")
    st.caption("Work in progress · Four independent modules. Models and detection logic are unchanged.")
    st.markdown("[Source on GitHub](https://github.com/codepool1437/suspicious-activity-detection)")

name, stack, details, category = MODULES[app_mode]
st.markdown("""
<div class="hero-shell">
  <div class="hero-copy">
    <div class="eyebrow"><span class="status-dot"></span> EXPERIMENTAL RESEARCH WORKSPACE</div>
    <h1>Suspicious<br><span>Detection.</span></h1>
    <p>Explore object detection, pose cues and multi-object tracking in uploaded video footage.</p>
  </div>
  <div class="hero-visual" aria-hidden="true">
    <div class="grid-lines"></div><div class="scanline"></div>
    <div class="target-box"><span class="target-dot"></span></div>
  </div>
</div>
""", unsafe_allow_html=True)
st.info("Research prototype • Clothing, bags, tracking IDs and pose cues do not establish suspicious intent or criminal activity. Use authorized test footage only.")
analysis_tab, review_tab = st.tabs(["Analyze footage", "Review saved output"])
with analysis_tab:
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.markdown("### Source footage")
        uploaded_file = st.file_uploader("Choose a video", type=['mp4', 'avi', 'mov', 'mkv'], help="Use a short authorized clip for a faster CPU demo.")
        if uploaded_file is not None:
            st.caption(f"Selected: {uploaded_file.name} · {uploaded_file.size / (1024*1024):.1f} MB")
        start = st.button("Start analysis", type="primary", disabled=uploaded_file is None, use_container_width=True)
    with right:
        st.markdown(f'<div class="module-card"><span class="module-tag">{escape(category)}</span><h3>{escape(name)}</h3><p>{escape(details)}</p><span class="stack">{escape(stack)}</span></div>', unsafe_allow_html=True)
        st.caption("The first run may download model weights. Processing time depends on clip length and available hardware.")
    st.divider()
    st.markdown("### Analysis output")
    if start:
        # Model loaders below are unchanged; defer initialization until Start analysis
        # so the UI can open and saved clips can be reviewed without loading weights.
        st.session_state.pop("result_video", None)
        cap = out = None
        tfile_path = out_path = None
        try:
            with st.spinner("Initializing the selected model…"):
                if app_mode == "1. Customer Tracking (BoT-SORT)":
                    model = load_general_model()
                elif app_mode == "2. Bag Detection":
                    bag_model = load_general_model()
                elif app_mode == "3. Action: Pocketing (Cell Phone)":
                    obj_model = load_small_model()
                    pose_model = load_pose_model()
                elif app_mode == "4. Hoodie Detection":
                    model = load_hoodie_model()
                    if not model:
                        raise FileNotFoundError("Custom hoodie weights are missing from Model/Hoodie-detection/weights/best.pt")
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix.lower()) as tfile:
                tfile.write(uploaded_file.getvalue())
                tfile_path = tfile.name
            cap = cv2.VideoCapture(tfile_path)
            if not cap.isOpened():
                raise ValueError("Could not decode this clip. Try a short MP4 file.")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            if fps == 0: fps = 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if width <= 0 or height <= 0:
                raise ValueError("Invalid video dimensions.")
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as destination:
                out_path = destination.name
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not out.isOpened():
                raise RuntimeError("The video output encoder could not initialize.")
            st.caption(f"Processing {name} · {width} × {height} · {fps} FPS" + (f" · {total_frames} frames" if total_frames > 0 else ""))
            progress_bar = st.progress(0)
            stframe = st.empty()
            frame_count = 0
            colors = np.random.randint(0, 255, size=(1000, 3), dtype="int")
            hand_in_bag_state = {}
            pocketing_state = {}
            has_phone_history = {}
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break

                annotated_frame = frame.copy()

                # MODULE 1: CUSTOMER TRACKING
                if app_mode == "1. Customer Tracking (BoT-SORT)":
                    track_args = {"source": frame, "persist": True, "classes": [0], "conf": conf_threshold, "verbose": False}
                    if os.path.exists(BOTSORT_YAML_PATH): 
                        track_args["tracker"] = BOTSORT_YAML_PATH

                    results = model.track(**track_args)
                    if results[0].boxes and results[0].boxes.id is not None:
                        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                        ids = results[0].boxes.id.cpu().numpy().astype(int)
                        for box, track_id in zip(boxes, ids):
                            x1, y1, x2, y2 = box
                            color = [int(c) for c in colors[track_id % len(colors)]]
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                            cv2.rectangle(annotated_frame, (x1, y1 - 22), (x1 + 60, y1), color, -1)
                            cv2.putText(annotated_frame, f"ID:{track_id}", (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # MODULE 2: BAG DETECTION
                elif app_mode == "2. Bag Detection":
                    bag_results = bag_model(frame, classes=[24, 26, 28], conf=conf_threshold, verbose=False)
                    if bag_results[0].boxes:
                        for box in bag_results[0].boxes:
                            cls_name = bag_model.names[int(box.cls[0])]
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
                            cv2.putText(annotated_frame, f"{cls_name.capitalize()} {box.conf[0].item():.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

                # MODULE 3: POCKETING
                elif app_mode == "3. Action: Pocketing (Cell Phone)":
                    obj_results = obj_model(frame, classes=[67], conf=0.15, verbose=False)
                    phone_centers = []
                    if obj_results[0].boxes:
                        for box in obj_results[0].boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            center = get_box_center((x1, y1, x2, y2))
                            phone_centers.append(center)
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                            cv2.putText(annotated_frame, f"Phone {box.conf[0].item():.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                    pose_results = pose_model.track(frame, persist=True, verbose=False)
                    if pose_results[0].boxes is not None and pose_results[0].boxes.id is not None and pose_results[0].keypoints is not None:
                        boxes = pose_results[0].boxes.xyxy.cpu().numpy()
                        ids = pose_results[0].boxes.id.cpu().numpy().astype(int)
                        keypoints = pose_results[0].keypoints.xy.cpu().numpy()
                        confs = pose_results[0].keypoints.conf.cpu().numpy()

                        for box, track_id, kpts, conf in zip(boxes, ids, keypoints, confs):
                            x1, y1, x2, y2 = map(int, box)
                            left_wrist, right_wrist = kpts[9], kpts[10]
                            left_hip, right_hip = kpts[11], kpts[12]
                            lw_conf, rw_conf = conf[9], conf[10]
                            lh_conf, rh_conf = conf[11], conf[12]

                            is_holding_phone = False
                            for p_center in phone_centers:
                                if lw_conf > 0.5 and calculate_distance(left_wrist, p_center) < PHONE_DISTANCE_THRESHOLD: is_holding_phone = True
                                if rw_conf > 0.5 and calculate_distance(right_wrist, p_center) < PHONE_DISTANCE_THRESHOLD: is_holding_phone = True

                            if is_holding_phone:
                                has_phone_history[track_id] = 60 
                            elif has_phone_history.get(track_id, 0) > 0:
                                has_phone_history[track_id] -= 1

                            min_dist = float('inf')
                            if lw_conf > 0.5 and lh_conf > 0.5: min_dist = min(min_dist, calculate_distance(left_wrist, left_hip))
                            if rw_conf > 0.5 and rh_conf > 0.5: min_dist = min(min_dist, calculate_distance(right_wrist, right_hip))

                            if min_dist < POCKET_DISTANCE_THRESHOLD and has_phone_history.get(track_id, 0) > 0:
                                pocketing_state[track_id] = pocketing_state.get(track_id, 0) + 1
                            elif min_dist >= POCKET_DISTANCE_THRESHOLD:
                                pocketing_state[track_id] = 0

                            is_pocketing = pocketing_state.get(track_id, 0) >= FRAMES_THRESHOLD
                            color = (0, 0, 255) if is_pocketing else (0, 255, 0)

                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                            if is_pocketing:
                                cv2.putText(annotated_frame, f"ID:{track_id} PHONE POCKETED!", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 3)
                            elif has_phone_history.get(track_id, 0) > 0:
                                cv2.putText(annotated_frame, f"ID:{track_id} (Holding Phone)", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                            else:
                                cv2.putText(annotated_frame, f"ID:{track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # MODULE 4: HOODIE DETECTION
                elif app_mode == "4. Hoodie Detection":
                    results = model.predict(frame, conf=conf_threshold, verbose=False)
                    for box in results[0].boxes:
                        class_id = int(box.cls[0])
                        display_text = "Hoodie" if class_id == 1 else "Normal"
                        color = (0, 0, 255) if class_id == 1 else (255, 0, 0)
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        cv2.rectangle(annotated_frame, (x1, y1 - 22), (x1 + max(80, len(display_text)*12), y1), color, -1)
                        cv2.putText(annotated_frame, f"{display_text} {box.conf[0]:.2f}", (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                out.write(annotated_frame)
                stframe.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)

                frame_count += 1
                if total_frames > 0: progress_bar.progress(min(frame_count / total_frames, 1.0))

            cap.release()
            out.release()
            if frame_count == 0:
                raise ValueError("No frames could be decoded from this clip.")
            progress_bar.progress(1.0)
            with open(out_path, "rb") as result:
                st.session_state["result_video"] = {"bytes": result.read(), "filename": f"{app_mode.split('.')[0]}_output.mp4", "module": name, "frames": frame_count}
        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}")
        finally:
            if cap is not None: cap.release()
            if out is not None: out.release()
            for path in (tfile_path, out_path):
                if path:
                    try: os.unlink(path)
                    except OSError: pass
    if st.session_state.get("result_video"):
        result = st.session_state["result_video"]
        st.success(f"Analysis complete · {result['module']} · {result['frames']} frames processed.")
        st.download_button("Download processed video", result["bytes"], file_name=result["filename"], mime="video/mp4", use_container_width=True)
        st.caption("The original OpenCV encoder produces MP4V. Download and play in a compatible player; browsers may not support this codec.")
        if st.button("Clear result", use_container_width=False):
            st.session_state.pop("result_video", None)
            st.rerun()
    elif not start:
        st.markdown('<div class="empty-state"><span class="empty-icon">◎</span><h3>Ready for analysis</h3><p>Choose a module and upload a clip to see annotated frames and processing progress here.</p></div>', unsafe_allow_html=True)

with review_tab:
    st.markdown("### Previously processed footage")
    st.write("Play an existing output file without running inference again. This is a review mode, not a new analysis.")
    reviewed = st.file_uploader("Choose a processed clip", type=["mp4", "webm"], key="review_video", help="For browser playback, use MP4/H.264 or WebM.")
    if reviewed is not None:
        st.caption(f"Previously processed clip · {reviewed.name}")
        st.video(reviewed)
        st.caption("If playback fails, the source codec may be unsupported by your browser. Use MP4/H.264 or WebM.")
    else:
        st.markdown('<div class="empty-state"><span class="empty-icon">▷</span><h3>Review a recorded result</h3><p>Select one of your existing output videos to demonstrate a module without waiting for processing.</p></div>', unsafe_allow_html=True)

st.divider()
st.caption("Suspicious Detection · Experimental computer vision · Human review required")
