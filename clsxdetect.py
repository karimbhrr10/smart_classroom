import os
import cv2
import time
import pandas as pd
from ultralytics import YOLO

# -------------------------
# Paths & Config
# -------------------------
DETECTION_MODEL_PATH = r"C:\Users\21653\Desktop\bigeek\training_results_yolov11_continue\yolov11m_finetune\weights\best.pt"
CLASSIFICATION_MODEL_PATH = r"C:\Users\21653\Desktop\bigeek\emotion dataset\emotion_classification_yolov11m\weights\best.pt"
INPUT_PATH = r"C:\Users\21653\Desktop\bigeek\Dataset\test1.mp4" # video path

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
EXCEL_PATH = os.path.join(OUTPUT_DIR, "students_timeline.xlsx")
VIDEO_OUT_PATH = os.path.join(OUTPUT_DIR, "result_video.mp4")

CLASS_IMG_SIZE = 224
IOU_THRESH = 0.5
LOG_STEP_SEC = 2.0  # columns at 2s, 4s, 6s, ...

# -------------------------
# Load models
# -------------------------
detection_model = YOLO(DETECTION_MODEL_PATH)
classification_model = YOLO(CLASSIFICATION_MODEL_PATH)

# -------------------------
# Tracking state (IDs 0..N-1)
# -------------------------
next_id = 0
student_tracks = {}  # sid -> bbox (x1,y1,x2,y2)

def iou(box1, box2):
    x1, y1, x2, y2 = box1
    X1, Y1, X2, Y2 = box2
    xi1, yi1 = max(x1, X1), max(y1, Y1)
    xi2, yi2 = min(x2, X2), min(y2, Y2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = max(0, x2 - x1) * max(0, y2 - y1)
    a2 = max(0, X2 - X1) * max(0, Y2 - Y1)
    denom = a1 + a2 - inter
    return inter / denom if denom > 0 else 0.0

def assign_id(bbox):
    global next_id
    # Best IoU match with existing tracks
    best_sid, best_iou = None, 0.0
    for sid, prev_box in student_tracks.items():
        v = iou(bbox, prev_box)
        if v > best_iou:
            best_sid, best_iou = sid, v
    if best_iou >= IOU_THRESH:
        student_tracks[best_sid] = bbox
        return best_sid
    # New ID
    sid = next_id
    next_id += 1
    student_tracks[sid] = bbox
    return sid

def classify_student(crop):
    resized = cv2.resize(crop, (CLASS_IMG_SIZE, CLASS_IMG_SIZE))
    res = classification_model.predict(resized, imgsz=CLASS_IMG_SIZE, verbose=False)
    cid = int(res[0].probs.top1)
    name = res[0].names[cid]
    # normalize label text
    label = "attentive" if name.strip().lower() == "attentive" else "not attentive"
    conf = float(res[0].probs.top1conf)
    return label, conf

# -------------------------
# Excel timeline structure
#   ID | 2s | 4s | 6s | ...
# -------------------------
id_list = []             # ordered list of IDs (row order)
id_to_row = {}           # sid -> row index in id_list
time_col_order = []      # ["2s", "4s", "6s", ...] (column order)
timeline_cols = {}       # col_name -> list aligned with id_list length

def _add_id_to_table(sid):
    """Ensure a new ID gets a row and all existing columns get empty cells."""
    if sid in id_to_row:
        return
    id_to_row[sid] = len(id_list)
    id_list.append(sid)
    # extend each existing time column with empty cell for the new row
    for col in time_col_order:
        timeline_cols[col].append("")

def log_timeline(col_name, status_by_id):
    """Create/extend a time column and place each student's status (or empty)."""
    # Add any new IDs that appeared exactly at logging time
    for sid in status_by_id.keys():
        _add_id_to_table(sid)

    if col_name not in timeline_cols:
        time_col_order.append(col_name)
        timeline_cols[col_name] = [""] * len(id_list)

    # Fill statuses for IDs we saw; leave others empty
    for sid, status in status_by_id.items():
        row = id_to_row[sid]
        timeline_cols[col_name][row] = status

    # Save Excel
    df = pd.DataFrame({"ID": id_list})
    for col in time_col_order:
        df[col] = timeline_cols[col]
    # Use openpyxl engine to write xlsx
    df.to_excel(EXCEL_PATH, index=False, engine="openpyxl")

# -------------------------
# Video I/O
# -------------------------
cap = cv2.VideoCapture(INPUT_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {INPUT_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps is None or fps <= 0:
    fps = 20.0  # fallback
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(VIDEO_OUT_PATH, fourcc, fps, (width, height))

frame_idx = 0
next_log_time = LOG_STEP_SEC  # 2.0, 4.0, 6.0, ...

start_time = time.time()  # wall-clock (not used for timeline)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1
    t_sec = frame_idx / fps  # timeline time in seconds from video start

    # --- Detect + classify this frame ---
    results = detection_model.predict(frame, verbose=False)
    current_status = {}  # sid -> "attentive"/"not attentive"

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = r.names[cls].lower()
            if name != "student":  # adjust to your class name
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Clamp safely
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w - 1)); y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1)); y2 = max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            sid = assign_id((x1, y1, x2, y2))
            _add_id_to_table(sid)  # ensure row exists

            crop = frame[y1:y2, x1:x2]
            label, conf = classify_student(crop)
            current_status[sid] = label

            # Draw
            color = (0, 255, 0) if label == "attentive" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID {sid}: {label} ({conf:.2f})",
                        (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # --- Log at 2s, 4s, 6s, ... ---
    if t_sec + 1e-6 >= next_log_time:
        col = f"{int(next_log_time)}s"
        log_timeline(col, current_status)  # statuses for this moment
        next_log_time += LOG_STEP_SEC

    # --- Write frame to output video ---
    writer.write(frame)

    # Optional live view
    cv2.imshow("Result", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print(f"Saved video to: {VIDEO_OUT_PATH}")
print(f"Saved Excel to: {EXCEL_PATH}")
