from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse, Response
from ultralytics import YOLO
import numpy as np
import cv2
import torch
import base64

app = FastAPI()

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

model = YOLO("best.pt")
model.to(DEVICE)

if torch.cuda.is_available():
    print("Using GPU:", torch.cuda.get_device_name(0))
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    model(dummy, verbose=False)
    torch.cuda.synchronize()
    print("GPU warm-up done")
    print("GPU Memory Allocated:", torch.cuda.memory_allocated())
else:
    print("Using CPU")

# ── Drawing config ────────────────────────────────────────────────────────────
CLASS_STYLE = {
    0: {"label": "Car",     "color": (0, 212, 255)},   
    1: {"label": "Minivan", "color": (245, 166,  35)}, 
}

def draw_boxes(frame: np.ndarray, boxes) -> np.ndarray:
    """Draw bounding boxes with label + confidence on frame."""
    for box in boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])

        style = CLASS_STYLE.get(cls)
        if style is None:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = style["color"]
        label = f"{style['label']}  {conf:.0%}"

        # ── Box ──
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Label background ──
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness  = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pad = 4
        cv2.rectangle(
            frame,
            (x1, y1 - th - pad * 2 - baseline),
            (x1 + tw + pad * 2, y1),
            color,
            cv2.FILLED,
        )

        # ── Label text ──
        cv2.putText(
            frame, label,
            (x1 + pad, y1 - pad - baseline),
            font, font_scale,
            (15, 20, 30), 
            thickness, cv2.LINE_AA,
        )

    return frame


@app.get("/")
def home():
    return {"status": "running", "device": DEVICE}


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.3, ge=0.0, le=1.0),
):
    print("\n========================")
    print(f"DETECT CALLED  conf={conf}")
    print("========================")

    contents = await file.read()
    nparr    = np.frombuffer(contents, np.uint8)
    frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        print("❌ Failed to decode image")
        return JSONResponse({"cars": 0, "minivans": 0, "annotated": None})

    print("Frame shape:", frame.shape)

    results = model(frame, conf=conf, imgsz=640, verbose=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        print("GPU Memory:", torch.cuda.memory_allocated())

    print("YOLO speed:", results[0].speed)

    boxes    = results[0].boxes
    cars     = 0
    minivans = 0

    for box in boxes:
        cls = int(box.cls[0])
        if cls == 0:
            cars += 1
        elif cls == 1:
            minivans += 1

    # Draw boxes on a copy so the original is untouched
    annotated = draw_boxes(frame.copy(), boxes)

    _, buffer      = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    annotated_b64  = base64.b64encode(buffer).decode("utf-8")

    print(f"Cars: {cars}, Minivans: {minivans}")
    return JSONResponse({
        "cars":      cars,
        "minivans":  minivans,
        "annotated": annotated_b64, 
    })