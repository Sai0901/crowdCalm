from flask import Flask, request, Response, render_template, jsonify
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from collections import deque
from ultralytics import YOLO
from matplotlib.colors import LinearSegmentedColormap
import time as time_module
import threading
import os
from dotenv import load_dotenv
import requests
import cv2


load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

app = Flask(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLO_PATH = os.path.join(PROJECT_ROOT, "weights", "yolov8m_crowdhuman.pt")
ANOMALY_PATH = os.path.join(PROJECT_ROOT, "weights", "cnn_lstm_resnet18.pth")
SEQUENCE_LEN = 16
ANOMALY_EVERY = 8
ALERT_COOLDOWN = 20

yolo_model = YOLO(YOLO_PATH)

class CNNLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers, dropout):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=num_layers,
                             batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))
    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        features = self.cnn(x).view(B, T, 512)
        lstm_out, _ = self.lstm(features)
        return self.classifier(lstm_out[:, -1, :]).squeeze(1)

anomaly_model = CNNLSTM(256, 2, 0.6).to(DEVICE)
anomaly_model.load_state_dict(torch.load(ANOMALY_PATH, map_location=DEVICE))
anomaly_model.eval()

anomaly_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

traffic_cmap = LinearSegmentedColormap.from_list('traffic', ['green', 'yellow', 'red'])

# ── Shared application state ─────────────────────────────────────────────────
uploaded_video_path = {"path": None, "show_boxes": True, "show_heatmap": True}
video_control = {"paused": False}
stats_history = deque(maxlen=30)
current_stats = {"count": 0, "density": "Low", "anomaly": "warming up", "risk": "Low"}


def get_density_level(count):
    if count < 5: return "Low"
    elif count < 10: return "Medium"
    else: return "High"

_LEVELS = {"Low": 1, "Medium": 2, "High": 3}
_LABELS = {1: "Low", 2: "Medium", 3: "High"}

def compute_risk(density_label, anomaly_status):
    score = _LEVELS[density_label]
    if anomaly_status == "Anomalous":
        score = min(3, score + 1)
    return _LABELS[score]

_last_alert = 0

def trigger_alert(count, density, risk, anomaly_status):
    global _last_alert
    now = time_module.time()
    if now - _last_alert < ALERT_COOLDOWN:
        return
    _last_alert = now
    def send():
        if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
            return
        msg = (
            "🚨🚨🚨 <b>HIGH RISK ALERT</b> 🚨🚨🚨\n"
            "<b>CrowdWatch Monitoring System</b>\n\n"
            f"⚠️ <b>Risk Level:</b> {risk.upper()}\n"
            f"👥 <b>People Detected:</b> {count}\n"
            f"📊 <b>Density:</b> {density}\n"
            f"🏃 <b>Behaviour:</b> {anomaly_status}\n\n"
            "🔴 Immediate attention required."
    )
        try:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
                timeout=5
            )
        except Exception as e:
            print("Telegram failed:", e)
    threading.Thread(target=send, daemon=True).start()

def generate_gaussian(shape, center, sigma):
    H, W = shape
    x0, y0 = center
    Y, X = np.ogrid[:H, :W]
    return np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma ** 2))

def generate_heatmap(img_rgb, boxes):
    H, W = img_rgb.shape[:2]
    density_map = np.zeros((H, W), dtype=np.float32)
    if boxes is not None and len(boxes) > 0:
        for box in boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            cx = int((x1 + x2) / 2)
            cy = int(y1 + bh * 0.25)
            sigma = max(0.2 * max(bw, bh), H * 0.01)
            density_map += generate_gaussian((H, W), (cx, cy), sigma)
    if density_map.max() > 0:
        density_map = density_map / density_map.max()
    heatmap_colored = (traffic_cmap(density_map)[:, :, :3] * 255).astype(np.uint8)
    mask = density_map > 0.05
    alpha = (density_map ** 0.6) * 0.75
    blended = img_rgb.copy().astype(np.float32)
    for c in range(3):
        blended[:, :, c] = np.where(mask, img_rgb[:, :, c] * (1 - alpha) + heatmap_colored[:, :, c] * alpha, img_rgb[:, :, c])
    return np.clip(blended, 0, 255).astype(np.uint8)

def draw_boxes(img_rgb, boxes):
    out = img_rgb.copy()
    if boxes is not None and len(boxes) > 0:
        for box in boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return out

def predict_anomaly(buffer):
    clip = torch.stack(list(buffer)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.sigmoid(anomaly_model(clip)).item()
    return ("Anomalous" if prob >= 0.5 else "Normal"), prob


def process_stream(cap, show_boxes=True, show_heatmap=True, control=None):
    anomaly_buffer = deque(maxlen=SEQUENCE_LEN)
    anomaly_status, anomaly_prob = "warming up", 0.0
    frame_num = 0

    try:
        while True:
            if control and control.get("paused"):
                time_module.sleep(0.2)
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_num += 1

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = yolo_model(frame, conf=0.5, verbose=False)[0]
            boxes = results.boxes
            count = len(boxes) if boxes is not None else 0
            density = get_density_level(count)

            display = frame_rgb.copy()
            if show_heatmap:
                display = generate_heatmap(display, boxes)
            if show_boxes:
                display = draw_boxes(display, boxes)

            anomaly_buffer.append(anomaly_transform(Image.fromarray(frame_rgb)))
            if len(anomaly_buffer) == SEQUENCE_LEN and frame_num % ANOMALY_EVERY == 0:
                anomaly_status, anomaly_prob = predict_anomaly(anomaly_buffer)

            risk = compute_risk(density, anomaly_status)
            if risk == "High":
                trigger_alert(count, density, risk, anomaly_status)

            current_stats.update({"count": count, "density": density, "anomaly": anomaly_status, "risk": risk})
            stats_history.append({"time": time_module.strftime("%H:%M:%S"), "count": count, "risk": risk})

            cv2.putText(display, f"Count:{count} Density:{density} Behaviour:{anomaly_status}({anomaly_prob:.2f}) Risk:{risk}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            out_bgr = cv2.cvtColor(display, cv2.COLOR_RGB2BGR)
            _, buffer = cv2.imencode(".jpg", out_bgr)

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        cap.release()
        current_stats.update({"count": 0, "density": "Low", "anomaly": "idle", "risk": "Low"})


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/stats")
def api_stats():
    return jsonify({
        "current": current_stats,
        "history": list(stats_history)
    })

@app.route("/video_control/<action>", methods=["POST"])
def video_control_route(action):
    if action == "pause":
        video_control["paused"] = True
    elif action == "resume":
        video_control["paused"] = False
    return jsonify({"ok": True, "paused": video_control["paused"]})

@app.route("/upload_image", methods=["POST"])
def upload_image():
    try:
        file = request.files.get("image")
    except Exception:
        file = None

    if not file or file.filename == "":
        return "<p style='color:#f85149;'>No image file selected. Please choose a file first.</p>", 400

    file_bytes = np.frombuffer(file.read(), np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return "<p style='color:#f85149;'>The selected file is not a valid image.</p>", 400

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    results = yolo_model(img_bgr, conf=0.5, verbose=False)[0]
    boxes = results.boxes
    count = len(boxes) if boxes is not None else 0
    density = get_density_level(count)

    risk = compute_risk(density, "Not assessed (image)")
    current_stats.update({"count": count, "density": density,
                          "anomaly": "Not assessed (image)", "risk": risk})
    stats_history.append({"time": time_module.strftime("%H:%M:%S"), "count": count, "risk": risk})

    boxed = draw_boxes(img_rgb, boxes)
    heatmap = generate_heatmap(boxed, boxes)
    cv2.putText(heatmap, f"Count:{count} Density:{density}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    out_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".jpg", out_bgr)
    return Response(buf.tobytes(), mimetype="image/jpeg")

@app.route("/upload_video", methods=["POST"])
def upload_video():
    file = request.files.get("video")
    if not file or file.filename == "":
        return "<p style='color:#f85149;'>No video file selected. Please choose a file first.</p>", 400

    os.makedirs("uploads", exist_ok=True)
    save_path = os.path.join("uploads", file.filename)
    file.save(save_path)

    uploaded_video_path["path"] = save_path
    uploaded_video_path["show_boxes"] = "show_boxes" in request.form
    uploaded_video_path["show_heatmap"] = "show_heatmap" in request.form
    video_control["paused"] = False

    return '''
        <h3>Video uploaded.</h3>
        <div>
            <button onclick="pauseVideo()">Pause</button>
            <button onclick="resumeVideo()">Resume</button>
            <button onclick="stopVideo()">Stop Analysing</button>
        </div>
        <img id="videoFeed" src="/video_feed_file" width="720">
    '''

@app.route("/video_feed")
def video_feed():
    cap = cv2.VideoCapture(0)
    return Response(process_stream(cap), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/video_feed_file")
def video_feed_file():
    cap = cv2.VideoCapture(uploaded_video_path["path"])
    return Response(
        process_stream(cap, uploaded_video_path["show_boxes"], uploaded_video_path["show_heatmap"], control=video_control),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, threaded=True)
