import os
import glob
import threading
import uuid
import warnings
import logging
import cv2
import torch
import yt_dlp
from flask import Flask, request, jsonify, render_template, send_from_directory

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# ── GroundingDINO import (works with transformers 4.40+) ───────
from groundingdino.util.inference import load_model, load_image, predict

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
FRAMES_FOLDER = "frames"
OUTPUT_FOLDER = "static/processed"

for folder in [UPLOAD_FOLDER, FRAMES_FOLDER, OUTPUT_FOLDER]:
    os.makedirs(folder, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── Load GroundingDINO ──────────────────────────────────────────
print("Loading GroundingDINO...")
gdino_model = load_model(
    "weights/GroundingDINO_SwinT_OGC.py",
    "weights/groundingdino_swint_ogc.pth",
    device=DEVICE
)
print("✅ GroundingDINO loaded!")

# ── Object label → prompt mapping ──────────────────────────────
OBJECT_PROMPTS = {
    "face":          "face",
    "person":        "person",
    "license_plate": "license plate",
    "document":      "document",
    "mobile_phone":  "mobile phone",
    "number_plate":  "number plate",
    "car":           "car",
    "id_card":       "id card",
}

DISPLAY_NAMES = {
    "face":          "😶 Face",
    "person":        "🧍 Person",
    "license_plate": "🚗 License Plate",
    "document":      "📄 Document",
    "mobile_phone":  "📱 Mobile Phone",
    "number_plate":  "🔢 Number Plate",
    "car":           "🚙 Car",
    "id_card":       "🪪 ID Card",
}

# ── Global progress store ───────────────────────────────────────
progress_store = {}


def blur_region(frame, x1, y1, x2, y2, strength=51):
    """Apply Gaussian blur to a bounding-box region."""
    h, w, _ = frame.shape
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame
    ksize = strength if strength % 2 == 1 else strength + 1
    roi = cv2.GaussianBlur(roi, (ksize, ksize), 30)
    frame[y1:y2, x1:x2] = roi
    return frame


def process_video(job_id, video_path, selected_objects):
    """Main processing pipeline: extract frames → detect → blur → reassemble."""
    progress_store[job_id] = {"status": "Extracting frames", "percent": 0, "output": None}

    frames_dir = os.path.join(FRAMES_FOLDER, job_id)
    os.makedirs(frames_dir, exist_ok=True)

    # ── Build combined GroundingDINO prompt ─────────────────────
    prompts = [OBJECT_PROMPTS[o] for o in selected_objects if o in OBJECT_PROMPTS]
    if not prompts:
        progress_store[job_id] = {"status": "Error: no valid objects selected", "percent": 0, "output": None}
        return
    TEXT_PROMPT = " . ".join(prompts)
    BOX_THRESHOLD = 0.35
    TEXT_THRESHOLD = 0.25

    # ── Extract frames ──────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_paths = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        fp = os.path.join(frames_dir, f"frame_{idx:05d}.jpg")
        cv2.imwrite(fp, frame)
        frame_paths.append(fp)
    cap.release()

    total = len(frame_paths)
    progress_store[job_id]["status"] = f"Processing {total} frames"

    # ── Output writer ───────────────────────────────────────────
    output_filename = f"{job_id}_output.mp4"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # ── Per-frame detection & blur ──────────────────────────────
    for i, image_path in enumerate(frame_paths):
        frame = cv2.imread(image_path)
        if frame is None:
            continue

        try:
            image_source, image_tensor = load_image(image_path)
            boxes, logits, phrases = predict(
                model=gdino_model,
                image=image_tensor,
                caption=TEXT_PROMPT,
                box_threshold=BOX_THRESHOLD,
                text_threshold=TEXT_THRESHOLD,
                device=DEVICE,
            )

            for box in boxes:
                xc, yc, bw, bh = box
                x1 = (xc - bw / 2) * width
                y1 = (yc - bh / 2) * height
                x2 = (xc + bw / 2) * width
                y2 = (yc + bh / 2) * height
                frame = blur_region(frame, x1, y1, x2, y2)

        except Exception as e:
            print(f"⚠️  Frame {i+1} error: {e}")

        out.write(frame)

        percent = int(((i + 1) / total) * 95)
        progress_store[job_id]["percent"] = percent
        progress_store[job_id]["status"] = f"Blurring frame {i+1}/{total}"

    out.release()

    # ── Clean up frames ─────────────────────────────────────────
    for fp in frame_paths:
        os.remove(fp)
    os.rmdir(frames_dir)

    progress_store[job_id] = {
        "status": "Done",
        "percent": 100,
        "output": output_filename,
    }
    print(f"✅ Job {job_id} complete → {output_path}")


# ─────────────────────────────── Routes ────────────────────────

@app.route("/")
def index():
    objects = [{"key": k, "label": v} for k, v in DISPLAY_NAMES.items()]
    return render_template("index.html", objects=objects)


@app.route("/process", methods=["POST"])
def process():
    selected_objects = request.form.getlist("objects")
    if not selected_objects:
        return jsonify({"error": "No objects selected"}), 400

    job_id = str(uuid.uuid4())[:8]
    video_path = None

    # ── Handle file upload ──────────────────────────────────────
    if "video" in request.files and request.files["video"].filename:
        f = request.files["video"]
        video_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_{f.filename}")
        f.save(video_path)

    # ── Handle YouTube / URL download ──────────────────────────
    elif request.form.get("url"):
        url = request.form["url"].strip()
        video_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_video.mp4")
        progress_store[job_id] = {"status": "Downloading video…", "percent": 0, "output": None}
        try:
            ydl_opts = {
                "outtmpl": video_path,
                "format": "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "quiet": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as e:
            return jsonify({"error": f"Download failed: {e}"}), 400
    else:
        return jsonify({"error": "No video or URL provided"}), 400

    # ── Launch background thread ────────────────────────────────
    t = threading.Thread(target=process_video, args=(job_id, video_path, selected_objects))
    t.daemon = True
    t.start()

    return jsonify({"job_id": job_id})


@app.route("/result")
def result():
    return render_template("result.html")


@app.route("/progress/<job_id>")
def progress(job_id):
    data = progress_store.get(job_id, {"status": "Not found", "percent": 0, "output": None})
    return jsonify(data)


@app.route("/static/processed/<filename>")
def serve_video(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)