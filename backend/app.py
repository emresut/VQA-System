import os
import sys
import uuid
import hashlib
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS

# Türkçe yorum: backend klasöründen bir üst dizine çıkıp ana proje dosyalarını import edebilmek için
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from test_video_nlu import answer_question

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = PROJECT_ROOT / "vqa_model.pth"


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "success": True,
        "message": "Backend is running."
    })


@app.route("/api/analyze-video", methods=["POST"])
def analyze_video():
    try:
        question = request.form.get("question", "").strip()

        if not question:
            return jsonify({
                "success": False,
                "error": "Question is required."
            }), 400

        video_file = request.files.get("video")
        sample_video = request.form.get("sample_video")

        video_path = None

        # 1) Kullanıcı dosya yüklediyse
        if video_file and video_file.filename != "":
            file_ext = Path(video_file.filename).suffix.lower()
            file_hash = get_file_hash(video_file)

            saved_video_path = UPLOAD_DIR / f"{file_hash}{file_ext}"

            if not saved_video_path.exists():
                video_file.save(saved_video_path)

            video_path = saved_video_path

        # 2) Kullanıcı sample video seçtiyse
        elif sample_video:

            sample_path = PROJECT_ROOT / "frontend" / "public" / "sample_videos" / sample_video

            if not sample_path.exists():
                return jsonify({
                    "success": False,
                    "error": "Sample video bulunamadı."
                }), 404

            video_path = sample_path

        # 3) İkisi de yoksa hata
        else:
            return jsonify({
                "success": False,
                "error": "Video file or sample video is required."
            }), 400

        answer = answer_question(
            video_path=str(video_path),
            model_path=str(MODEL_PATH),
            question=question,
            num_frames=32,
            threshold_presence=0.3,
            threshold_time=0.3,
            debug_nlu=False
        )

        return jsonify({
            "success": True,
            "answer": answer
        })
    

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
    
def get_file_hash(file_storage):
    hasher = hashlib.sha256()

    file_storage.stream.seek(0)

    while True:
        chunk = file_storage.stream.read(8192)
        if not chunk:
            break
        hasher.update(chunk)

    file_storage.stream.seek(0)

    return hasher.hexdigest()


if __name__ == "__main__":
    app.run(debug=True, port=5000)