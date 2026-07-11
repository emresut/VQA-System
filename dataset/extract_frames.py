import cv2
import os
import numpy as np
import json

VIDEO_DIR = "test_dataset/videos"
FRAME_DIR = "test_dataset/frames"
NUM_FRAMES = 32

def extract_frames(video_path, output_dir, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count in frame_indices:
            frame_resized = cv2.resize(frame, (224, 224))
            frame_name = f"{count:03d}.jpg"
            cv2.imwrite(os.path.join(output_dir, frame_name), frame_resized)
        count += 1
    cap.release()

def main():
    with open("test_dataset/test_metadata.json", "r") as f:
        data = json.load(f)
    for item in data:
        filename = item["filename"]
        video_path = os.path.join(VIDEO_DIR, filename)
        video_name = os.path.splitext(filename)[0]
        output_dir = os.path.join(FRAME_DIR, video_name)
        os.makedirs(output_dir, exist_ok=True)
        extract_frames(video_path, output_dir)
        print(f"Extracted frames from {filename}")

if __name__ == "__main__":
    main()