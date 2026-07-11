import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset_loader import DroneDataset
from temporal_attention_model import TemporalAttentionModel
from evaluate import evaluate_all

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 20 # last time it saved the best in 8th epoch
BATCH_SIZE = 2
LR = 1e-4
NUM_FRAMES = 32

TRAIN_METADATA_PATH = "dataset/train_dataset/train_metadata.json"
VAL_METADATA_PATH = "dataset/validation_dataset/val_metadata.json"
TEST_METADATA_PATH = "dataset/test_dataset/test_metadata.json"

TRAIN_FRAMES_DIR = "dataset/train_dataset/frames"
VAL_FRAMES_DIR = "dataset/validation_dataset/frames"
TEST_FRAMES_DIR = "dataset/test_dataset/frames"

MODEL_OUT = "vqa_model.pth"

THRESHOLD_PRED = 0.5
THRESHOLD_TRUE = 0.5


def train():
    train_dataset = DroneDataset(
        metadata_path=TRAIN_METADATA_PATH,
        frame_dir=TRAIN_FRAMES_DIR,
        num_frames=NUM_FRAMES,
        is_train=True
    )

    val_dataset = DroneDataset(
        metadata_path=VAL_METADATA_PATH,
        frame_dir=VAL_FRAMES_DIR,
        num_frames=NUM_FRAMES,
        is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = TemporalAttentionModel(num_classes=4).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for frames, labels in train_loader:
            frames, labels = frames.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(frames)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for frames, labels in val_loader:
                frames, labels = frames.to(DEVICE), labels.to(DEVICE)
                logits = model(frames)
                loss = criterion(logits, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / max(len(val_loader), 1)

        metrics = evaluate_all(
        model,
        val_loader,
        threshold_pred=THRESHOLD_PRED,
        threshold_true=THRESHOLD_TRUE
    )

        cls = metrics["classification"]
        dist = metrics["distribution"]

        print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Micro-F1: {cls['micro_f1']:.4f} | "
        f"Val Macro-F1: {cls['macro_f1']:.4f} | "
        f"Val Ex-F1: {cls['example_f1']:.4f} | "
        f"Val Hamming: {cls['hamming_loss']:.4f} | "
        f"Val Overlap: {dist['hist_intersection']:.4f} | "
        f"Val Cos: {dist['cosine']:.4f} | "
        f"Val TVD: {dist['tvd']:.4f}\n"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"Saved best model: {MODEL_OUT} (val_loss={best_val_loss:.4f})")

    best_state = torch.load(MODEL_OUT, map_location=DEVICE, weights_only=True)
    model.load_state_dict(best_state)
    model.eval()

    test_dataset = DroneDataset(
        metadata_path=TEST_METADATA_PATH,
        frame_dir=TEST_FRAMES_DIR,
        num_frames=NUM_FRAMES,
        is_train=False
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    final_metrics = evaluate_all(
        model,
        test_loader,
        threshold_pred=THRESHOLD_PRED,
        threshold_true=THRESHOLD_TRUE
    )

    cls = final_metrics["classification"]
    dist = final_metrics["distribution"]

    print("\n==== FINAL METRICS (BEST MODEL) ====")
    print(
        f"Micro-F1: {cls['micro_f1']:.4f} | "
        f"Macro-F1: {cls['macro_f1']:.4f} | "
        f"Ex-F1: {cls['example_f1']:.4f} | "
        f"Hamming: {cls['hamming_loss']:.4f} | "
        f"SubsetAcc: {cls['subset_accuracy']:.4f}\n"
    )
    print(
        f"Overlap(Intersection): {dist['hist_intersection']:.4f} | "
        f"Cosine: {dist['cosine']:.4f} | "
        f"TVD: {dist['tvd']:.4f} | "
        f"KL: {dist['kl']:.4f}"
    )

if __name__ == "__main__":
    train()




"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
from dataset_loader import DroneDataset
from temporal_attention_model import TemporalAttentionModel
from evaluate import evaluate_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 20
BATCH_SIZE = 2
LR = 1e-4
NUM_FRAMES = 32

METADATA_PATH = "dataset/metadata.json"
TRAIN_FRAMES_DIR = "dataset/train_dataset/frames"
VAL_FRAMES_DIR = "dataset/validation_dataset/frames"

def load_video_lists():
   
    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    all_videos = [m["filename"] for m in metadata]

    val_videos = [v for v in all_videos if v.startswith("val_")]
    train_videos = [v for v in all_videos if v not in val_videos]

    return train_videos, val_videos


def train():
    train_videos, val_videos = load_video_lists()
    print(f"Train videos: {len(train_videos)}")
    print(f"Val videos: {len(val_videos)}")

    train_dataset = DroneDataset(
        metadata_path=METADATA_PATH,
        frame_dir=TRAIN_FRAMES_DIR,
        num_frames=NUM_FRAMES,
        video_list=train_videos,
        is_train=True
    )

    val_dataset = DroneDataset(
        metadata_path=METADATA_PATH,
        frame_dir=VAL_FRAMES_DIR,
        num_frames=NUM_FRAMES,
        video_list=val_videos,
        is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = TemporalAttentionModel(num_classes=4).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for frames, labels in train_loader:
            frames, labels = frames.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)


        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for frames, labels in val_loader:
                frames, labels = frames.to(DEVICE), labels.to(DEVICE)
                outputs = model(frames)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "vqa_model.pth")
            print("Yeni en iyi model kaydedildi: vqa_model.pth")


    metrics = evaluate_model(model, val_loader, threshold_pred=0.5, threshold_true=0.5)
    print(
    f"  Val Micro-F1: {metrics['micro_f1']:.4f} | "
    f"Macro-F1: {metrics['macro_f1']:.4f} | "
    f"Ex-F1: {metrics['example_f1']:.4f} | "
    f"Hamming: {metrics['hamming_loss']:.4f}"
)


if __name__ == "__main__":
    train()
"""