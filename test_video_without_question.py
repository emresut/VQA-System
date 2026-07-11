import inspect
import json
import torch
import cv2
import numpy as np
from PIL import Image
from temporal_attention_model import TemporalAttentionModel
from torchvision import transforms
from dataset_loader import CLASS_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def safe_torch_load(path, map_location=None):
    try:
        sig = inspect.signature(torch.load)
        if 'weights_only' in sig.parameters:
            return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        pass
    return torch.load(path, map_location=map_location)

def test_video(video_path, model_path, num_frames=32):
    
    class_names = CLASS_NAMES
    print(f"Sınıflar: {class_names}\n")
    
    model = TemporalAttentionModel(num_classes=len(class_names)).to(DEVICE)
    state = safe_torch_load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print("Video açılamadı. Bu isimde bir video mevcut değil ya da yanlış dizinde aranıyor.")
        cap.release()
        return None

    print(f"Video: {video_path}")
    print(f"Videodaki toplam frame sayısı: {total_frames}")

    frame_indices = np.linspace(0, max(total_frames - 1, 0), num_frames, dtype=int)
    frames_list = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(frame)
        tensor = preprocess(pil)
        frames_list.append(tensor)

    cap.release()

    if len(frames_list) == 0:
        print("Video'dan hiç kare alınamadı.")
        return None

    while len(frames_list) < num_frames:
        frames_list.append(frames_list[-1].clone())

    frames_tensor = torch.stack(frames_list).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(frames_tensor)
        probs = torch.sigmoid(logits)
    
    probs_np = probs[0].cpu().numpy()
    
    print(f"\n{'='*50}")
    print(f"TAHMİN SONUÇLARI (Tüm Sınıflar)")
    print(f"{'='*50}")
    
    for i, class_name in enumerate(class_names):
        confidence = probs_np[i]
        bar_length = 30
        filled = int(bar_length * confidence)
        bar = "█" * filled + "░" * (bar_length - filled)
        print(f"{class_name:12s} | {bar} | {confidence:.2%}")
    
    print(f"{'='*50}\n")
    
    max_idx = np.argmax(probs_np)
    max_confidence = probs_np[max_idx]
    print(f" En Yüksek Tahmin: {class_names[max_idx]} ({max_confidence:.2%})")
    
    positive_classes = [(class_names[i], probs_np[i]) 
                        for i in range(len(class_names)) 
                        if probs_np[i] > 0.5]
    
    if positive_classes:
        print(f"Pozitif Sınıflar (>50%):")
        for class_name, conf in sorted(positive_classes, key=lambda x: x[1], reverse=True):
            print(f"  • {class_name}: {conf:.2%}")
    else:
        print(f"Hiçbir sınıf %50'den yüksek değil")
    
    total = probs_np.sum()
    normalized_probs = (probs_np / total) * 100
    print(f"\nNormalize Edilmiş Dağılım (Toplam: 100%):")
    for class_name, norm_conf in zip(class_names, normalized_probs):
        print(f"  {class_name:12s}: {norm_conf:6.2f}%")
    
    print()
    return probs_np

if __name__ == "__main__":
    test_video(
        video_path="testing/all_mixed_test_01.mp4",
        model_path="vqa_model.pth"
    )