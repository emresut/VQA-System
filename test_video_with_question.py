import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from temporal_attention_model import TemporalAttentionModel
from rule_based_nlp_query import parse_question
from dataset_loader import CLASS_NAMES 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

names_for_output = {
    "forest": "ormanlık alan",
    "water": "su",
    "rocky": "taşlık alan",
    "soil": "topraklık alan",
}

def safe_load(path, map_location=DEVICE):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)

def fmt(x):
    return float(f"{x:.2f}")

def sec_to_hhmmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def normalize_distribution(x: np.ndarray, eps=1e-8):
    s = float(x.sum())
    if s <= eps:
        return x
    return x / s

def load_frames_with_indices(video_path, num_frames=32):
    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video could not be opened or has 0 frames.")

    frame_indices = np.linspace(0, max(total_frames - 1, 0), num_frames, dtype=int)

    frames = []
    used_indices = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, f = cap.read()
        if not ret:
            continue
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        frames.append(preprocess(Image.fromarray(f)))
        used_indices.append(int(idx))

    cap.release()

    if len(frames) == 0:
        raise RuntimeError("No frames could be read from the video.")

    while len(frames) < num_frames:
        frames.append(frames[-1].clone())
        used_indices.append(used_indices[-1])

    return torch.stack(frames), np.array(used_indices, dtype=int), float(fps), int(total_frames)

def compute_per_frame_probs(model, frames_tensor):
    frames_tensor = frames_tensor.unsqueeze(0).to(DEVICE) 
    with torch.no_grad():
        logits, per_frame_probs, attn_weights = model.forward_with_attention(frames_tensor)

    per_frame = per_frame_probs[0].detach().cpu().numpy()  
    attn = attn_weights[0].detach().cpu().numpy()      
    return per_frame, attn

def build_percentages(per_frame: np.ndarray, class_names):
    avg = per_frame.mean(axis=0)
    norm = normalize_distribution(avg)
    return {cn: fmt(norm[i]) for i, cn in enumerate(class_names)}

def dominant_logic(per_frame: np.ndarray, class_names, targets):
    avg = per_frame.mean(axis=0)
    best_cls = None
    best_score = -1.0
    for t in targets:
        idx = class_names.index(t)
        score = float(avg[idx])
        if score > best_score:
            best_score = score
            best_cls = t
    return {"class": best_cls, "score": fmt(best_score)}

def sequence_logic_from_segments(per_frame, class_names, targets, sampled_frame_indices, fps,
                                 threshold=0.3, min_len=2):
    order = []
    for t in targets:
        idx = class_names.index(t)
        signal = per_frame[:, idx]

        segs = segments_from_signal(
            signal=signal,
            sampled_frame_indices=sampled_frame_indices,
            fps=fps,
            threshold=threshold,
            min_len=min_len
        )

        first_start = segs[0]["start_s"] if segs else None
        order.append((t, first_start))

    order_sorted = sorted(order, key=lambda x: x[1] if x[1] is not None else 1e18)
    return order_sorted


def segments_from_signal(
    signal: np.ndarray,
    sampled_frame_indices: np.ndarray,
    fps: float,
    threshold: float = 0.3,
    min_len: int = 1,  
):
    above = signal > threshold
    segments = []
    T = len(signal)
    i = 0

    while i < T:
        if not above[i]:
            i += 1
            continue

        j = i
        while j < T and above[j]:
            j += 1

        if (j - i) >= min_len:
            start_frame = int(sampled_frame_indices[i])
            end_frame = int(sampled_frame_indices[j - 1])

            start_s = start_frame / max(fps, 1e-6)
            end_s = end_frame / max(fps, 1e-6)

            segments.append({
                "start_s": float(start_s),
                "end_s": float(end_s),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "len_samples": int(j - i),
            })

        i = j

    return segments

def time_range_logic(
    per_frame: np.ndarray,
    attn: np.ndarray,
    class_names,
    targets,
    sampled_frame_indices: np.ndarray,
    fps: float,
    threshold=0.3,
    use_attention=False, 
):
    result = {}
    for t in targets:
        idx = class_names.index(t)
        raw = per_frame[:, idx]

        signal = (raw * attn) if use_attention else raw

        segs = segments_from_signal(
            signal=signal,
            sampled_frame_indices=sampled_frame_indices,
            fps=fps,
            threshold=threshold,
            min_len=1
        )

        result[t] = {
            "threshold": threshold,
            "segments": segs,
            "avg_score": fmt(float(raw.mean())),
            "use_attention": use_attention,
        }
    return result

def format_percentages_answer(percentages_dict):
    parts = []
    for cls, val in percentages_dict.items():
        name = names_for_output.get(cls, cls)
        pct = 100.0 * val
        parts.append(f"{name}: %{pct:.1f}")
    return "Videonun doğal unsur dağılımı yaklaşık olarak şöyledir: " + ", ".join(parts) + "."

def format_presence_answer(info):
    cls = info["class"]
    present = info["present"]
    score = info["score"]
    name = names_for_output.get(cls, cls)
    if present:
        return f"Evet, videoda {name} var (ortalama skor: {score:.2f})."
    return f"Hayır, videoda belirgin bir {name} görünmüyor (ortalama skor: {score:.2f})."

def format_dominant_answer(dom_info):
    cls = dom_info["class"]
    score = dom_info["score"]
    name = names_for_output.get(cls, cls)
    return f"Bu videoda baskın doğal unsur {name} olarak görünüyor (ortalama skor: {score:.2f})."

def format_sequence_answer(seq_info):
    known = [(cls, f) for cls, f in seq_info if f is not None]
    if not known:
        return "Videoda doğal unsurların belirgin bir sıralaması tespit edilemedi."
    names = [names_for_output.get(cls, cls) for cls, _ in known]
    return "Videoda doğal unsurlar yaklaşık olarak şu sırayla beliriyor: " + " → ".join(names) + "."

def format_time_range_answer(time_info, max_extra_segments=2):
    parts = []
    for cls, info in time_info.items():
        name = names_for_output.get(cls, cls)
        segs = info["segments"]

        if not segs:
            parts.append(f"{name} için belirgin bir zaman aralığı tespit edilemedi.")
            continue

        segs_sorted = sorted(segs, key=lambda s: (s["end_s"] - s["start_s"]), reverse=True)
        best = segs_sorted[0]
        start_txt = sec_to_hhmmss(best["start_s"])
        end_txt = sec_to_hhmmss(best["end_s"])
        parts.append(f"{name} en belirgin olarak {start_txt}–{end_txt} aralığında görünüyor.(Frame {best['start_frame']}–{best['end_frame']})")

        extras = segs_sorted[1:1 + max_extra_segments]
        if extras:
            extra_txt = []
            for s in extras:
                extra_txt.append(f"{sec_to_hhmmss(s['start_s'])}–{sec_to_hhmmss(s['end_s'])}")
            parts.append(f"(Ayrıca: {', '.join(extra_txt)})")

    return " ".join(parts)

def answer_question(
    video_path,
    model_path,
    question,
    num_frames=32,
    threshold_presence=0.3,
    threshold_time=0.3,
):
    class_names = CLASS_NAMES

    model = TemporalAttentionModel(num_classes=len(class_names)).to(DEVICE)
    state = safe_load(model_path)
    model.load_state_dict(state)
    model.eval()

    frames, sampled_indices, fps, total_frames = load_frames_with_indices(video_path, num_frames=num_frames)
    per_frame, attn = compute_per_frame_probs(model, frames)

    qinfo = parse_question(question, class_names)
    intent = qinfo["intent"]
    targets = qinfo["targets"] or class_names

    if intent == "percentages":
        pct = build_percentages(per_frame, class_names)
        return format_percentages_answer(pct)

    if intent == "dominant":
        dom = dominant_logic(per_frame, class_names, targets)
        return format_dominant_answer(dom)

    if intent == "sequence":
        seq = sequence_logic_from_segments(
        per_frame=per_frame,
        class_names=class_names,
        targets=targets,
        sampled_frame_indices=sampled_indices,
        fps=fps,
        threshold=threshold_time,  
        min_len=2      
    )
        return format_sequence_answer([(c, 0 if s is not None else None) for c, s in seq])


    if intent == "presence":
        avg = per_frame.mean(axis=0)
        t = targets[0]
        idx = class_names.index(t)
        score = float(avg[idx])
        present = score > threshold_presence
        info = {"class": t, "present": present, "score": fmt(score)}
        return format_presence_answer(info)

    if intent == "time_range":
        time_info = time_range_logic(
            per_frame=per_frame,
            attn=attn,
            class_names=class_names,
            targets=targets,
            sampled_frame_indices=sampled_indices,
            fps=fps,
            threshold=threshold_time,
            use_attention=False, 
        )
        return format_time_range_answer(time_info)

    pct = build_percentages(per_frame, class_names)
    return format_percentages_answer(pct)


if __name__ == "__main__":
    print(answer_question(
        video_path="testing/all_mixed_test_01.mp4",
        model_path="vqa_model.pth",
        question="Videodaki doğal unsur sınıflarını sırasıyla söyler misin?",
    ))










"""
import json
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from temporal_attention_model import TemporalAttentionModel
from nlp_query import parse_question

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def safe_load(path, map_location=DEVICE):
   
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_frames(video_path, num_frames=32):

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    inds = np.linspace(0, max(total-1,0), num_frames, dtype=int)
    frames=[]
    for i in inds:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, f = cap.read()
        if not ret:
            continue
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        frames.append(preprocess(Image.fromarray(f)))
    cap.release()
    while len(frames) < num_frames:
        frames.append(frames[-1].clone())
    return torch.stack(frames)

def fmt(x):
    return float(f"{x:.2f}")

def answer_question(video_path, model_path, question, metadata_path="dataset/metadata.json"):
    with open(metadata_path,"r") as f:
        metadata = json.load(f)
    class_names = list(metadata[0]["labels"].keys())

    model = TemporalAttentionModel(num_classes=len(class_names)).to(DEVICE)
    state = safe_load(model_path)
    model.load_state_dict(state)
    model.eval()

    frames = load_frames(video_path).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits, per_frame_probs, attn_weights = model.forward_with_attention(frames)

    per_frame = per_frame_probs[0].cpu().numpy()
    attn = attn_weights[0].cpu().numpy()

    qinfo = parse_question(question, class_names)
    intent = qinfo["intent"]
    targets = qinfo["targets"] or class_names

    resp = {
        "intent": intent,
        "targets": targets,
        # "attention": attn.tolist(),
    }

    if intent == "percentages":
        avg = per_frame.mean(axis=0)
        total = float(avg.sum())
        if total > 0:
            norm = avg / total
        else:
            norm = avg
        percentages = {cn: fmt(norm[i]) for i, cn in enumerate(class_names)}
        resp["percentages"] = percentages
        resp["text"] = format_percentages_answer(percentages)

    elif intent == "where":
        where_info = where_logic(per_frame, class_names, targets)
        resp["where"] = where_info
        resp["text"] = format_where_answer(where_info)

    elif intent == "which_first":
        wf_info = which_first_logic(per_frame, class_names, targets, threshold=0.3)
        resp["which_first"] = wf_info
        resp["text"] = format_which_first_answer(wf_info)

    elif intent == "sequence":
        seq_info = sequence_logic(per_frame, class_names, targets, threshold=0.3)
        resp["sequence"] = seq_info
        resp["text"] = format_sequence_answer(seq_info)

    elif intent == "dominant":
        dom_info = dominant_logic(per_frame, class_names, targets)
        resp["dominant"] = dom_info
        resp["text"] = format_dominant_answer(dom_info)

    elif intent == "presence":
        presence_info = presence_logic(per_frame, class_names, targets)
        resp["presence_raw"] = presence_info
        resp["text"] = format_presence_answer(presence_info)

    return resp["text"]


def presence_logic(per_frame, class_names, targets, threshold=0.3):
    avg = per_frame.mean(axis=0)
    result = {}

    for t in targets:

        idx = class_names.index(t)
        score = fmt(avg[idx])
        result[t] = {
            "present": score > threshold,
            "score": score,
        }
    return result


def dominant_logic(per_frame, class_names, targets):
    avg = per_frame.mean(axis=0)
    best_cls = None
    best_score = -1.0

    for t in targets:

        idx = class_names.index(t)
        score = fmt(avg[idx])
        if score > best_score:
            best_score = score
            best_cls = t
    return {"class": best_cls, "score": best_score}

# percentages logic gerek yok.

def where_logic(per_frame, class_names, targets):
    T = per_frame.shape[0]
    result = {}

    for t in targets:

        idx = class_names.index(t)
        best_frame = int(per_frame[:, idx].argmax())
        time_ratio = best_frame / max(T - 1, 1)
        score = fmt(per_frame[best_frame, idx])
        result[t] = {
            "frame_index": best_frame,
            "time_ratio": time_ratio,
            "confidence": score,
        }
    return result


def which_first_logic(per_frame, class_names, targets, threshold=0.3):
    result = []
    T = per_frame.shape[0]

    for t in targets:

        idx = class_names.index(t)
        arr = per_frame[:, idx]
        above = np.where(arr > threshold)[0]
        first = int(above[0]) if len(above) > 0 else None
        result.append((t, first))
    result_sorted = sorted(result, key=lambda x: x[1] if x[1] is not None else 1e9)
    return result_sorted


def sequence_logic(per_frame, class_names, targets, threshold=0.3):
    wf_info = which_first_logic(per_frame, class_names, targets, threshold)
    return wf_info


names_for_output = {
    "forest": "ormanlık alan",
    "water": "su",
    "rocky": "taşlık alan",
    "soil": "topraklık alan",
}


def format_presence_answer(presence_info):
    parts = []

    for cls, info in presence_info.items():

        name = names_for_output.get(cls, cls)
        if info["present"]:
            parts.append(f"Evet, videoda {name} var (model skoru: {info['score']:.2f}).")
            break
        else:
            parts.append(f"Hayır, videoda belirgin bir {name} görünmüyor (skor: {info['score']:.2f}).")
            break
    return " ".join(parts)


def format_dominant_answer(dom_info):
    cls = dom_info["class"]
    score = dom_info["score"]
    name = names_for_output.get(cls, cls)
    return f"Bu videoda baskın doğal unsur {name} olarak görünüyor (model skoru: {score:.2f})."


def format_percentages_answer(percentages_dict):
    total = sum(percentages_dict.values()) + 1e-8
    parts = []

    for cls, val in percentages_dict.items():

        name = names_for_output.get(cls, cls)
        pct = 100.0 * val / total
        parts.append(f"{name}: %{pct:.1f}")
    joined = ", ".join(parts)
    return f"Videonun doğal unsur dağılımı yaklaşık olarak şöyledir: {joined}."


def format_where_answer(where_info):
    parts = []

    for cls, info in where_info.items():

        name = names_for_output.get(cls, cls)
        r = info["time_ratio"]
        if r < 0.33:
            segment = "videonun başlarında"
        elif r < 0.66:
            segment = "videonun ortalarında"
        else:
            segment = "videonun sonlarına doğru"
        parts.append(
            f"{name} en çok {segment} belirgin hâle geliyor "
            f"(frame: {info['frame_index']}, skor: {info['confidence']:.2f})."
        )
    return " ".join(parts)



def format_which_first_answer(wf_info):
    known = [(cls, f) for cls, f in wf_info if f is not None]
    if not known:
        return "Belirgin bir doğal unsur sıralaması tespit edilemedi."
    
    first_cls, first_frame = known[0]
    first_name = names_for_output.get(first_cls, first_cls)
    parts = [f"Model, en erken {first_name} unsurunun göründüğünü tahmin ediyor (frame: {first_frame})."]

    if len(known) > 1:
        others = []
        for cls, f in known[1:]:
            n = names_for_output.get(cls, cls)
            others.append(f"{n} (frame: {f})")
        parts.append("Diğer unsurlar ise yaklaşık olarak şu sırada ortaya çıkıyor: " + ", ".join(others) + ".")
    return " ".join(parts)


def format_sequence_answer(seq_info):
    known = [(cls, f) for cls, f in seq_info if f is not None]
    if not known:
        return "Videoda doğal unsurların belirgin bir sıralaması tespit edilemedi."
    
    names = [names_for_output.get(cls, cls) for cls, _ in known]
    order_str = " → ".join(names)
    return f"Videoda doğal unsurlar yaklaşık olarak şu sırayla ortaya çıkıyor: {order_str}."

# ...

if __name__ == "__main__":
    out = answer_question("dataset/videos/water_01.mp4", "vqa_model.pth", "su var mı")
    print(out)
"""