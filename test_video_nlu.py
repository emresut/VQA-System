import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from temporal_attention_model import TemporalAttentionModel
from nlu.nlu_engine2 import parse_question
from dataset_loader import CLASS_NAMES

# CUDA varsa GPU, yoksa CPU kullan.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Frame preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# İç class isimlerini kullanıcıya daha doğal Türkçe göstermek için
names_for_output = {
    "forest": "ormanlık alan",
    "water": "su",
    "rocky": "taşlık alan",
    "soil": "topraklık alan",
}


def safe_load(path, map_location=DEVICE):
    """
    PyTorch model yükleme.
    weights_only destekleniyorsa onu kullanır.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def fmt(x):
    """
    Sayıları 2 ondalıkla düzenlemek için yardımcı fonksiyon.
    """
    return float(f"{x:.2f}")


def sec_to_hhmmss(sec: float) -> str:
    """
    Saniyeyi mm:ss veya hh:mm:ss formatına çevirir.
    """
    sec = max(0.0, float(sec))
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def normalize_distribution(x: np.ndarray, eps=1e-8):
    """
    Olasılık dağılımını normalize eder.
    """
    s = float(x.sum())
    if s <= eps:
        return x
    return x / s


def load_frames_with_indices(video_path, num_frames=32):
    """
    Videodan eşit aralıklarla frame örnekler.
    Ayrıca kullanılan frame indexlerini ve fps bilgisini döndürür.
    """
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

    # Eğer frame eksik geldiyse son frame ile tamamla
    while len(frames) < num_frames:
        frames.append(frames[-1].clone())
        used_indices.append(used_indices[-1])

    return torch.stack(frames), np.array(used_indices, dtype=int), float(fps), int(total_frames)


def compute_per_frame_probs(model, frames_tensor):
    """
    Modelden frame bazlı class olasılıklarını ve attention weight'lerini alır.
    """
    frames_tensor = frames_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits, per_frame_probs, attn_weights = model.forward_with_attention(frames_tensor)

    per_frame = per_frame_probs[0].detach().cpu().numpy()
    attn = attn_weights[0].detach().cpu().numpy()

    return per_frame, attn


def build_percentages(per_frame: np.ndarray, class_names):
    """
    Tüm frame'ler üzerinden ortalama alıp yüzdelik dağılım üretir.
    """
    avg = per_frame.mean(axis=0)
    norm = normalize_distribution(avg)
    return {cn: fmt(norm[i]) for i, cn in enumerate(class_names)}


def dominant_logic(per_frame: np.ndarray, class_names, targets):
    """
    Hedef class'lar arasında en baskın olanı bulur.
    """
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


def segments_from_signal(
    signal: np.ndarray,
    sampled_frame_indices: np.ndarray,
    fps: float,
    threshold: float = 0.3,
    min_len: int = 1,
):
    """
    1 class'ın frame bazlı skor sinyalinden segmentler çıkarır.

    Örn:
    su hangi aralıklarda belirgin?
    """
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


def first_appearance_time(
    per_frame,
    class_names,
    target,
    sampled_frame_indices,
    fps,
    threshold=0.3,
    min_len=1
):
    """
    Verilen class için ilk belirgin görünme zamanını döndürür.
    Eğer bulunamazsa None döner.
    """
    idx = class_names.index(target)
    signal = per_frame[:, idx]

    segs = segments_from_signal(
        signal=signal,
        sampled_frame_indices=sampled_frame_indices,
        fps=fps,
        threshold=threshold,
        min_len=min_len
    )

    if not segs:
        return None

    return segs[0]["start_s"]


def sequence_logic_from_segments(
    per_frame,
    class_names,
    targets,
    sampled_frame_indices,
    fps,
    threshold=0.3,
    min_len=2
):
    """
    Class'ların ilk görünme zamanına göre sıralamasını üretir.
    """
    order = []

    for t in targets:
        first_start = first_appearance_time(
            per_frame=per_frame,
            class_names=class_names,
            target=t,
            sampled_frame_indices=sampled_frame_indices,
            fps=fps,
            threshold=threshold,
            min_len=min_len
        )
        order.append((t, first_start))

    order_sorted = sorted(order, key=lambda x: x[1] if x[1] is not None else 1e18)
    return order_sorted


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
    """
    Hedef class için belirgin zaman aralıklarını çıkarır.
    """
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


def order_compare_logic(
    per_frame,
    class_names,
    targets,
    sampled_frame_indices,
    fps,
    threshold=0.3
):
    """
    Tam 2 class arasında hangisinin daha önce göründüğünü bulur.
    """
    t1, t2 = targets[0], targets[1]

    t1_start = first_appearance_time(
        per_frame=per_frame,
        class_names=class_names,
        target=t1,
        sampled_frame_indices=sampled_frame_indices,
        fps=fps,
        threshold=threshold,
        min_len=1
    )

    t2_start = first_appearance_time(
        per_frame=per_frame,
        class_names=class_names,
        target=t2,
        sampled_frame_indices=sampled_frame_indices,
        fps=fps,
        threshold=threshold,
        min_len=1
    )

    return {
        "class_1": t1,
        "class_2": t2,
        "class_1_start": t1_start,
        "class_2_start": t2_start
    }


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

        parts.append(
            f"{name} en belirgin olarak {start_txt}–{end_txt} aralığında görünüyor."
            f" (Frame {best['start_frame']}–{best['end_frame']})"
        )

        extras = segs_sorted[1:1 + max_extra_segments]
        if extras:
            extra_txt = []
            for s in extras:
                extra_txt.append(f"{sec_to_hhmmss(s['start_s'])}–{sec_to_hhmmss(s['end_s'])}")
            parts.append(f"(Ayrıca: {', '.join(extra_txt)})")

    return " ".join(parts)


def format_order_compare_answer(info):
    """
    order_compare intenti için kullanıcı dostu cevap üretir.
    """
    c1 = info["class_1"]
    c2 = info["class_2"]
    c1_start = info["class_1_start"]
    c2_start = info["class_2_start"]

    n1 = names_for_output.get(c1, c1)
    n2 = names_for_output.get(c2, c2)

    # İkisi de yok
    if c1_start is None and c2_start is None:
        return f"Videoda ne {n1} ne de {n2} belirgin şekilde tespit edilemedi."

    # Sadece biri var
    if c1_start is not None and c2_start is None:
        return f"Videoda {n1} tespit edildi ancak {n2} belirgin şekilde tespit edilmedi."

    if c1_start is None and c2_start is not None:
        return f"Videoda {n2} tespit edildi ancak {n1} belirgin şekilde tespit edilmedi."

    # İkisi de varsa karşılaştır
    diff = abs(c1_start - c2_start)

    # Çok yakınsa aynı anda gibi kabul et
    if diff < 1.0:
        return f"{n1} ve {n2} videoda yaklaşık olarak aynı zamanlarda beliriyor."

    if c1_start < c2_start:
        return (
            f"{n1}, {n2} unsurundan daha önce beliriyor. "
            #f"({sec_to_hhmmss(c1_start)} vs {sec_to_hhmmss(c2_start)})"
        )

    return (
        f"{n2}, {n1} unsurundan daha önce beliriyor. "
        #f"({sec_to_hhmmss(c2_start)} vs {sec_to_hhmmss(c1_start)})"
    )


def format_unknown_answer():
    return (
        "Sorunuzu tam anlayamadım. "
        "Lütfen doğal unsurların varlığı(sadece 1 sınıf için), baskınlığı, yüzdelik dağılımı, "
        "sıralaması, zaman aralığı(sadece 1 sınıf için) veya iki unsurun hangisinin daha önce/sonra göründüğü hakkında sorun."
    )


def answer_question(
    video_path,
    model_path,
    question,
    num_frames=32,
    threshold_presence=0.3,
    threshold_time=0.4,
    debug_nlu=False,
):
   
    class_names = CLASS_NAMES

    # Eğitilmiş video modelini yükle
    model = TemporalAttentionModel(num_classes=len(class_names)).to(DEVICE)
    state = safe_load(model_path)
    model.load_state_dict(state)
    model.eval()

    # Videodan frame al
    frames, sampled_indices, fps, total_frames = load_frames_with_indices(video_path, num_frames=num_frames)

    # Frame bazlı skorları çıkar
    per_frame, attn = compute_per_frame_probs(model, frames)

    # Soruyu NLU ile parse et
    qinfo = parse_question(question, class_names)
    intent = qinfo["intent"]
    targets = qinfo["targets"] or []

    if debug_nlu:
        print("\n[NLU DEBUG]")
        print(qinfo)

    if intent == "unknown":
        return format_unknown_answer()

    if intent == "percentages":
        pct = build_percentages(per_frame, class_names)
        return format_percentages_answer(pct)

    if intent == "dominant":
        dom_targets = targets if targets else class_names
        dom = dominant_logic(per_frame, class_names, dom_targets)
        return format_dominant_answer(dom)

    if intent == "sequence":
        seq_targets = targets if targets else class_names

        seq = sequence_logic_from_segments(
            per_frame=per_frame,
            class_names=class_names,
            targets=seq_targets,
            sampled_frame_indices=sampled_indices,
            fps=fps,
            threshold=threshold_time,
            min_len=3
        )

        return format_sequence_answer(seq)

    if intent == "presence":
        t = targets[0]
        avg = per_frame.mean(axis=0)
        idx = class_names.index(t)
        score = float(avg[idx])
        present = score > threshold_presence

        info = {
            "class": t,
            "present": present,
            "score": fmt(score)
        }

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

    if intent == "order_compare":
        compare_info = order_compare_logic(
            per_frame=per_frame,
            class_names=class_names,
            targets=targets,
            sampled_frame_indices=sampled_indices,
            fps=fps,
            threshold=threshold_time
        )

        return format_order_compare_answer(compare_info)

    # Son fallback
    return format_unknown_answer()


if __name__ == "__main__":
    print(answer_question(
        video_path="testing/all_mixed_test_01.mp4",
        model_path="vqa_model.pth",
        question="baskın olan doğral unsur ne?",
        debug_nlu=True,
    ))