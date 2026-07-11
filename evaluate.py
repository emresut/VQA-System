import torch
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_binary(y: torch.Tensor, threshold: float) -> torch.Tensor:
    return (y >= threshold).float()


def _safe_div(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return a / (b + eps)


def _normalize_dist(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.sum(dim=1, keepdim=True) + eps)


def multilabel_classification_metrics(y_true_bin: torch.Tensor, y_pred_bin: torch.Tensor):

    # Micro
    tp = (y_true_bin * y_pred_bin).sum()
    fp = ((1 - y_true_bin) * y_pred_bin).sum()
    fn = (y_true_bin * (1 - y_pred_bin)).sum()

    micro_p = _safe_div(tp, tp + fp)
    micro_r = _safe_div(tp, tp + fn)
    micro_f1 = _safe_div(2 * micro_p * micro_r, micro_p + micro_r)

    # Macro (class-wise)
    tp_c = (y_true_bin * y_pred_bin).sum(dim=0)
    fp_c = ((1 - y_true_bin) * y_pred_bin).sum(dim=0)
    fn_c = (y_true_bin * (1 - y_pred_bin)).sum(dim=0)

    p_c = _safe_div(tp_c, tp_c + fp_c)
    r_c = _safe_div(tp_c, tp_c + fn_c)
    f1_c = _safe_div(2 * p_c * r_c, p_c + r_c)

    macro_p = p_c.mean()
    macro_r = r_c.mean()
    macro_f1 = f1_c.mean()

    # Example-based F1
    inter = (y_true_bin * y_pred_bin).sum(dim=1)
    pred_pos = y_pred_bin.sum(dim=1)
    true_pos = y_true_bin.sum(dim=1)

    ex_p = _safe_div(inter, pred_pos)
    ex_r = _safe_div(inter, true_pos)
    ex_f1 = _safe_div(2 * ex_p * ex_r, ex_p + ex_r).mean()

    # Hamming loss
    hamming = (y_true_bin != y_pred_bin).float().mean()

    # Subset accuracy (exact match)
    subset_acc = (y_true_bin.eq(y_pred_bin).all(dim=1)).float().mean()

    return {
        "micro_precision": micro_p.item(),
        "micro_recall": micro_r.item(),
        "micro_f1": micro_f1.item(),
        "macro_precision": macro_p.item(),
        "macro_recall": macro_r.item(),
        "macro_f1": macro_f1.item(),
        "example_f1": ex_f1.item(),
        "hamming_loss": hamming.item(),
        "subset_accuracy": subset_acc.item(),
    }


def distribution_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-8):
    
    p = _normalize_dist(y_true, eps=eps)
    q = _normalize_dist(y_pred, eps=eps)

    # Histogram Intersection (similarity):
    hist_inter = torch.min(p, q).sum(dim=1).mean()

    # Total Variation Distance (distance):
    l1 = torch.abs(p - q).sum(dim=1)
    tvd = (0.5 * l1).mean()

    # Cosine Similarity (shape similarity)
    cos = F.cosine_similarity(p, q, dim=1).mean()

    # KL divergence
    kl = (p * ((p + eps).log() - (q + eps).log())).sum(dim=1).mean()

    # Also provide "similarity" variant for TVD
    tvd_sim = 1.0 - tvd

    return {
        "hist_intersection": hist_inter.item(),   # higher is better
        "tvd": tvd.item(),                        # lower is better
        "tvd_similarity": tvd_sim.item(),         # higher is better
        "cosine": cos.item(),                     # higher is better
        "kl": kl.item(),                          # lower is better
    }


@torch.no_grad()
def evaluate_all(
    model,
    dataloader,
    threshold_pred: float = 0.5,
    threshold_true: float = 0.5,
    eps: float = 1e-8
):
   
    model.eval()

    all_probs = []
    all_true = []

    for frames, labels in dataloader:
        frames = frames.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(frames)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu())
        all_true.append(labels.cpu())

    y_pred = torch.cat(all_probs, dim=0) 
    y_true = torch.cat(all_true, dim=0)  

    # --- Classification metrics (thresholded) ---
    y_pred_bin = _to_binary(y_pred, threshold_pred)
    y_true_bin = _to_binary(y_true, threshold_true)
    cls = multilabel_classification_metrics(y_true_bin, y_pred_bin)

    # --- Distribution metrics (no threshold) ---
    dist = distribution_metrics(y_true, y_pred, eps=eps)

    return {"classification": cls, "distribution": dist}