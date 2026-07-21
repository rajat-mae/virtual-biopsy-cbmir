import numpy as np

def _safe_div(a: float, b: float, eps: float = 1e-12) -> float:
    return float(a) / float(b + eps)

def dice_coeff(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Dice coefficient for binary masks.
    """
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    inter = int((pred & gt).sum())
    return _safe_div(2 * inter, int(pred.sum()) + int(gt.sum()))

def centroid_zyx(mask: np.ndarray):
    """
    Center-of-mass (zyx) for a binary mask. Returns None if empty.
    """
    idx = np.argwhere(mask > 0)
    if idx.size == 0:
        return None
    c = idx.mean(axis=0)
    return tuple(float(x) for x in c.tolist())

def euclidean(a, b) -> float:
    return float(np.linalg.norm(np.array(a, dtype=float) - np.array(b, dtype=float)))

def topk_hit(tile_scores: np.ndarray, tile_labels: np.ndarray, k: int = 5) -> float:
    """
    Returns 1.0 if any of the top-k scored tiles is positive, else 0.0
    """
    tile_scores = np.asarray(tile_scores, dtype=float)
    tile_labels = np.asarray(tile_labels, dtype=int)
    if tile_scores.size == 0:
        return 0.0
    k = int(min(k, tile_scores.size))
    topk = np.argsort(-tile_scores)[:k]
    return float(tile_labels[topk].max() > 0)

def pointing_accuracy(tile_scores: np.ndarray, tile_labels: np.ndarray) -> float:
    """
    Returns 1.0 if the top-1 tile is positive, else 0.0
    """
    tile_scores = np.asarray(tile_scores, dtype=float)
    tile_labels = np.asarray(tile_labels, dtype=int)
    if tile_scores.size == 0:
        return 0.0
    top1 = int(tile_scores.argmax())
    return float(tile_labels[top1] > 0)

def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    AUROC computed via rank statistic (Mann–Whitney U), no sklearn.
    Returns NaN if undefined (all labels same or empty).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.size == 0:
        return float("nan")
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # rank scores (average ranks for ties)
    order = scores.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1, dtype=float)
    # tie handling: average ranks per unique score
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        # compute average rank for each unique score
        avg = np.zeros_like(uniq, dtype=float)
        for u in range(uniq.size):
            idx = np.where(inv == u)[0]
            avg[u] = ranks[idx].mean()
        ranks = avg[inv]
    sum_ranks_pos = float(ranks[pos].sum())
    U = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return float(U / (n_pos * n_neg))

def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    AUPRC computed from precision-recall curve using sorting.
    Returns NaN if undefined (no positives or empty).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.size == 0:
        return float("nan")
    P = int((labels == 1).sum())
    if P == 0:
        return float("nan")

    order = np.argsort(-scores)
    y = labels[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    recall = tp / float(P)
    precision = tp / np.maximum(tp + fp, 1e-12)

    # integrate precision over recall (step-wise)
    # prepend (0,1) point
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    # trapezoid over recall
    return float(np.trapz(precision, recall))
