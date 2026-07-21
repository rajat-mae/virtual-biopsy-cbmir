import numpy as np

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (n + eps)

def cosine_topk(query_vec: np.ndarray, matrix: np.ndarray, pids: list[str], k: int = 5):
    q = l2_normalize(query_vec.reshape(1, -1))[0]
    M = l2_normalize(matrix)
    sims = M @ q
    idx = np.argsort(-sims)[: int(min(k, sims.shape[0]))]
    return [(pids[int(i)], float(sims[int(i)])) for i in idx]
