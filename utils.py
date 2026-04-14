import numpy as np

def normalize(weights):
    weights = np.clip(weights, 0.0, None)
    s = float(np.sum(weights))
    if s <= 1e-12:
        return np.ones_like(weights) / len(weights)
    return weights / s

def dominates(p, q):
    return all(p["objectives"][i] <= q["objectives"][i] for i in range(2)) and \
           any(p["objectives"][i] < q["objectives"][i] for i in range(2))
