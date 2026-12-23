import numpy as np

from .model import GraphState
from .optimizer import count_crossings
from .geometry_utils import get_intersection


def evaluate(state: GraphState) -> dict:
    """
    Compute crossing metrics for a GraphState.

    Returns dict with keys:
        full_crossings        - int, full-edge crossing count
        full_crossing_points  - list of crossing coordinates
        stub_crossings        - int, 1/4-SHPED stub crossing count
        stub_crossing_points  - list of crossing coordinates
        is_collapsed          - bool, whether layout degenerated to a line/point
        cr_min                - float, min crossing resolution (degrees, 0–90), nan if no crossings
        cr_avg                - float, avg crossing resolution (degrees, 0–90), nan if no crossings
        ar_min                - float, min angular resolution (degrees, 0–180)
    """
    full_c, full_pts = count_crossings(state, use_full_edges=True)
    stub_c, stub_pts = count_crossings(state, use_full_edges=False)
    return {
        'full_crossings': full_c,
        'full_crossing_points': full_pts,
        'stub_crossings': stub_c,
        'stub_crossing_points': stub_pts,
        'is_collapsed': is_dimension_collapsed(state.positions),
    }


def compute_angular_resolution(state: GraphState) -> float:
    """Min angle (degrees, 0–180) between stub directions sharing the same vertex."""
    min_angle = float('inf')
    for stubs_dict in state.stubs.values():
        dirs = []
        for stub in stubs_dict.values():
            d = stub.q - stub.p
            norm = np.linalg.norm(d)
            if norm > 1e-12:
                dirs.append(d / norm)
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                cos_val = np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0)
                angle = np.degrees(np.arccos(cos_val))
                if angle < min_angle:
                    min_angle = angle
    return min_angle if np.isfinite(min_angle) else float('nan')


def compute_crossing_resolution(state: GraphState):
    """
    For all crossing stub pairs, compute the acute angle (degrees, 0–90).
    Returns (min_cr, avg_cr). Returns (nan, nan) if no crossings.
    """
    all_stubs = [
        stub
        for stubs_dict in state.stubs.values()
        for stub in stubs_dict.values()
        if np.dot(stub.q - stub.p, stub.q - stub.p) > 1e-20
    ]

    angles = []
    n = len(all_stubs)
    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = all_stubs[i], all_stubs[j]
            if s1.owner_node == s2.owner_node:
                continue
            if s1.edge_id == s2.edge_id:
                continue
            pt, _ = get_intersection(s1.p, s1.q, s2.p, s2.q)
            if pt is None:
                continue
            d1 = s1.q - s1.p
            d2 = s2.q - s2.p
            n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
            if n1 < 1e-12 or n2 < 1e-12:
                continue
            cos_val = np.clip(abs(np.dot(d1, d2)) / (n1 * n2), 0.0, 1.0)
            angles.append(np.degrees(np.arccos(cos_val)))

    if not angles:
        return float('nan'), float('nan')
    return float(min(angles)), float(sum(angles) / len(angles))


def is_dimension_collapsed(positions: dict, threshold: float = 1e-5) -> bool:
    """Detect whether the layout has degenerated to a near-point or near-line."""
    coords = np.array(list(positions.values()))
    if len(coords) < 3:
        return False
    if np.ptp(coords[:, 0]) < threshold and np.ptp(coords[:, 1]) < threshold:
        return True
    try:
        eigenvalues, _ = np.linalg.eigh(np.cov(coords, rowvar=False))
        if min(eigenvalues) < threshold:
            return True
    except np.linalg.LinAlgError:
        return True
    return False
