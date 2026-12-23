from collections import defaultdict
from .geometry_utils import get_intersection
from .force_engine import run_iteration
from .heuristic import get_diameter, get_true_diameter

OVERLAP_PENALTY = 10000  


def count_crossings(state, use_full_edges=False):
    """
    Count crossings using a sweep-line algorithm.
    use_full_edges=False: count stub-to-stub crossings (1/4-SHPED).
    use_full_edges=True:  count full-edge crossings (FR layout), skipping adjacent edges.
    Returns (count, intersect_list).
    """
    if use_full_edges:
        edges = state.edge_list
        if len(edges) < 2:
            return 0, []

        # Build adjacent edge pairs to skip
        adj_pairs = set()
        node_to_edges = defaultdict(list)
        for i, (u, v) in enumerate(edges):
            node_to_edges[u].append(i)
            node_to_edges[v].append(i)
        for _, edge_ids in node_to_edges.items():
            for a in edge_ids:
                for b in edge_ids:
                    if a != b:
                        adj_pairs.add((min(a, b), max(a, b)))

        segs = []
        for i, (u, v) in enumerate(edges):
            p, q = state.positions[u], state.positions[v]
            segs.append((p, q, i) if p[0] <= q[0] else (q, p, i))
    else:
        nodes = list(state.stubs.keys())
        node_index = {u: i for i, u in enumerate(nodes)}
        segs = []
        for u in nodes:
            ni = node_index[u]
            for stub in state.stubs[u].values():
                # 4-tuple: (p, q, node_idx, canonical_edge_id)
                entry = (stub.p, stub.q, ni, stub.edge_id) if stub.p[0] <= stub.q[0] \
                        else (stub.q, stub.p, ni, stub.edge_id)
                segs.append(entry)

    if len(segs) < 2:
        return 0, []

    crossings = 0
    intersect_list = []

    events = []
    for i, seg in enumerate(segs):
        p, q = seg[0], seg[1]
        events.append((p[0], 0, i))
        events.append((q[0], 1, i))
    events.sort(key=lambda e: (e[0], e[1]))

    active = set()
    for _, etype, idx in events:
        if etype == 0:
            seg1 = segs[idx]
            p1, q1, gi = seg1[0], seg1[1], seg1[2]
            ei = seg1[3] if len(seg1) > 3 else None
            for jdx in active:
                seg2 = segs[jdx]
                p2, q2, gj = seg2[0], seg2[1], seg2[2]
                ej = seg2[3] if len(seg2) > 3 else None
                if gi == gj:
                    continue
                if ei is not None and ei == ej:  # same edge (stub from opposite endpoint)
                    continue
                if use_full_edges and (min(idx, jdx), max(idx, jdx)) in adj_pairs:
                    continue
                pt, is_overlap = get_intersection(p1, q1, p2, q2)
                if pt is not None:
                    intersect_list.append(pt)
                    crossings += OVERLAP_PENALTY if is_overlap else 1
            active.add(idx)
        else:
            active.discard(idx)

    return crossings, intersect_list



def optimize_layout(state, max_iterations=200, stepsize=1.0, use_true_diameter=False, epsilon_ratio=0.01):
    measure = get_true_diameter if use_true_diameter else get_diameter
    initial_diameter = measure(state.positions)

    best_positions = {nid: pos.copy() for nid, pos in state.positions.items()}
    min_crossings_count, best_crossing_pos = count_crossings(state)

    print(f"Initial FR Layout has {min_crossings_count} crossings.")

    if min_crossings_count == 0:
        return state, best_crossing_pos

    print(f"Starting optimization for {max_iterations} iterations...")

    for i in range(max_iterations):
        run_iteration(state, initial_diameter, stepsize, use_true_diameter, epsilon_ratio)
        current_c_count, current_crossing_pos = count_crossings(state)

        
        if current_c_count < min_crossings_count:
            min_crossings_count = current_c_count
            best_positions = {nid: pos.copy() for nid, pos in state.positions.items()}
            best_crossing_pos = current_crossing_pos
        
        if min_crossings_count == 0:
            print(f"Perfect 1/4-SHPED achieved at iteration {i+1}!")
            break

    state.positions = best_positions
    state.update_all_stubs()

    return state, best_crossing_pos
