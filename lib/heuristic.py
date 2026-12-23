import numpy as np

def get_cross_product(p1, p2, p3):
    """
    Returns the cross product of vectors (p2-p1) and (p3-p1).
    Value > 0: p3 is to the left of p1->p2
    """
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

def find_hull(p1_id, p2_id, candidates, points_dict, hull_ids):
    """
    Recursive helper for Quickhull. Finds points outside the triangle.
    """
    farthest_node = None
    max_dist = -1
    subset = []

    p1_pos = points_dict[p1_id]
    p2_pos = points_dict[p2_id]

    for cid in candidates:
        c_pos = points_dict[cid]
        cp = get_cross_product(p1_pos, p2_pos, c_pos)
        if cp > 0:  
            subset.append(cid)
            if cp > max_dist:
                max_dist = cp
                farthest_node = cid

    if farthest_node is None:
        if p2_id not in hull_ids:
            hull_ids.append(p2_id)
        return

    find_hull(p1_id, farthest_node, subset, points_dict, hull_ids)
    find_hull(farthest_node, p2_id, subset, points_dict, hull_ids)

def quickhull(points_dict):
    """
    Custom Quickhull implementation without nested functions.
    """
    node_ids = list(points_dict.keys())
    if len(node_ids) < 3:
        return node_ids

    pts = np.array([points_dict[nid] for nid in node_ids])
    min_x_idx = np.argmin(pts[:, 0])
    max_x_idx = np.argmax(pts[:, 0])
    
    A_id, B_id = node_ids[min_x_idx], node_ids[max_x_idx]
    
    if A_id == B_id:
        min_y_idx = np.argmin(pts[:, 1])
        max_y_idx = np.argmax(pts[:, 1])
        A_id, B_id = node_ids[min_y_idx], node_ids[max_y_idx]
        
        if A_id == B_id:
            return [A_id]
    
    hull_ids = [A_id]
    find_hull(A_id, B_id, node_ids, points_dict, hull_ids)
    find_hull(B_id, A_id, node_ids, points_dict, hull_ids)
    
    return hull_ids

def get_spiral_order(positions):
    working_pos = positions.copy()
    spiral_order = []
    
    while working_pos:
        if len(working_pos) <= 3:
            spiral_order.extend(list(working_pos.keys()))
            break
        
        layer = quickhull(working_pos)
        if not layer: break
        
        spiral_order.extend(layer)
        for nid in layer:
            if nid in working_pos:
                del working_pos[nid]
                

    seen = set()
    return [x for x in spiral_order if not (x in seen or seen.add(x))]

def get_diameter(positions):
    if not positions: return 0.0
    coords = np.array(list(positions.values()))
    if len(coords) < 2: return 0.0
    curr_min = np.min(coords, axis=0)
    curr_max = np.max(coords, axis=0)
    return np.linalg.norm(curr_max - curr_min)


def get_true_diameter(positions):
    coords = list(positions.values())
    n = len(coords)
    if n < 2: return 0.0
    max_dist = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            if d > max_dist:
                max_dist = d
    return max_dist


def apply_shrink(state, initial_diameter, use_true_diameter=False):
    
    measure = get_true_diameter if use_true_diameter else get_diameter
    current_diameter = measure(state.positions)

    if current_diameter < 1e-9:
        return

    scale = initial_diameter / current_diameter
    nodes = state.nodes
    coords = np.array([state.positions[nid] for nid in nodes]) * scale  
    for i, nid in enumerate(nodes):
        state.positions[nid] = coords[i]

    state.update_all_stubs()