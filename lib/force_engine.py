import numpy as np
from .geometry_utils import find_closest_crossing
from .heuristic import quickhull, apply_shrink


EPSILON_RATIO = 0.01

def _compute_epsilon(state, epsilon_ratio=EPSILON_RATIO, fixed_epsilon=None):
    if fixed_epsilon is not None:
        return fixed_epsilon
    if not state.edge_list:
        return 0.4
    avg = np.mean([
        np.linalg.norm(state.positions[u] - state.positions[v])
        for u, v in state.edge_list
    ])
    return avg * epsilon_ratio



def calculate_repair_force(node_v, state, epsilon, stepsize=1.0):

    total_force = np.array([0.0, 0.0])
    p = state.positions[node_v]

    if node_v not in state.stubs: return total_force

    for stub in state.stubs[node_v].values():
        u, v_edge = stub.edge_id
        neighbor_w = u if v_edge == node_v else v_edge
        q_full = state.positions[neighbor_w]

        c1, dist_pc = find_closest_crossing(node_v, stub, state)

        if c1 is not None:
            dist_pq = np.linalg.norm(q_full - p)
            d_prime = (1.0/3.0) * stepsize * (dist_pq - 4.0 * dist_pc) + epsilon
            direction = (p - q_full) / dist_pq
            total_force += d_prime * direction
            
    return total_force

def run_iteration(state, initial_diameter, stepsize=1.0, use_true_diameter=False, epsilon_ratio=EPSILON_RATIO, fixed_epsilon=None):
    epsilon = _compute_epsilon(state, epsilon_ratio, fixed_epsilon)
    remaining_list = list(state.nodes)   
    remaining_set = set(remaining_list)  

    while remaining_list:
        remaining_pos = {nid: state.positions[nid] for nid in remaining_list}

        if len(remaining_list) <= 3:
            layer = remaining_list[:]
        else:
            layer = quickhull(remaining_pos)
            if not layer:
                break

        for node_v in layer:
            f_v = calculate_repair_force(node_v, state, epsilon, stepsize)
            state.positions[node_v] += f_v
            state.update_node_related_stubs(node_v)

        for nid in layer:
            remaining_set.discard(nid)
        remaining_list = [nid for nid in remaining_list if nid in remaining_set]

    apply_shrink(state, initial_diameter, use_true_diameter)
