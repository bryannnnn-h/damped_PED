import networkx as nx
import numpy as np
from lib.model import GraphState


def force_directed_layout(state, k=None, canvas=None, scale=None, iterations=50):
   
    if canvas is None:
        s = scale if scale is not None else 1.0
        canvas = (s, s)
    
    nodes = state.nodes
    n = len(nodes)
    if n == 0:
        return state
    if n == 1:
        state.positions[nodes[0]] = np.array([0.0, 0.0])
        state.update_all_stubs()
        return state

    node_index = {v: i for i, v in enumerate(nodes)}

    pos = np.array([state.positions[v] for v in nodes], dtype=float)

    A = np.zeros((n, n), dtype=float)
    for u, v in state.edge_list:
        i, j = node_index[u], node_index[v]
        A[i, j] = 1.0
        A[j, i] = 1.0

    if k is None:
        area = canvas[0] * canvas[1]
        k = np.sqrt(area / n)
    k = float(k)

    t = 0.01 * canvas[0]  
    dt = t / float(iterations + 1)
    
    for _ in range(iterations):
        delta = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]

        distance = np.linalg.norm(delta, axis=-1)
        np.clip(distance, 1e-9, None, out=distance)

        repulsive = (k * k) / distance
        attractive = (distance * distance) / k * A

        force_magnitude = repulsive - attractive
        np.fill_diagonal(force_magnitude, 0.0)

        unit = delta / distance[:, :, np.newaxis]
        displacement = np.sum(unit * force_magnitude[:, :, np.newaxis], axis=1)

        disp_len = np.linalg.norm(displacement, axis=1)
        np.clip(disp_len, 1e-9, None, out=disp_len)
        limited = displacement * (np.minimum(disp_len, t) / disp_len)[:, np.newaxis]

        pos = pos + limited

        t -= dt
        if t < 0:
            t = 0.0

    w, h = canvas
    pos = pos - pos.mean(axis=0)
    
    max_extent = np.max(np.abs(pos))
    if max_extent > 1e-9:
        scale = min(w / 2, h / 2) / max_extent
        pos *= scale

    for i, node in enumerate(nodes):
        state.positions[node] = pos[i]
    state.update_all_stubs()
    return state


def make_random_positions(G, canvas=(10.0, 10.0), seed=42):
    w, h = canvas
    raw = nx.random_layout(G, seed=seed)
    return {n: np.array([(p[0] - 0.5) * w, (p[1] - 0.5) * h], dtype=float)
            for n, p in raw.items()}


def _build_state(G, delta):
    state = GraphState()
    state.delta = delta
    for u, v in G.edges():
        state.add_edge(u, v)
    for node in G.nodes():
        if node not in state.nodes:
            state.nodes.append(node)
            state.adj[node] = []
    return state


def get_fr_state(G, delta=0.25, seed=42, canvas=(10.0, 10.0), fr_iterations=1500):
    state = _build_state(G, delta)

    for n, p in make_random_positions(G, canvas=canvas, seed=seed).items():
        state.positions[n] = p

    force_directed_layout(state, canvas=canvas, iterations=fr_iterations)

    state.update_all_stubs()
    return state
