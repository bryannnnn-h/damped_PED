import networkx as nx
from preprocessing import get_fr_state


def build_initial_state(G, delta=0.25, seed=42, canvas=(10.0, 10.0), fr_iterations=1500):
   
    G = G if isinstance(G, nx.Graph) else nx.Graph(G)
    return get_fr_state(G, delta=delta, seed=seed, canvas=canvas, fr_iterations=fr_iterations)
