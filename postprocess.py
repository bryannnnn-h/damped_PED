from lib.model import GraphState
from lib.optimizer import optimize_layout


def run_postprocessing(state, iterations=200, stepsize=0.005, epsilon_ratio=0.01):
    
    state_copy = GraphState()
    state_copy.delta = state.delta
    state_copy.nodes = state.nodes[:]
    state_copy.edge_list = state.edge_list[:]
    state_copy.adj = {k: v[:] for k, v in state.adj.items()}
    state_copy.positions = {k: v.copy() for k, v in state.positions.items()}
    state_copy.update_all_stubs()

    opt_state, _ = optimize_layout(state_copy, max_iterations=iterations,
                                   stepsize=stepsize, epsilon_ratio=epsilon_ratio)
    return opt_state
