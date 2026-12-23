import matplotlib.pyplot as plt

def draw_graph(ax, state, title, draw_stubs_only=False, crossings=None):
    ax.set_title(title, fontsize=12, pad=10)
    ax.axis('off')

    x_coords = [pos[0] for pos in state.positions.values()]
    y_coords = [pos[1] for pos in state.positions.values()]
    ax.scatter(x_coords, y_coords, color='red', s=15, zorder=3)
    ax.set_aspect('equal')

    if draw_stubs_only:
        for node, stubs_dict in state.stubs.items():
            for stub in stubs_dict.values():
                ax.plot([stub.p[0], stub.q[0]], [stub.p[1], stub.q[1]],
                        color='gray', linewidth=1.0, zorder=1)
    else:
        for u, v in state.edge_list:
            p_u = state.positions[u]
            p_v = state.positions[v]
            ax.plot([p_u[0], p_v[0]], [p_u[1], p_v[1]],
                    color='gray', linewidth=1.0, alpha=0.7, zorder=1)

    if crossings:
        cx = [c[0] for c in crossings]
        cy = [c[1] for c in crossings]
        ax.scatter(cx, cy, color='black', marker='x', s=12, linewidths=0.8,
                   zorder=5, label=f'Crossings ({len(crossings)})')
        ax.legend(loc='lower right', fontsize=7)


def visualize_three_states(fr_state, fr_c_count, fr_crossings,
                            pre_state, pre_c_count, pre_crossings,
                            opt_state, opt_c_count, opt_crossings,
                            delta=0.25, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle("1/4-SHPEDs Algorithm Progression", fontsize=16)

    # raw data
    draw_graph(axes[0], fr_state, f"1. FR Layout (Full Edges)\nCrossings: {fr_c_count}",
               draw_stubs_only=False, crossings=fr_crossings)
    # preprocessed
    draw_graph(axes[1], pre_state, f"2. Preprocessed (1/4-SHPED)\nCrossings: {pre_c_count}",
               draw_stubs_only=True, crossings=pre_crossings)

    # Optimized
    if opt_state is None:
        axes[2].set_title("3. Optimized State (Failed)")
        axes[2].axis('off')
    else:
        draw_graph(axes[2], opt_state, f"3. Optimized Layout ({delta}-SHPED)\nCrossings: {opt_c_count}",
                   draw_stubs_only=True, crossings=opt_crossings)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()
