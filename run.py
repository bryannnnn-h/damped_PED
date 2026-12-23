import networkx as nx
import os
import glob
import csv
import json
import argparse

from initial_layout import build_initial_state
from postprocess import run_postprocessing
from lib.evaluate import evaluate, is_dimension_collapsed
from lib.optimizer import count_crossings
from visualization import visualize_three_states

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path=None):
    if path is None:
        path = os.path.join(_HERE, 'config.json')
    with open(path) as f:
        return json.load(f)


def load_gml(file_path):
    return nx.read_gml(file_path)


def make_initial_state(G, cfg):

    pre = cfg["preprocess"]
    return build_initial_state(G, delta=cfg["postprocess"]["delta"], seed=pre["seed"],
                               canvas=tuple(pre["canvas"]), fr_iterations=pre["fr_iterations"])


def postprocess(state, cfg):

    pp = cfg["postprocess"]
    return run_postprocessing(state, iterations=pp["iterations"],
                              stepsize=pp["stepsize"], epsilon_ratio=pp["epsilon_ratio"])


def run_full_pipeline(gml_filepath, cfg):
    if not os.path.exists(gml_filepath):
        print(f"Error: File not found: {gml_filepath}")
        return

    G = load_gml(gml_filepath)
    delta = cfg["postprocess"]["delta"]
    init_state = make_initial_state(G, cfg)
    init_was_2d = not is_dimension_collapsed(init_state.positions)

    fr_c_count, fr_crossings = count_crossings(init_state, use_full_edges=True)
    pre_c_count, pre_crossings = count_crossings(init_state)

    print("\n--- Starting 1/4-SHPEDs Post-processing ---")
    opt_state = postprocess(init_state, cfg)

    metrics = evaluate(opt_state)
    if init_was_2d and metrics["is_collapsed"]:
        print("[warning] Layout collapsed after optimization!")

    print("\nVisualizing final results...")
    visualize_three_states(
        init_state, fr_c_count, fr_crossings,
        init_state, pre_c_count, pre_crossings,
        opt_state, metrics["stub_crossings"], metrics["stub_crossing_points"],
        delta=delta,
    )


def run_batch_pipeline(cfg):
    pp = cfg["postprocess"]
    batch = cfg["batch"]
    dataset_name = batch["dataset"]
    dataset_dir = os.path.join(_HERE, batch["dataset_paths"][dataset_name])
    log_filename = os.path.normpath(os.path.join(_HERE, batch["output_file_path"]))
    gml_files = glob.glob(os.path.join(dataset_dir, '*.gml'))
    collapsed_graphs = []

    if not gml_files:
        print(f"Error: no .gml files found in {dataset_dir}")
        return

    graph_img_dir = os.path.join(_HERE, 'graph_img', dataset_name)
    os.makedirs(graph_img_dir, exist_ok=True)

    print(f"Found {len(gml_files)} graphs, starting batch run...")
    os.makedirs(os.path.dirname(log_filename), exist_ok=True)

    with open(log_filename, mode='w', newline='', encoding='utf-8') as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["Filename", "Nodes", "Edges",
                         "FR_Full_Crossings", "FR_Stub_Crossings",
                         "Opt_Crossings", "Is_Collapsed"])

        for file_path in gml_files:
            filename = os.path.basename(file_path)
            try:
                G = load_gml(file_path)

                init_state = make_initial_state(G, cfg)
                init_was_2d = not is_dimension_collapsed(init_state.positions)

                fr_full_c, fr_crossings = count_crossings(init_state, use_full_edges=True)
                fr_stub_c, pre_crossings = count_crossings(init_state)

                opt_state = postprocess(init_state, cfg)

                metrics = evaluate(opt_state)
                opt_c = metrics["stub_crossings"]
                regression_collapsed = init_was_2d and metrics["is_collapsed"]

                stem = os.path.splitext(filename)[0]
                save_path = os.path.join(graph_img_dir, f"{stem}.png")
                visualize_three_states(
                    init_state, fr_full_c, fr_crossings,
                    init_state, fr_stub_c, pre_crossings,
                    opt_state, opt_c, metrics["stub_crossing_points"],
                    delta=pp["delta"],
                    save_path=save_path,
                )

                if regression_collapsed:
                    collapsed_graphs.append(filename)
                    print(f"[warning] {filename} collapsed!")
                else:
                    print(f"Done: {filename} | FR full: {fr_full_c} "
                          f"| FR stub: {fr_stub_c} | opt: {opt_c}")

                writer.writerow([filename, len(G.nodes), len(G.edges),
                                 fr_full_c, fr_stub_c, opt_c,
                                 regression_collapsed])

            except Exception as e:
                print(f"[error] {filename}: {e}")

    print(f"\nBatch done. Results saved to {log_filename}")

    if collapsed_graphs:
        print(f"\n{len(collapsed_graphs)} collapsed graphs:")
        for name in collapsed_graphs:
            print(f"  - {name}")
    else:
        print("\nNo collapsed graphs detected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1/4-SHPEDs layout pipeline")
    parser.add_argument("gml", nargs="?", help="single .gml file to run and visualize")
    parser.add_argument("--batch", action="store_true",
                        help="run every .gml in the dataset set in config.json")
    parser.add_argument("--config", default=None, help="path to config.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.batch:
        run_batch_pipeline(cfg)
    elif args.gml:
        run_full_pipeline(args.gml, cfg)
    else:
        parser.error("give a .gml file or --batch")
