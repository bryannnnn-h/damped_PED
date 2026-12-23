# damped_PED

1/4-SHPEDs layout pipeline: random layout → Fruchterman–Reingold → convert edges to stubs → damped post-processing to reduce stub crossings.

## Damping factor

Each node move in the optimizer is scaled by a damping factor λ (`postprocess.stepsize`):

```
d' = 1/3 · λ · (|pq| − 4|pc|) + ε
```

λ = 1.0 is the undamped update from the original paper. The default here is **λ = 0.005**, which gave fewer stub crossings than λ = 1.0 in our runs.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# one graph, shows the three-stage figure
python run.py path/to/graph.gml

# every .gml in the dataset selected in config.json
python run.py --batch
```

Batch mode writes a CSV to `batch.output_file_path` and figures to `graph_img/<dataset>/`.

## Data

Datasets are not included. Put them under `Dataset/` (ignored by git) to match `batch.dataset_paths` in `config.json`, or change those paths.

## Layout

| File | Role |
|---|---|
| `run.py` | Entry point (single / batch) |
| `config.json` | Parameters for preprocessing, post-processing, batch |
| `preprocessing.py` | Random positions + FR layout |
| `initial_layout.py` | Builds the initial `GraphState` |
| `postprocess.py` | Runs the 1/4-SHPEDs optimizer on a copy of the state |
| `visualization.py` | Three-panel figure |
| `lib/` | Model, geometry, forces, optimizer, evaluation |
