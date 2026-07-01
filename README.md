# FedAGV

Federated Meta-Learning for Rapid Adaptation of AGV Trajectory Planning.

FedAGV is a research project for trajectory prediction in Automated Guided Vehicle (AGV) systems. The main idea is to first learn a general AGV motion prior from multiple existing route/client datasets through federated meta-learning, and then quickly adapt the resulting Transformer-based foundation model to a new, unseen route with limited local data.

![AGV trajectory overview](assets/figures/agv_trajectory_overview.png)

## Research Summary

Modern logistics and smart manufacturing systems require AGVs to adapt quickly to new warehouse layouts, route variants, and production tasks. Although Transformer models are powerful sequence learners, they are data-hungry and can suffer from a severe cold-start problem when deployed on a new AGV route.

FedAGV addresses this problem with a two-stage workflow:

1. **Federated Meta-Learning / MMM pre-training**

   Multiple source clients train locally on their own AGV trajectory data using Masked Motion Modeling (MMM). The server aggregates model weights through federated averaging, so raw client data does not need to be centralized.

2. **Few-shot fine-tuning on an unseen route**

   The pre-trained foundation encoder is connected to an encoder-decoder navigator and fine-tuned on a target route. The navigator predicts future trajectory points and an EOS stop signal.

In the paper draft, FedAGV improves prediction performance over a from-scratch Transformer on the unseen target route. In the full-data setting, it reduces ADE by approximately **33.9%** and FDE by approximately **21.6%**. Across all data ratios, it reduces ADE by approximately **12.5%** and FDE by approximately **7.9%** on average.

## Project Structure

```text
FedAGV 2/
|-- data/
|   |-- raw/                 # Raw AGV route CSV data
|   `-- processed/           # Generated .pt/.pkl data artifacts
|-- checkpoints/             # Generated model weights
|-- results/                 # Experiment charts and configs
|-- assets/figures/          # Dataset and result visualizations
|-- tests/                   # Utility tests
|-- legacy/                  # Older prototypes kept for reference
|-- model.py                 # Current FoundationModel and navigator models
|-- preprocess_meta_learning.py
|-- preprocess_unseen_route.py
|-- FL_training.py           # Federated MMM pre-training
|-- ED_tune.py               # Encoder-decoder fine-tuning
|-- comparison_experiment.py
|-- comparison_experiment_full_finetune.py
`-- check_dataset_sizes.py
```

## Dataset

Raw route data is stored under `data/raw/`.

| File | Role | Rows | Columns |
| --- | --- | ---: | ---: |
| `data/raw/client1.csv` | Source client 1 for federated pre-training | 600 | 13 |
| `data/raw/client2.csv` | Source client 2 for federated pre-training | 1200 | 13 |
| `data/raw/client3.csv` | Source client 3 for federated pre-training | 1179 | 13 |
| `data/raw/out.csv` | Target unseen route for fine-tuning/evaluation | 4200 | 13 |
| `data/raw/local_data/*.csv` | Original high-dimensional AGV logs | 4885-16221 | 270 |

Processed artifacts are generated into `data/processed/`. They include client MMM tensors, fine-tuning samples, and scalers. These files can be regenerated from the raw CSV files and are ignored by default for future commits.

## Installation

Python 3.9+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version if you want GPU training. `FL_training.py` currently requires CUDA.

## Usage

If `data/processed/` is missing after a fresh clone, regenerate the target fine-tuning samples first:

```bash
python preprocess_unseen_route.py
```

Check processed dataset sizes:

```bash
python check_dataset_sizes.py
```

Run federated MMM pre-training:

```bash
python FL_training.py
```

Fine-tune the encoder-decoder navigator:

```bash
python ED_tune.py
```

Run comparison experiments:

```bash
python comparison_experiment.py
python comparison_experiment_full_finetune.py
```

Generate route visualizations:

```bash
python visualize_routes.py
```

## Main Components

- `model.py`: Defines the Transformer-based `FoundationModel`, the masked motion modeling loss, and the encoder-only / encoder-decoder AGV navigator architectures.
- `preprocess_meta_learning.py`: Converts source-client CSV files into sequence tensors for MMM pre-training.
- `preprocess_unseen_route.py`: Converts the target route CSV file into history/future samples for fine-tuning.
- `FL_training.py`: Runs federated MMM pre-training across the three source clients.
- `ED_tune.py`: Fine-tunes the encoder-decoder navigator on the unseen route.
- `comparison_experiment.py`: Compares the pre-trained model against a from-scratch baseline under different data ratios.
- `comparison_experiment_full_finetune.py`: Runs the same comparison while allowing full model fine-tuning.

## Open-Source Notes

- `checkpoints/` and large generated experiment artifacts should usually be shared through Git LFS, GitHub Releases, or an external artifact store.
- `data/raw/` contains the CSV inputs used to reproduce the workflow. Before publishing publicly, confirm that these files do not contain private industrial information.
- PyTorch and pickle artifacts can execute code when loaded. Only load checkpoints and processed data from trusted sources.
- Existing scaler pickle files may show a scikit-learn version warning if loaded with a newer version. Regenerate `data/processed/` from `data/raw/` for the cleanest reproduction.
- No license has been selected yet. Add a `LICENSE` file before publishing if you want others to legally reuse the code.

## Citation

```bibtex
@inproceedings{chen2025fedagv,
  title = {FedAGV: Federated Meta-Learning for Rapid Adaptation of AGV Trajectory Planning},
  author = {Chen, Pi-Wei and Sharma, Naveen and Cupek, Rafal and Drewniak, Marek and Chen, Zih-Ching and Lin, Jerry Chun-Wei},
  year = {2025},
  booktitle = {Proceedings of the FLEdge-AI 2025 Workshop on Federated Learning and Edge AI}
}
```
