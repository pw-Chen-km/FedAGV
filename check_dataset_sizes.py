from pathlib import Path
import pickle

import torch


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_artifact(file_path: Path):
    """Load project data artifacts saved either by torch.save or pickle.dump."""
    if file_path.suffix == ".pkl":
        with open(file_path, "rb") as f:
            return pickle.load(f)

    try:
        return torch.load(file_path, map_location="cpu", weights_only=False)
    except Exception:
        with open(file_path, "rb") as f:
            return pickle.load(f)


def sample_count(data):
    if isinstance(data, dict) and "X_scaled" in data:
        return len(data["X_scaled"])
    if isinstance(data, dict) and "samples" in data:
        return len(data["samples"])
    if hasattr(data, "__len__"):
        return len(data)
    return "unknown"


def check_dataset_size(file_path: Path, dataset_name: str):
    try:
        data = load_artifact(file_path)
        return f"OK {dataset_name}: {sample_count(data)} samples"
    except Exception as exc:
        return f"ERROR {dataset_name}: {exc}"


def main():
    print("Dataset size report")
    print("=" * 50)

    datasets = [
        (PROCESSED_DATA_DIR / "client_1_data.pt", "Client 1"),
        (PROCESSED_DATA_DIR / "client_2_data.pt", "Client 2"),
        (PROCESSED_DATA_DIR / "client_3_data.pt", "Client 3"),
        (PROCESSED_DATA_DIR / "finetune_samples_out_with_eos.pt", "Fine-tune Samples"),
    ]

    total_samples = 0
    for file_path, name in datasets:
        if file_path.exists():
            data = load_artifact(file_path)
            count = sample_count(data)
            print(f"OK {name}: {count} samples")
            if isinstance(count, int):
                total_samples += count
        else:
            print(f"MISSING {name}: {file_path}")

    print("-" * 50)
    print(f"Total counted samples: {total_samples}")


if __name__ == "__main__":
    main()
