"""Download public fraud detection datasets.

Requires the Kaggle CLI to be configured with API credentials.
See: https://github.com/Kaggle/kaggle-api#api-credentials

Datasets:
  1. Sparkov Simulated Credit Card Transactions (~1.8M rows)
  2. IEEE-CIS Fraud Detection (~590K rows)
  3. PaySim Mobile Money (~6.3M rows)
  4. ULB Credit Card Fraud (~284K rows)

Usage:
    python data/download_datasets.py --dataset sparkov
    python data/download_datasets.py --dataset all
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent


DATASETS = {
    "sparkov": {
        "source": "kaggle",
        "command": "kaggle datasets download -d kartik2112/fraud-detection",
        "description": "Sparkov Simulated Credit Card Transactions (~1.8M txns)",
        "files": ["fraudTrain.csv", "fraudTest.csv"],
    },
    "ieee-cis": {
        "source": "kaggle",
        "command": "kaggle competitions download -c ieee-fraud-detection",
        "description": "IEEE-CIS Fraud Detection (~590K txns)",
        "files": ["train_transaction.csv", "train_identity.csv"],
    },
    "paysim": {
        "source": "kaggle",
        "command": "kaggle datasets download -d ealaxi/paysim1",
        "description": "PaySim Mobile Money Simulation (~6.3M txns)",
        "files": ["PS_20174392719_1491204439457_log.csv"],
    },
    "ulb": {
        "source": "kaggle",
        "command": "kaggle datasets download -d mlg-ulb/creditcardfraud",
        "description": "ULB Credit Card Fraud (PCA-transformed, ~284K txns)",
        "files": ["creditcard.csv"],
    },
}


def download_dataset(name: str) -> None:
    """Download and extract a dataset."""
    if name not in DATASETS:
        print(f"Unknown dataset: {name}. Available: {list(DATASETS.keys())}")
        sys.exit(1)

    ds = DATASETS[name]
    print(f"\n📦 Downloading: {ds['description']}")
    print(f"   Command: {ds['command']}")

    target_dir = DATA_DIR / name
    target_dir.mkdir(exist_ok=True)

    try:
        subprocess.run(
            ds["command"].split() + ["-p", str(target_dir), "--unzip"],
            check=True,
        )
        print(f"✅ Downloaded to {target_dir}/")

        # For Sparkov, copy to expected location
        if name == "sparkov":
            for fname in ["fraudTrain.csv", "fraudTest.csv"]:
                src = target_dir / fname
                dst = DATA_DIR / fname
                if src.exists() and not dst.exists():
                    os.symlink(src, dst)
                    print(f"   Linked {dst}")

    except FileNotFoundError:
        print("❌ Kaggle CLI not found. Install it with: pip install kaggle")
        print("   Then configure credentials: https://github.com/Kaggle/kaggle-api#api-credentials")
    except subprocess.CalledProcessError as e:
        print(f"❌ Download failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download fraud detection datasets")
    parser.add_argument(
        "--dataset", "-d",
        choices=list(DATASETS.keys()) + ["all"],
        default="sparkov",
        help="Which dataset to download",
    )
    args = parser.parse_args()

    if args.dataset == "all":
        for name in DATASETS:
            download_dataset(name)
    else:
        download_dataset(args.dataset)

    print("\n📊 Available datasets:")
    for name, ds in DATASETS.items():
        status = "✅" if any((DATA_DIR / name / f).exists() for f in ds["files"]) else "❌"
        print(f"   {status} {name}: {ds['description']}")


if __name__ == "__main__":
    main()
