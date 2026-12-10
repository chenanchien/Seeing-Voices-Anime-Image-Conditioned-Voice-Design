import argparse
import json
from pathlib import Path
from src.methods.m2.v7_data import prepare_data_v7


def main():
    parser = argparse.ArgumentParser(description="Prepare audited per-clip V7 data")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("data/m2-v7"))
    args = parser.parse_args()
    audit = prepare_data_v7(args.root, args.output_dir)
    print(json.dumps(audit["splits"], indent=2))


if __name__ == "__main__":
    main()
