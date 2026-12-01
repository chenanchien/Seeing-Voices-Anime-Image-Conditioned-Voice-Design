"""Build portable prototype-only V6 data; no test statistics enter training."""
import argparse
import json
from pathlib import Path
from src.methods.m2.v6_data import prepare_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("data/m2-v6"))
    args = parser.parse_args()
    audit = prepare_data(args.root.resolve(), args.output_dir.resolve())
    print(json.dumps({"splits": audit["splits"], "excluded_characters": len(audit["exclusions"]),
                      "excluded_clips": len(audit["excluded_audio"])}, indent=2))


if __name__ == "__main__":
    main()
