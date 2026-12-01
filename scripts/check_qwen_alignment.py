
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "embeddings" / "qwen-speaker"

NPZ_PATH = DATA_DIR / "speaker_prototypes.npz"
SPLIT_PATH = DATA_DIR / "split.json"


def main():
    with np.load(NPZ_PATH, allow_pickle=False) as data:
        npz_keys = [str(key) for key in data["keys"]]
        embeddings = data["emb"]

        print("NPZ entries:", len(npz_keys))
        print("Embedding shape:", embeddings.shape)

        if embeddings.shape != (len(npz_keys), 2048):
            raise ValueError("Invalid embedding shape")

        if not np.isfinite(embeddings).all():
            raise ValueError("Non-finite embeddings detected")

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    split_char_uids = [
        str(record["char_uid"])
        for record in records
    ]

    prototype_keys = [
        str(record["prototype_key"])
        for record in records
    ]

    npz_set = set(npz_keys)
    split_set = set(split_char_uids)

    missing = sorted(split_set - npz_set)
    extra = sorted(npz_set - split_set)

    print("\n=== CHARACTER ALIGNMENT ===")
    print("NPZ entries:", len(npz_keys))
    print("Split records:", len(records))
    print("Unique NPZ keys:", len(npz_set))
    print("Unique split character UIDs:", len(split_set))
    print("Unique prototype keys:", len(set(prototype_keys)))
    print("Missing character UIDs:", len(missing))
    print("Extra NPZ character UIDs:", len(extra))

    if missing:
        print("\nMissing character UIDs:")
        for uid in missing[:10]:
            print(" ", uid)

    if extra:
        print("\nExtra NPZ character UIDs:")
        for uid in extra[:10]:
            print(" ", uid)

    passed = (
        len(npz_keys) == len(records)
        and len(npz_set) == len(npz_keys)
        and len(split_set) == len(records)
        and len(set(prototype_keys)) == len(records)
        and not missing
        and not extra
    )

    print("\nSTATUS:", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
