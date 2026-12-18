"""Map an existing DiffGui index split to stable PDB sample identifiers.

Only load trusted pickle, PyTorch and LMDB artifacts. No random split is
created implicitly: published comparisons must supply the original split.
"""
import argparse
import json
import pickle
from pathlib import Path

import lmdb
import torch

import sys
sys.path.append(".")
from utils.phore_data import AncPhoreDataset as JointDataset, load_splits


def sample_id(record):
    if record.get("sample_id"):
        return str(record["sample_id"])
    filename = record.get("ligand_filename")
    if not filename:
        raise ValueError("Baseline record has neither sample_id nor ligand_filename")
    name = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
    identifier = name[:4]
    if len(identifier) != 4 or not identifier.isalnum():
        raise ValueError("Cannot identify PDB sample from " + name)
    return identifier


def import_baseline(split_path, baseline_lmdb, current_lmdb, output_path):
    source_split = torch.load(split_path, map_location="cpu", weights_only=False)
    if not isinstance(source_split, dict):
        raise ValueError("Baseline split must be a dict of train/val/test indices")
    dataset = JointDataset(current_lmdb)
    available = set(dataset.sample_ids)
    env = lmdb.open(str(baseline_lmdb), subdir=False, readonly=True,
                    lock=False, create=False, readahead=False)
    mapped, removed = {}, {}
    try:
        with env.begin() as transaction:
            # DiffGui indexes records in LMDB cursor (lexicographic) order.
            keys = list(transaction.cursor().iternext(values=False))
            for group in ("train", "val", "test"):
                if group not in source_split:
                    raise ValueError("Missing baseline split group: " + group)
                mapped[group], removed[group] = [], []
                for index in source_split[group]:
                    index = int(index)
                    if not 0 <= index < len(keys):
                        raise ValueError(f"Baseline {group} index out of range: {index}")
                    record = pickle.loads(transaction.get(keys[index]))
                    identifier = sample_id(record)
                    target = mapped[group] if identifier in available else removed[group]
                    target.append(identifier)
    finally:
        env.close()
    # Check before writing so invalid or overlapping source splits are rejected.
    seen = set()
    for group, identifiers in mapped.items():
        if len(identifiers) != len(set(identifiers)) or seen.intersection(identifiers):
            raise ValueError("Duplicate or overlapping sample identifiers in " + group)
        seen.update(identifiers)
    if not mapped["train"] or not mapped["val"]:
        raise ValueError("Mapped training and validation groups must be nonempty")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing split: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(mapped, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    load_splits(output, available)
    report = {
        "baseline_split": str(Path(split_path).resolve()),
        "baseline_lmdb": str(Path(baseline_lmdb).resolve()),
        "current_dataset_fingerprint": dataset.source_fingerprint,
        "retained_counts": {k: len(v) for k, v in mapped.items()},
        "missing_from_current_dataset": removed,
        "unused_current_sample_count": len(available - seen),
    }
    output.with_suffix(".mapping.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-split", type=Path, required=True)
    parser.add_argument("--baseline-lmdb", type=Path, required=True)
    parser.add_argument("--lmdb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(import_baseline(args.baseline_split, args.baseline_lmdb,
                                    args.lmdb, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
