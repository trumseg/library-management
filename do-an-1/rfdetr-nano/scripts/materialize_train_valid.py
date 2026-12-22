"""Rebuild the delivered COCO-5 train and validation directories from local COCO images."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPECTED = {"train": 16_000, "valid": 1_000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coco_root", type=Path, help="COCO directory containing train2017")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    manifest = json.loads((DATA / "dataset_summary.json").read_bytes())
    train2017 = args.coco_root / "train2017"
    targets = {}
    for split, expected_count in EXPECTED.items():
        annotation = gzip.decompress((DATA / f"{split}_annotations.coco.json.gz").read_bytes())
        assert hashlib.sha256(annotation).hexdigest() == manifest["splits"][split]["annotation_sha256"]
        names = [row["file_name"] for row in json.loads(annotation)["images"]]
        if len(names) != expected_count or len(set(names)) != expected_count:
            raise ValueError(f"Unexpected image count for {split}")
        if any(Path(name).name != name for name in names):
            raise ValueError(f"Invalid image filename in {split}")
        missing = [name for name in names if not (train2017 / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing for {split}, first: {missing[0]}")
        targets[split] = names, annotation

    args.output.mkdir(parents=True, exist_ok=False)
    for split, (names, annotation) in targets.items():
        folder = args.output / split
        folder.mkdir()
        for name in names:
            shutil.copy2(train2017 / name, folder / name)
        (folder / "_annotations.coco.json").write_bytes(annotation)
        print(f"{split} {len(names)} images")


if __name__ == "__main__":
    main()
