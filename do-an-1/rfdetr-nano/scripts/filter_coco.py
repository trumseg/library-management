"""Filter COCO annotations; preserve original category IDs and file names."""
import argparse
import json
from collections import Counter
from pathlib import Path

CLASSES = ("person", "motorcycle", "car", "cell phone", "tv")

def filter_dataset(data, keep_empty=False):
    categories = [c for c in data["categories"] if c["name"] in CLASSES]
    missing = set(CLASSES) - {c["name"] for c in categories}
    if missing:
        raise ValueError(f"Missing COCO categories: {sorted(missing)}")
    ids = {c["id"] for c in categories}
    annotations = [a for a in data["annotations"] if a["category_id"] in ids]
    image_ids = {im["id"] for im in data["images"]}
    if any(a["image_id"] not in image_ids for a in annotations):
        raise ValueError("Annotation references an unknown image_id")
    selected = {a["image_id"] for a in annotations}
    images = [im for im in data["images"] if keep_empty or im["id"] in selected]
    return {**data, "images": images, "annotations": annotations, "categories": categories}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep-empty", action="store_true", help="Keep images without the five target classes")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Output must differ from input")
    data = filter_dataset(json.loads(args.input.read_text(encoding="utf-8")), args.keep_empty)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    counts = Counter(a["category_id"] for a in data["annotations"])
    print(f"Images: {len(data['images'])}; annotations: {len(data['annotations'])}")
    for category in data["categories"]:
        print(category["id"], category["name"], counts[category["id"]])
    print("Original category IDs preserved. Images are not copied.")

if __name__ == "__main__":
    main()
