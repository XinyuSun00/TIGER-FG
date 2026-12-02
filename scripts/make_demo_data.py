"""Generate synthetic geometric objects for offline execution checks."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/demo")
    args = parser.parse_args()
    root = Path(args.output)
    (root / "images").mkdir(parents=True, exist_ok=True)
    colors = ["red", "blue", "green", "orange", "purple", "brown", "pink", "teal"]
    train, gallery, queries = [], [], []
    for i, color in enumerate(colors):
        image = Image.new("RGB", (80, 64), "white")
        draw = ImageDraw.Draw(image)
        box = [12 + i % 3, 8, 56 + i % 3, 56]
        if i % 2:
            draw.ellipse(box, fill=color)
        else:
            draw.rectangle(box, fill=color)
        name = f"images/object_{i}.png"
        image.save(root / name)
        title = f"{color} {'circle' if i % 2 else 'rectangle'}"
        train.append({"query_path": name, "query_box": box, "item_path": name,
                      "item_box": box, "item_title": title, "category": f"category_{i}"})
        gallery.append({"id": str(i), "item_path": name, "item_title": title})
        queries.append({"id": str(i), "query_path": name, "query_box": box,
                        "positive_ids": [str(i)]})
    for name, rows in [("train.jsonl", train), ("gallery.jsonl", gallery), ("queries.jsonl", queries)]:
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"Generated {len(train)} synthetic pairs")


if __name__ == "__main__":
    main()
