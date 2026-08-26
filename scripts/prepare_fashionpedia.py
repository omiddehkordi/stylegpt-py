"""Convert Fashionpedia's COCO-style instance annotations into WearNex's
`<category>/<image>.jpg` training layout (see `ClothingDataset.from_folder`).

Fashionpedia photos are multi-garment (a photo tagged "shirt" may also
contain pants and shoes, each with its own segmentation mask), so this
crops out each individual garment *instance* using its bounding box
rather than copying whole photos — one photo becomes N per-garment
crops, one per annotated instance.

Requires `instances_attributes_train2020.json` (or the val equivalent),
downloaded separately from https://github.com/cvdfoundation/fashionpedia
alongside the image archives — it is not bundled in train2020.zip.

Usage:
    python scripts/prepare_fashionpedia.py \
        --annotations path/to/instances_attributes_train2020.json \
        --images-dir data/raw/classification/train \
        --output-dir data/processed/catalog
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from wearnex.config import CLOTHING_CATEGORIES, PROCESSED_DIR, RAW_DIR

# Fashionpedia's 46 categories, by id. Values of `None` are deliberately
# excluded rather than force-mapped:
#   - ids 27-45 are garment *parts* (collar, sleeve, zipper, sequin, ...)
#     annotated as sub-regions of a garment, not standalone items — a
#     crop of just a zipper isn't a classifiable clothing photo.
#   - a few main categories (vest, jumpsuit, cape, tights/stockings)
#     don't map cleanly onto any existing `CLOTHING_CATEGORIES` entry;
#     forcing them into the nearest bucket would mislabel real examples,
#     so they're dropped instead. Extend `CLOTHING_CATEGORIES` and this
#     mapping together if you want to keep them.
FASHIONPEDIA_TO_WEARNEX: dict[str, str | None] = {
    # These four all collapse to "top": Fashionpedia's own categories
    # already blur shirt/t-shirt/sweater boundaries (a sweatshirt is
    # bucketed with t-shirts, a cardigan with sweaters), and a model
    # trained on the three-way split confused them heavily in practice
    # (see CLOTHING_CATEGORIES in config.py).
    "shirt, blouse": "top",
    "top, t-shirt, sweatshirt": "top",
    "sweater": "top",
    "cardigan": "top",
    "jacket": "jacket",
    "vest": None,
    "pants": "pants",
    "shorts": "shorts",
    "skirt": "skirt",
    "coat": "coat",
    "dress": "dress",
    "jumpsuit": None,
    "cape": None,
    "glasses": "accessory",
    "hat": "hat",
    "headband, head covering, hair accessory": "accessory",
    "tie": "accessory",
    "glove": "accessory",
    "watch": "accessory",
    "belt": "accessory",
    "leg warmer": "accessory",
    "tights, stockings": None,
    "sock": "accessory",
    "shoe": "shoes",
    "bag, wallet": "bag",
    "scarf": "accessory",
    "umbrella": "accessory",
    # 27-45: garment parts/embellishments (hood, collar, lapel, epaulette,
    # sleeve, pocket, neckline, buckle, zipper, applique, bead, bow,
    # flower, fringe, ribbon, rivet, ruffle, sequin, tassel) are not
    # listed here and fall through the `.get(..., None)` default below.
}

assert all(v is None or v in CLOTHING_CATEGORIES for v in FASHIONPEDIA_TO_WEARNEX.values()), (
    "FASHIONPEDIA_TO_WEARNEX has a target category not in CLOTHING_CATEGORIES"
)

MIN_CROP_SIZE = 24  # px; drop degenerate/near-empty boxes rather than train on noise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, required=True, help="Path to instances_attributes_*2020.json")
    parser.add_argument("--images-dir", type=Path, default=RAW_DIR / "classification" / "train")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "catalog")
    parser.add_argument("--min-size", type=int, default=MIN_CROP_SIZE, help="Minimum crop width/height in pixels")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N annotations (for a quick smoke test)")
    args = parser.parse_args()

    if not args.annotations.exists():
        raise SystemExit(
            f"Annotation file not found: {args.annotations}\n"
            "Download instances_attributes_train2020.json from "
            "https://github.com/cvdfoundation/fashionpedia (separate from the image zips)."
        )

    with open(args.annotations) as f:
        coco = json.load(f)

    category_names = {c["id"]: c["name"] for c in coco["categories"]}
    image_files = {img["id"]: img["file_name"] for img in coco["images"]}

    annotations = coco["annotations"]
    if args.limit:
        annotations = annotations[: args.limit]

    # Fashionpedia photos are multi-garment -- group by image_id so each
    # source photo is opened and decoded once, not once per annotation.
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in annotations:
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    kept = Counter()
    skipped_unmapped = Counter()
    skipped_missing_file = 0
    skipped_tiny = 0

    for image_id, anns in tqdm(annotations_by_image.items(), desc="cropping images"):
        file_name = image_files.get(image_id)
        image_path = args.images_dir / file_name if file_name else None
        if image_path is None or not image_path.exists():
            skipped_missing_file += len(anns)
            continue

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            for ann in anns:
                fp_name = category_names.get(ann["category_id"])
                wearnex_category = FASHIONPEDIA_TO_WEARNEX.get(fp_name)
                if wearnex_category is None:
                    skipped_unmapped[fp_name] += 1
                    continue

                x, y, w, h = ann["bbox"]
                if w < args.min_size or h < args.min_size:
                    skipped_tiny += 1
                    continue

                left, top = max(0, int(x)), max(0, int(y))
                right, bottom = min(img.width, int(x + w)), min(img.height, int(y + h))
                crop = img.crop((left, top, right, bottom))

                out_dir = args.output_dir / wearnex_category
                out_dir.mkdir(parents=True, exist_ok=True)
                crop.save(out_dir / f"{image_id}_{ann['id']}.jpg")
                kept[wearnex_category] += 1

    print("\nKept per category:")
    for category, count in sorted(kept.items()):
        print(f"  {category:12s} {count}")
    print(f"\nSkipped (unmapped Fashionpedia category): {sum(skipped_unmapped.values())}")
    for fp_name, count in skipped_unmapped.most_common():
        print(f"  {fp_name!r:45s} {count}")
    print(f"Skipped (source image not found): {skipped_missing_file}")
    print(f"Skipped (crop below --min-size): {skipped_tiny}")
    print(f"\nWrote {sum(kept.values())} crops to {args.output_dir}")


if __name__ == "__main__":
    main()
