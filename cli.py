
import argparse
import json
import re
from pathlib import Path

from menu_catalogue_ocr import (
    extract_catalogue,
    extract_multi_catalogue
)


def make_filename(name, index):
    """Create a safe filename from a business name."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()

    if not slug:
        slug = "business"

    return f"{index:02d}_{slug}.json"


def save_json(data, output_path):
    """Save data as formatted UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Menu and Supplier Catalogue OCR Extractor"
    )

    parser.add_argument("file", help="Path to PDF or image file")

    parser.add_argument(
        "--type",
        choices=["MENU_ITEM", "PRODUCT"],
        default="MENU_ITEM",
        help="Type of catalogue to extract"
    )

    parser.add_argument(
        "--multi",
        action="store_true",
        help="Extract multiple businesses from one file"
    )

    parser.add_argument(
        "--lang",
        default="eng",
        help="Tesseract OCR language, e.g. eng or eng+guj"
    )

    parser.add_argument(
        "--output",
        default="output",
        help="Directory where JSON files will be saved"
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.multi:
        result = extract_multi_catalogue(
            args.file,
            item_type=args.type,
            lang=args.lang
        )

        businesses = result.get("businesses", [])

        if not businesses:
            print("No businesses detected.")
            return

        # Save each business separately.
        for index, business in enumerate(businesses, start=1):
            business_name = business.get(
                "business_name",
                "business"
            )

            filename = make_filename(business_name, index)

            save_json(
                business,
                output_dir / filename
            )

            print(f"Saved: {output_dir / filename}")

        # Also save the complete combined result.
        save_json(
            result,
            output_dir / "all_businesses.json"
        )

        print("\nMULTI-BUSINESS EXTRACTION COMPLETE")
        print(f"Businesses detected: {len(businesses)}")
        print(f"Individual JSON files: {len(businesses)}")
        print(f"Output directory: {output_dir.resolve()}")

    else:
        result = extract_catalogue(
            args.file,
            item_type=args.type,
            lang=args.lang
        )

        save_json(
            result,
            output_dir / "catalogue.json"
        )

        print("EXTRACTION COMPLETE")
        print(f"Saved: {output_dir / 'catalogue.json'}")

    print("\nJSON OUTPUT:")
    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
