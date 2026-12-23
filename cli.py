
import argparse
import json

from menu_catalogue_ocr import extract_catalogue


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

    args = parser.parse_args()

    result = extract_catalogue(
        args.file,
        item_type=args.type
    )

    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
