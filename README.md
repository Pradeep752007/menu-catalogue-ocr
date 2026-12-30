# Menu & Supplier Catalogue OCR Extractor

A standalone Python application that extracts business details and structured menu items or supplier catalogue products from PDF and image files.

## Features

- Extract text from PDFs using pdfplumber.
- Extract text from images using Tesseract OCR.
- Support scanned PDF OCR fallback.
- Extract business names, phone numbers, OCR-normalized email addresses and addresses.
- Infer business categories and associated services.
- Classify listings as COMPLETE_LISTING or PARTIAL_OUTREACH.
- Improve blurred image readability through grayscale conversion, resizing, contrast enhancement and sharpening.
- Extract menu items and supplier products with prices and categories.
- Detect and extract multiple businesses from a single image.
- Detect separate advertisement regions using image borders and layout segmentation.
- Save individual business JSON files and a combined JSON result.
- Support mockable OCR for testing without running Tesseract.
- Handle missing prices, unreadable images and unsupported files gracefully.

## Project Structure

menu-catalogue-ocr/
+-- menu_catalogue_ocr.py
+-- cli.py
+-- requirements.txt
+-- README.md
+-- tests/
    +-- test_menu_catalogue_ocr.py

## Installation

Create and activate a virtual environment:

    python -m venv venv

Windows:

    .\venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

Install the Tesseract OCR executable separately and ensure it is accessible through PATH.

## Usage

Extract a restaurant menu:

    python cli.py menu.pdf

Extract a supplier catalogue:

    python cli.py supplier.png --type PRODUCT

Extract multiple businesses from one image:

    python cli.py advertisements.png --multi

Extract multiple businesses as products:

    python cli.py catalogue.png --type PRODUCT --multi

Specify an output directory:

    python cli.py advertisements.png --multi --output results

The multi-business mode saves each detected business as a separate JSON file and also creates all_businesses.json.

Supported image formats include PNG, JPG, JPEG, TIFF and BMP.

## Python Usage

    from menu_catalogue_ocr import extract_catalogue

    result = extract_catalogue(
        "menu.pdf",
        item_type="MENU_ITEM"
    )

    print(result)

For multiple businesses:

    from menu_catalogue_ocr import extract_multi_catalogue

    result = extract_multi_catalogue(
        "advertisements.png",
        item_type="PRODUCT"
    )

    print(result)

## Output Schema

    {
        "business": {
            "business_name": "Restaurant Name",
            "phone": "9876543210",
            "address": "Chennai",
            "email": "example@gmail.com",
            "business_category": "Food / Hospitality",
            "services": ["Food Services"],
            "completeness_tier": "COMPLETE_LISTING"
        },
        "items": [
            {
                "item_type": "MENU_ITEM",
                "item_name": "Paneer Tikka",
                "description": null,
                "price": 200,
                "currency": "INR",
                "section_category": "Starters"
            }
        ]
    }

## Testing

Run the complete test suite from the repository root. The suite covers business metadata, OCR email normalization, completeness classification, blurred image preprocessing, multi-ad segmentation, PDF extraction and error handling:

    python -m pytest -v

## Technologies

- Python
- pdfplumber
- pytesseract
- Tesseract OCR
- Pillow
- OpenCV
- NumPy
- unittest
