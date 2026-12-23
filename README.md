
# Menu & Supplier Catalogue OCR Extractor

A standalone Python service that extracts business details and structured menu or supplier catalogue items from PDF and image files.

## Features

- PDF text extraction using pdfplumber.
- Image OCR using pytesseract.
- Mockable OCR adapter for testing without Tesseract.
- Business metadata extraction.
- Menu and supplier product parsing.
- JSON output.
- Graceful handling of missing prices and unreadable files.

## Project Structure

menu-catalogue-ocr/
├── menu_catalogue_ocr.py
├── cli.py
├── requirements.txt
├── README.md
└── tests/
    └── test_menu_catalogue_ocr.py

## Installation

Create and activate a virtual environment:

    python -m venv venv

Windows:

    .\venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

For actual image OCR, install the Tesseract OCR executable and configure its PATH.

## Usage

Extract a restaurant menu:

    python cli.py menu.pdf

Extract a supplier catalogue:

    python cli.py supplier.png --type PRODUCT

Supported image formats:

- PNG
- JPG
- JPEG
- TIFF
- BMP

## Python Usage

    from menu_catalogue_ocr import extract_catalogue

    result = extract_catalogue(
        "menu.pdf",
        item_type="MENU_ITEM"
    )

    print(result)

## Output Schema

    {
        "business": {
            "business_name": "Restaurant Name",
            "phone": "9876543210",
            "address": "Chennai",
            "email": "example@gmail.com"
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

Run:

    python -m unittest tests/test_menu_catalogue_ocr.py -v

## Technologies

- Python
- pdfplumber
- pytesseract
- Pillow
- unittest
