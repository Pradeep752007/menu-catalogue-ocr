
import re
from pathlib import Path

import pdfplumber
import pytesseract
from PIL import Image


def extract_pdf_text(file_path):
    """Extract text from a PDF using pdfplumber."""
    text = []

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text.append(page.extract_text() or "")

    return "\n".join(text).strip()


def extract_image_text(file_path, ocr_callable=None):
    """Extract image text using an injectable OCR function."""
    image = Image.open(file_path)

    if ocr_callable:
        return ocr_callable(image) or ""

    return pytesseract.image_to_string(image) or ""


def extract_text(file_path, ocr_callable=None):
    """Extract text from PDF or image."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    try:
        if extension == ".pdf":
            text = extract_pdf_text(path)

            # Fallback hook for scanned/image-only PDFs.
            if not text.strip() and ocr_callable:
                return ocr_callable(path) or ""

            return text

        elif extension in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
            return extract_image_text(path, ocr_callable)

        else:
            raise ValueError("Unsupported file format")

    except Exception as error:
        if isinstance(error, (FileNotFoundError, ValueError)):
            raise
        return ""


def extract_business_details(text):
    """Extract basic business metadata."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    phone_match = re.search(
        r"(?:\+?\d{1,3}[-.\s]?)?(?:\d[-.\s]?){10,12}",
        text
    )

    email_match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text
    )

    address = None
    for line in lines:
        if re.search(r"\b(address|street|road|nagar|chennai|city|pin)\b", line, re.I):
            address = line
            break

    business_name = lines[0] if lines else None

    return {
        "business_name": business_name,
        "phone": phone_match.group(0).strip() if phone_match else None,
        "address": address,
        "email": email_match.group(0) if email_match else None
    }


def extract_items(text, item_type="MENU_ITEM"):
    """Extract catalogue/menu items and their prices."""
    items = []
    category = None

    price_pattern = re.compile(
        r"(?:₹|Rs\.?|INR)?\s*(\d+(?:\.\d{1,2})?)\s*$",
        re.IGNORECASE
    )

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        price_match = price_pattern.search(line)

        if not price_match:
            # Treat short uppercase lines as possible section headings.
            if len(line) < 40 and line.isupper():
                category = line.title()
            continue

        price = float(price_match.group(1))

        if price.is_integer():
            price = int(price)

        item_name = line[:price_match.start()].strip(" -:|.")

        if not item_name:
            continue

        items.append({
            "item_type": item_type,
            "item_name": item_name,
            "description": None,
            "price": price,
            "currency": "INR",
            "section_category": category
        })

    return items


def extract_image_text(file_path, ocr_callable=None):
    """Extract image text using an injectable OCR function."""
    with open(file_path, "rb") as image_file:
        with Image.open(image_file) as image:
            image.load()

            if ocr_callable:
                return ocr_callable(image) or ""

            return pytesseract.image_to_string(image) or ""
def extract_catalogue(file_path, item_type="MENU_ITEM", ocr_callable=None):
    """Extract business details and catalogue items as JSON-ready data."""
    try:
        text = extract_text(file_path, ocr_callable)

        return {
            "business": extract_business_details(text),
            "items": extract_items(text, item_type)
        }

    except (FileNotFoundError, ValueError):
        raise

    except Exception:
        return {
            "business": {
                "business_name": None,
                "phone": None,
                "address": None,
                "email": None
            },
            "items": []
        }