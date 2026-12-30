import re
import unicodedata
import os
import tempfile
import logging
from pathlib import Path
from string import digits

import pdfplumber
import pytesseract
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

import cv2
import numpy as np


def detect_ad_regions(file_path):
    """Detect likely advertisement rectangles from image layout."""
    image = cv2.imread(str(file_path))

    if image is None:
        return []

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Threshold and close small gaps in advertisement borders.
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 11
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (15, 15)
    )
    connected = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    regions = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h

        if (
            w >= width * 0.15
            and h >= height * 0.06
            and area >= width * height * 0.015
        ):
            regions.append((x, y, x + w, y + h))

    # Remove duplicate or nested rectangles.
    filtered = []

    for region in sorted(
        regions,
        key=lambda r: (r[2] - r[0]) * (r[3] - r[1]),
        reverse=True
    ):
        x1, y1, x2, y2 = region
        duplicate = False

        for existing in filtered:
            ex1, ey1, ex2, ey2 = existing

            intersection = max(0, min(x2, ex2) - max(x1, ex1)) * \
                           max(0, min(y2, ey2) - max(y1, ey1))

            smaller_area = min(
                (x2 - x1) * (y2 - y1),
                (ex2 - ex1) * (ey2 - ey1)
            )

            if smaller_area and intersection / smaller_area > 0.80:
                duplicate = True
                break

        if not duplicate:
            filtered.append(region)

    return sorted(filtered, key=lambda r: (r[1], r[0]))



# ---------------- IMAGE PREPROCESSING ----------------


def preprocess_image(file_path):
    """Create an enhanced temporary image without modifying the original."""
    file_path = Path(file_path)
    fd, temp_name = tempfile.mkstemp(suffix="_enhanced.png")
    os.close(fd)
    output_path = Path(temp_name)

    try:
        with Image.open(file_path) as image:
            image = image.convert("L")
            image = image.resize((image.width * 2, image.height * 2))
            image = ImageOps.autocontrast(image)
            image = ImageEnhance.Contrast(image).enhance(1.5)
            image = image.filter(
                ImageFilter.UnsharpMask(radius=2, percent=125, threshold=3)
            )
            image.save(output_path)
        return output_path
    except Exception:
        output_path.unlink(missing_ok=True)
        raise






def segment_image_regions(image_path, min_gap=4, min_width=100, min_height=80):
    """
    Recursively split an image at whitespace gaps.
    Returns bounding boxes as (x, y, width, height).
    """
    import cv2
    import numpy as np

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove tiny isolated noise.
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    regions = []

    def find_gaps(projection, threshold, minimum_gap):
        gaps = []
        start = None

        for i, value in enumerate(projection):
            if value <= threshold:
                if start is None:
                    start = i
            else:
                if start is not None and i - start >= minimum_gap:
                    gaps.append((start, i))
                start = None

        if start is not None and len(projection) - start >= minimum_gap:
            gaps.append((start, len(projection)))

        return gaps

    def split(x, y, w, h):
        crop = binary[y:y + h, x:x + w]

        horizontal = np.sum(crop > 0, axis=1)
        vertical = np.sum(crop > 0, axis=0)

        h_gaps = find_gaps(
            horizontal,
            max(1, int(w * 0.003)),
            min_gap
        )

        v_gaps = find_gaps(
            vertical,
            max(1, int(h * 0.003)),
            min_gap
        )

        candidates = []

        for start, end in h_gaps:
            cut = (start + end) // 2

            if cut >= min_height and h - cut >= min_height:
                candidates.append((end - start, "horizontal", cut))

        for start, end in v_gaps:
            cut = (start + end) // 2

            if cut >= min_width and w - cut >= min_width:
                candidates.append((end - start, "vertical", cut))

        if not candidates:
            regions.append((x, y, w, h))
            return

        _, direction, cut = max(candidates, key=lambda item: item[0])

        if direction == "horizontal":
            split(x, y, w, cut)
            split(x, y + cut, w, h - cut)
        else:
            split(x, y, cut, h)
            split(x + cut, y, w - cut, h)

    split(0, 0, width, height)

    return sorted(regions, key=lambda box: (box[1], box[0]))






# ---------------- TEXT EXTRACTION ----------------

def extract_pdf_text(file_path):
    """Extract text from a PDF."""
    with pdfplumber.open(file_path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()



def extract_image_text(file_path, ocr_callable=None, lang="eng"):
    """Extract image text and always clean up the enhanced temporary image."""
    processed_path = preprocess_image(file_path)
    try:
        with Image.open(processed_path) as image:
            if ocr_callable:
                return ocr_callable(image) or ""
            return pytesseract.image_to_string(
                image, config=f"--psm 11", lang=lang
            ) or ""
    finally:
        processed_path.unlink(missing_ok=True)


def extract_text(file_path, ocr_callable=None, lang="eng"):
    """Extract text from digital/scanned PDFs or supported images."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = extract_pdf_text(path)
        if text.strip():
            return text

        if ocr_callable:
            return ocr_callable(path) or ""

        page_text = []
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    rendered = page.to_image(resolution=200).original
                    page_text.append(
                        pytesseract.image_to_string(
                            rendered, lang=lang, config="--psm 6"
                        ) or ""
                    )
        except Exception as exc:
            raise ValueError(
                f"Unable to render/OCR scanned PDF '{path}': {exc}"
            ) from exc
        return "\n".join(page_text).strip()

    if suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
        return extract_image_text(path, ocr_callable, lang)

    raise ValueError(f"Unsupported file format: {suffix}")

def extract_business_details(text):
    """Extract business metadata and outreach classification."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    phone = extract_valid_phone(text)

    if phone:
        phone = re.sub(r"\D", "", phone)

    email = extract_email(text)
    address = extract_address_candidate(text)
    business_name = identify_business_name(text) or (
        lines[0] if lines else None
    )

    business_category, services = infer_business_category(text)

    completeness_tier = determine_completeness(
        business_name, phone, email, address
    )

    return {
        "business_name": business_name,
        "phone": phone,
        "address": address,
        "email": email,
        "business_category": business_category,
        "services": services,
        "completeness_tier": completeness_tier
    }



# ---------------- ITEM EXTRACTION ----------------




def extract_items(text, item_type="MENU_ITEM"):
    """Extract likely catalogue items while filtering OCR noise."""
    items = []
    category = None
    seen = set()

    price_pattern = re.compile(
        r"(?:â‚¹|Rs\.?|INR)\s*(\d{1,7}(?:,\d{3})*(?:\.\d{1,2})?)\s*$",
        re.IGNORECASE
    )

    trailing_price = re.compile(
        r"^(.{3,}?)\s+(\d{1,6}(?:\.\d{1,2})?)\s*$"
    )

    phone_pattern = re.compile(
        r"(?<!\d)(?:\+?91[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\d)"
    )

    rejected_words = re.compile(
        r"\b(phone|mobile|contact|call|whatsapp|tel|"
        r"gpay|google pay|paytm|upi|payment|"
        r"tank no|plot no|survey no|"
        r"available|address|ground floor)\b",
        re.IGNORECASE
    )

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        if phone_pattern.search(line) or rejected_words.search(line):
            continue

        match = price_pattern.search(line)

        if match:
            item_name = line[:match.start()].strip(" -:|.")
            price_text = match.group(1)
        else:
            match = trailing_price.match(line)

            if not match:
                if (
                    len(line) < 40
                    and line.isupper()
                    and not re.search(r"\d", line)
                ):
                    category = line.title()
                continue

            item_name = match.group(1).strip(" -:|.")
            price_text = match.group(2)

        if not item_name or len(item_name) < 3:
            continue

        if rejected_words.search(item_name):
            continue

        if len(re.findall(r"[A-Za-z]", item_name)) < 3:
            continue

        # Reject suspiciously small OCR-generated prices.
        try:
            price = float(price_text.replace(",", ""))
        except ValueError:
            continue

        if price < 10 or price > 50000:
            continue

        if price.is_integer():
            price = int(price)

        key = (item_name.casefold(), price, item_type)

        if key in seen:
            continue

        seen.add(key)

        items.append({
            "item_type": item_type,
            "item_name": item_name,
            "description": None,
            "price": price,
            "currency": "INR",
            "section_category": category
        })

    return items


def identify_business_name(text):
    """Identify a business heading dynamically from OCR text."""
    excluded = re.compile(
        r"\b(phone|mobile|contact|whatsapp|email|address|"
        r"admission|available|open|closed|menu|price list)\b",
        re.I
    )
    for raw in text.splitlines():
        line = re.sub(r"^[^A-Za-z]+", "", raw).strip(" :-|,.")
        if not line or len(line) > 75 or len(line) < 3:
            continue
        if excluded.search(line) or extract_valid_phone(line):
            continue
        if re.search(r"@|\b\d{1,6}(?:\.\d{1,2})?\s*$", line):
            continue
        if len(re.findall(r"[A-Za-z]", line)) < 3:
            continue
        return line


def extract_valid_phone(text):
    """Extract a valid Indian phone number, normalizing Unicode digits."""
    normalized = "".join(
        str(unicodedata.digit(char)) if char.isdigit() else char
        for char in text
    )
    matches = re.findall(
        r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)",
        normalized
    )
    return matches[0] if matches else None


def extract_address_candidate(text):
    """Find address-like OCR lines using general Indian address patterns."""
    address_pattern = re.compile(
        r"\b(address|road|street|lane|floor|building|complex|"
        r"opposite|opp\.?|near|behind|beside|nagar|colony|"
        r"sector|phase|plot|avenue|cross|main road|"
        r"pin\s*code|pincode)\b|\b[1-9]\d{5}\b",
        re.I
    )
    candidates = []
    for raw_line in text.splitlines():
        line = raw_line.strip(" :-|,.")
        if len(line) < 7:
            continue
        if extract_valid_phone(line):
            continue
        if re.search(r"\b[A-Z0-9._%+-]+\s*@\s*[A-Z0-9.-]+", line, re.I):
            continue
        if address_pattern.search(line):
            candidates.append(line)
    unique_candidates = list(dict.fromkeys(candidates))
    return ", ".join(unique_candidates[:2]) or None


def extract_multi_catalogue(file_path, item_type="PRODUCT",
                            ocr_callable=None, lang="eng"):
    """Extract businesses from detected image regions without sample-specific crops."""
    image = Image.open(file_path).convert("RGB")
    regions = segment_image_regions(file_path)
    if not regions:
        regions = [(0, 0, image.width, image.height)]

    businesses = []
    for x, y, width, height in regions:
        crop = image.crop((x, y, x + width, y + height))
        if ocr_callable:
            text = ocr_callable(crop) or ""
        else:
            text6 = pytesseract.image_to_string(
                crop, config="--psm 6", lang=lang
            )
            text11 = pytesseract.image_to_string(
                crop, config="--psm 11", lang=lang
            )
            text = text6 + "\n" + text11

        if not text.strip():
            continue

        details = extract_business_details(text)
        phone = extract_valid_phone(text)

        if not phone and not ocr_callable:
            enlarged = crop.resize((crop.width * 3, crop.height * 3))
            retry_text = pytesseract.image_to_string(
                enlarged, config="--psm 11", lang=lang
            )
            phone = extract_valid_phone(retry_text)

        details["phone"] = re.sub(r"\D", "", phone) if phone else None
        details["address"] = (
            extract_address_candidate(text) or details.get("address")
        )
        details["business_name"] = identify_business_name(text)
        details["items"] = extract_items(text, item_type=item_type)
        details["item_type"] = item_type
        businesses.append(details)

    return {"businesses": businesses}

def extract_catalogue(file_path, item_type="MENU_ITEM", ocr_callable=None, lang="eng"):
    """Extract business details and catalogue items as JSON-ready data."""
    try:
        text = extract_text(file_path, ocr_callable, lang)

        return {
            "business": extract_business_details(text),
            "items": extract_items(text, item_type)
        }

    except (FileNotFoundError, ValueError):
        raise

    except Exception:
        logging.exception("Catalogue extraction failed for %s", file_path)
        return {
            "business": {
                "business_name": None,
                "phone": None,
                "address": None,
                "email": None,
                "business_category": None,
                "services": [],
                "completeness_tier": "PARTIAL_OUTREACH"
            },
            "items": []
        }

def extract_email(text):
    """Extract emails despite common OCR spacing and artifacts."""
    normalized = re.sub(
        r"\s*\[(?:at|dot)\]\s*|\s*\((?:at|dot)\)\s*|\s+(?:at|dot)\s+",
        lambda m: "@" if "at" in m.group(0).lower() else ".",
        text,
        flags=re.I
    )

    normalized = re.sub(r"\s*@\s*", "@", normalized)
    normalized = re.sub(r"\s*\.\s*", ".", normalized)

    match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        normalized
    )
    return match.group(0) if match else None


def infer_business_category(text):
    """Infer broad business category and services."""
    categories = [
        (r"tuition|coaching|academy|classes|education",
         "Tuition / Coaching", ["Tuition"]),
        (r"preschool|pre-school|kindergarten|nursery",
         "Education / Preschool", ["Preschool Education"]),
        (r"restaurant|cafe|food|hotel|catering",
         "Food / Hospitality", ["Food Services"]),
        (r"flower|florist",
         "Flower Shop", ["Flower Sales"]),
        (r"bird.?net|netting",
         "Safety / Netting", ["Net Installation"]),
        (r"mart|shop|store|collection",
         "Retail", ["Product Sales"]),
    ]

    for pattern, category, services in categories:
        if re.search(pattern, text, re.I):
            return category, services

    return "Other", []


def determine_completeness(business_name, phone, email, address):
    """Classify listing completeness for downstream outreach."""
    if business_name and (phone or email) and address:
        return "COMPLETE_LISTING"

    return "PARTIAL_OUTREACH"
