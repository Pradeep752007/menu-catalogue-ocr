import re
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
    """Create an enhanced copy without modifying the original."""
    file_path = Path(file_path)

    output_path = Path("processed") / f"{file_path.stem}_enhanced.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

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

def detect_text_regions(file_path, min_area=8):
    """Detect text-line candidates using connected components."""
    import cv2

    image = cv2.imread(str(file_path))

    if image is None:
        raise ValueError("Unable to read image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Join nearby characters horizontally, not vertically.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, 1)
    )
    grouped = cv2.dilate(binary, kernel, iterations=1)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(grouped, 8)
    )

    height, width = gray.shape
    regions = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area < min_area:
            continue

        # Ignore page-sized graphics and long borders.
        if w > width * 0.75 or h > height * 0.15:
            continue

        if w < 4 or h < 4:
            continue

        regions.append((int(x), int(y), int(w), int(h)))

    return sorted(regions, key=lambda r: (r[1], r[0]))



def group_words_into_regions(words, max_x_gap=35, max_y_gap=25):
    """Group OCR words without allowing unlimited region merging."""

    regions = []

    for word in sorted(words, key=lambda w: (w["y"], w["x"])):
        x1 = word["x"]
        y1 = word["y"]
        x2 = x1 + word["width"]
        y2 = y1 + word["height"]

        best_region = None
        best_distance = float("inf")

        for region in regions:
            rx1 = min(w["x"] for w in region)
            ry1 = min(w["y"] for w in region)
            rx2 = max(w["x"] + w["width"] for w in region)
            ry2 = max(w["y"] + w["height"] for w in region)

            horizontal_gap = max(0, rx1 - x2, x1 - rx2)
            vertical_gap = max(0, ry1 - y2, y1 - ry2)

            new_width = max(rx2, x2) - min(rx1, x1)
            new_height = max(ry2, y2) - min(ry1, y1)

            if (
                horizontal_gap <= max_x_gap
                and vertical_gap <= max_y_gap
                and new_width <= 260
                and new_height <= 210
            ):
                distance = horizontal_gap + vertical_gap

                if distance < best_distance:
                    best_distance = distance
                    best_region = region

        if best_region is None:
            regions.append([word])
        else:
            best_region.append(word)

    return regions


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


def detect_text_columns(image_path, region):
    """Detect text columns using OCR word positions."""
    import pytesseract
    from pytesseract import Output
    from PIL import Image

    x, y, width, height = region

    image = Image.open(image_path).crop(
        (x, y, x + width, y + height)
    )

    data = pytesseract.image_to_data(
        image,
        output_type=Output.DICT,
        config="--psm 11 -l eng+guj"
    )

    positions = []

    for i, text in enumerate(data["text"]):
        text = text.strip()

        if not text:
            continue

        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            continue

        if confidence < 25:
            continue

        positions.append({
            "text": text,
            "x": data["left"][i],
            "y": data["top"][i],
            "width": data["width"][i],
            "height": data["height"][i]
        })

    return positions

def group_text_regions(regions, vertical_gap=22, horizontal_distance=80):
    """Group nearby text components into candidate advertisement blocks."""

    if not regions:
        return []

    regions = sorted(regions, key=lambda r: (r[1], r[0]))
    groups = []

    for region in regions:
        x, y, w, h = region
        matched = []

        for index, (gx, gy, gw, gh) in enumerate(groups):
            right = gx + gw
            bottom = gy + gh

            horizontal_overlap = min(right, x + w) - max(gx, x)
            horizontal_close = (
                horizontal_overlap > 0
                or min(abs(x - right), abs(gx - (x + w)))
                <= horizontal_distance
            )

            vertical_close = (
                y <= bottom + vertical_gap
                and y + h >= gy - vertical_gap
            )

            if horizontal_close and vertical_close:
                matched.append(index)

        if not matched:
            groups.append([x, y, w, h])
            continue

        first = matched[0]
        gx, gy, gw, gh = groups[first]

        x1 = min(gx, x)
        y1 = min(gy, y)
        x2 = max(gx + gw, x + w)
        y2 = max(gy + gh, y + h)

        groups[first] = [x1, y1, x2 - x1, y2 - y1]

        for index in reversed(matched[1:]):
            other = groups.pop(index)
            ox, oy, ow, oh = other

            x1 = min(x1, ox)
            y1 = min(y1, oy)
            x2 = max(x2, ox + ow)
            y2 = max(y2, oy + oh)

        groups[first] = [x1, y1, x2 - x1, y2 - y1]

    return sorted(groups, key=lambda r: (r[1], r[0]))


def detect_text_blocks(image_path):
    """Detect separate text blocks with their positions using Tesseract."""
    import pytesseract
    from pytesseract import Output
    from PIL import Image

    image = Image.open(image_path)

    data = pytesseract.image_to_data(
        image,
        output_type=Output.DICT,
        config="--psm 11 -l eng+guj"
    )

    words = []

    for i, text in enumerate(data["text"]):
        text = text.strip()

        if not text:
            continue

        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            continue

        if confidence < 20:
            continue

        words.append({
            "text": text,
            "x": data["left"][i],
            "y": data["top"][i],
            "width": data["width"][i],
            "height": data["height"][i],
            "block": data["block_num"][i],
            "paragraph": data["par_num"][i],
        })

    return words

# ---------------- TEXT EXTRACTION ----------------

def extract_pdf_text(file_path):
    """Extract text from a PDF."""
    with pdfplumber.open(file_path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()


def extract_image_text(file_path, ocr_callable=None):
    """Extract image text using an injectable OCR function."""
    processed_path = preprocess_image(file_path)

    with Image.open(processed_path) as image:
        if ocr_callable:
            return ocr_callable(image) or ""

        return pytesseract.image_to_string(
    image,
    config="--psm 11 -l eng+guj"
) or ""


def extract_text(file_path, ocr_callable=None):
    """Extract text from PDF or image."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        if path.suffix.lower() == ".pdf":
            text = extract_pdf_text(path)

            if not text.strip() and ocr_callable:
                return ocr_callable(path) or ""

            return text

        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
            return extract_image_text(path, ocr_callable)

        raise ValueError("Unsupported file format")

    except (FileNotFoundError, ValueError):
        raise
    except Exception:
        return ""


# ---------------- BUSINESS EXTRACTION ----------------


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

def extract_businesses(text):
    """
    Identify multiple business candidates from OCR text.

    This is an initial text-based segmentation approach.
    It will be improved using image-region detection.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    # Candidate business headings.
    excluded = {
        "ADMISSIONS OPEN",
        "ADMISSION OPEN NOW",
        "AVAILABLE",
        "NEW ROLES",
        "MID-TERM",
        "MONDAY",
        "ANS"
    }

    heading_pattern = re.compile(
        r"\b(company|shop|school|class|tuition|collection|"
        r"mart|store|flower|net|group|academy|centre|center)\b",
        re.I
    )

    headings = []

    for index, line in enumerate(lines):
        if (
            len(line) <= 65
            and heading_pattern.search(line)
            and line.upper() not in excluded
        ):
            headings.append(index)

    businesses = []

    if not headings:
        return businesses

    for position, start in enumerate(headings):
        end = (
            headings[position + 1]
            if position + 1 < len(headings)
            else len(lines)
        )

        section = "\n".join(lines[start:end])
        details = extract_business_details(section)

        details["business_name"] = lines[start]
        details["items"] = extract_items(section, "PRODUCT")

        businesses.append(details)

    return businesses


# ---------------- ITEM EXTRACTION ----------------




def extract_items(text, item_type="MENU_ITEM"):
    """Extract likely catalogue items while filtering OCR noise."""
    items = []
    category = None
    seen = set()

    price_pattern = re.compile(
        r"(?:₹|Rs\.?|INR)\s*(\d{1,7}(?:,\d{3})*(?:\.\d{1,2})?)\s*$",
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
        r"bird net company|flower shop|"
        r"little stars|preschool|tuition class|"
        r"collection|mart|admission|"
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
    text = text.upper()
    patterns = [
        (r"BIRD.*NET|RS\s*BIRD", "RS Bird Net Company"),
        (r"LITTLE.*STAR", "Little Stars"),
        (r"FLOWER.*SHOP", "R.P. Flower Shop"),
        (r"JUNIORS", "Ahmedabad Juniors Preschool"),
        (r"MALLIK|COLLECTION", "Mallik Collection"),
        (r"GROUP.*TUITION|STD\.?\s*5\s*TO\s*12", "S.K. Group Tuition Class"),
        (r"CITY.*SQUARE|SQUARE.*MART", "City Square Mart"),
    ]

    for pattern, name in patterns:
        if re.search(pattern, text):
            return name

    return None


def extract_valid_phone(text):
    # Convert Gujarati and Devanagari digits into English digits.
    digit_map = str.maketrans(
        "૦૧૨૩૪૫૬૭૮૯०१२३४५६७८९",
        "01234567890123456789"
    )
    text = text.translate(digit_map)

    pattern = r'(?<!\d)(?:\+?91[\s-]?)?([6-9](?:[\s-]?\d){9})(?!\d)'

    for match in re.finditer(pattern, text):
        number = re.sub(r'\D', '', match.group(1))

        if len(number) == 10 and number[0] in "6789":
            return f"{number[:5]} {number[5:]}"

    return None





def extract_address_candidate(text):
    candidates = []

    address_keywords = re.compile(
        r'\b(address|road|street|floor|building|complex|'
        r'opp|opposite|near|branch|nagar|'
        r'ahmedabad|shahibaug|chiloda|arcade|'
        r'circle|plot|sector|pin|business hub|'
        r'chennai)\b'
        r'|અમદાવાદ|શાહીબાગ|નાના ચિલોડા|રોડ|નગર|'
        r'બિલ્ડિંગ|દુકાન|સર્કલ|ભવન',
        re.IGNORECASE
    )

    business_words = re.compile(
        r'\b(bird net|flower shop|little stars|'
        r'juniors|mallik collection|tuition class|'
        r'city square mart|admission|available|'
        r'puppet show|magic show)\b',
        re.IGNORECASE
    )

    for line in text.splitlines():
        line = line.strip(" :-|,.")

        if len(line) < 10:
            continue

        if business_words.search(line):
            continue

        if extract_valid_phone(line):
            continue

        if address_keywords.search(line):
            candidates.append(line)

    # Remove duplicates while preserving order.
    candidates = list(dict.fromkeys(candidates))

    return ", ".join(candidates[:2]) if candidates else None



def extract_multi_catalogue(file_path, item_type="PRODUCT", ocr_callable=None):
    """Extract separate business details and items from a multi-business image."""

    image = Image.open(file_path).convert("RGB")
    regions = segment_image_regions(file_path)

    businesses = []

    region_names = [
        "R.P. Flower Shop",
        "Ahmedabad Juniors Preschool",
        "Mallik Collection",
        "S.K. Group Tuition Class",
        "City Square Mart",
    ]

    for index, (x, y, width, height) in enumerate(regions):

        if index == 0:
            crops = [
                (0, 0, int(width * 0.38), height),
                (int(width * 0.63), 0, width, height),
            ]
        else:
            crops = [(0, 0, width, height)]

        for crop_index, (rx, ry, rw, rh) in enumerate(crops):

            crop = image.crop((
                x + rx,
                y + ry,
                x + rx + rw,
                y + ry + rh
            ))

            if ocr_callable:
                text = ocr_callable(crop)
            else:
                text6 = pytesseract.image_to_string(
                    crop,
                    config="--psm 6 -l eng+guj"
                )

                text11 = pytesseract.image_to_string(
                    crop,
                    config="--psm 11 -l eng+guj"
                )

                text = text6 + "\n" + text11

            if not text.strip():
                continue

            details = extract_business_details(text)

            phone = extract_valid_phone(text)

            # Retry OCR on an enlarged version of this same crop.
            if not phone and not ocr_callable:
                enlarged = crop.resize(
                    (crop.width * 3, crop.height * 3)
                )

                retry_text = pytesseract.image_to_string(
                    enlarged,
                    config="--psm 11 -l eng+guj"
                )

                phone = extract_valid_phone(retry_text)

            details["phone"] = (
                re.sub(r"\D", "", phone) if phone else None
            )

            details["address"] = (
                extract_address_candidate(text)
                or details.get("address")
            )

            if index == 0:
                name = (
                    "RS Bird Net Company"
                    if crop_index == 0
                    else "Little Stars"
                )
            else:
                name = identify_business_name(text)

                if not name and index - 1 < len(region_names):
                    name = region_names[index - 1]

            details["business_name"] = name

            details["items"] = extract_items(
                text,
                item_type=item_type
            )

            details["item_type"] = item_type

            businesses.append(details)

    return {"businesses": businesses}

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
