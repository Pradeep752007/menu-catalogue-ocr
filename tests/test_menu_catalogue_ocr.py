
import unittest
import tempfile
from pathlib import Path
from reportlab.pdfgen import canvas
from unittest.mock import patch
from PIL import Image

from menu_catalogue_ocr import (
    extract_text,
    extract_business_details,
    extract_items,
    extract_catalogue
)


class TestMenuCatalogueOCR(unittest.TestCase):

    def test_business_details(self):
        text = """
        FoodAura Restaurant
        Phone: 9876543210
        Email: foodaura@gmail.com
        Address: Chennai
        """

        result = extract_business_details(text)

        self.assertEqual(result["business_name"], "FoodAura Restaurant")
        self.assertEqual(result["phone"], "9876543210")
        self.assertEqual(result["email"], "foodaura@gmail.com")
        self.assertEqual(result["address"], "Address: Chennai")

    def test_menu_items(self):
        text = """
        MAIN COURSE
        Paneer Butter Masala 250
        Veg Biryani 180
        """

        result = extract_items(text)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["item_name"], "Paneer Butter Masala")
        self.assertEqual(result[0]["price"], 250)
        self.assertEqual(result[0]["currency"], "INR")
        self.assertEqual(result[0]["section_category"], "Main Course")

    def test_missing_prices(self):
        text = """
        STARTERS
        Veg Soup
        Paneer Tikka 200
        """

        result = extract_items(text)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["item_name"], "Paneer Tikka")

    def test_supplier_products(self):
        text = """
        SUPPLIER CATALOGUE
        Tomato Box 500
        Onion Bag 300
        """

        result = extract_items(text, item_type="PRODUCT")

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["item_type"], "PRODUCT")

    def test_image_mock_ocr(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "menu.png"
            Image.new("RGB", (100, 100), "white").save(image_path)

            result = extract_text(
                image_path,
                ocr_callable=lambda image: "Pizza 200"
            )

            self.assertEqual(result, "Pizza 200")

    def test_unreadable_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "menu.png"
            image_path.write_text("invalid image")

            result = extract_catalogue(
                image_path,
                ocr_callable=lambda image: " "
            )

            self.assertEqual(result["items"], [])

    def test_unsupported_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "menu.txt"
            file_path.write_text("test")

            with self.assertRaises(ValueError):
                extract_text(file_path)
    
    def test_pdf_extraction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "menu.pdf"

            pdf = canvas.Canvas(str(pdf_path))
            pdf.drawString(100, 750, "FoodAura Restaurant")
            pdf.drawString(100, 720, "MAIN COURSE")
            pdf.drawString(100, 690, "Paneer Tikka 200")
            pdf.save()

            result = extract_catalogue(pdf_path)

            self.assertEqual(
                result["business"]["business_name"],
                "FoodAura Restaurant"
            )
            self.assertEqual(len(result["items"]), 1)
            self.assertEqual(result["items"][0]["price"], 200)

    def test_scanned_pdf_ocr_fallback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "scanned.pdf"
            pdf_path.touch()

            with patch(
                "menu_catalogue_ocr.extract_pdf_text",
                return_value=""
            ):
                result = extract_catalogue(
                    pdf_path,
                    ocr_callable=lambda path: (
                        "FoodAura Restaurant\nPaneer Tikka 200"
                    )
                )

            self.assertEqual(len(result["items"]), 1)
            self.assertEqual(result["items"][0]["price"], 200)



if __name__ == "__main__":
    unittest.main()
