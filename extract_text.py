# ===== Import the libraries we need =====
import pdfplumber     
import os
import shutil
from pdf2image import convert_from_path
import pytesseract

# ===== Tell Python where Tesseract and Poppler are installed =====
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
poppler_path = r"C:\Release-26.02.0-0\poppler-26.02.0\Library\bin"

# ===== Set up folder paths =====
input_folder = "Documents"
output_folder = "extracted_text"
os.makedirs(output_folder, exist_ok=True)


def extract_text_normal(pdf_path):
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                full_text += f"\n\n--- PAGE {page_num} ---\n\n"
                full_text += text
    return full_text


def extract_text_ocr(pdf_path):
    full_text = ""
    pages = convert_from_path(pdf_path, poppler_path=poppler_path)
    for page_num, page_image in enumerate(pages, start=1):
        print(f"   Running OCR on page {page_num}...")
        text = pytesseract.image_to_string(page_image, lang="eng+urd")
        if text:
            full_text += f"\n\n--- PAGE {page_num} ---\n\n"
            full_text += text
    return full_text


for filename in os.listdir(input_folder):
    file_path = os.path.join(input_folder, filename)

    if filename.endswith(".pdf"):
        print(f"Processing (PDF): {filename}")
        full_text = extract_text_normal(file_path)
        if len(full_text.strip()) < 20:
            print("   Normal extraction found little/no text. Switching to OCR...")
            full_text = extract_text_ocr(file_path)
        output_filename = filename.replace(".pdf", ".txt")
        output_path = os.path.join(output_folder, output_filename)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f"Saved: {output_path}")

    elif filename.endswith(".txt"):
        print(f"Processing (already text): {filename}")
        output_path = os.path.join(output_folder, filename)
        shutil.copy(file_path, output_path)
        print(f"Copied: {output_path}")

    else:
        print(f"Skipped (unsupported file type): {filename}")

print("\nAll documents have been processed!")