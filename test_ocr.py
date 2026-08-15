from PIL import Image, ImageDraw, ImageFont

from app import extract_invoice_data, preprocess_image, run_ocr

INVOICES = [
    (
        "invoice_a.png",
        [
            "Acme Office Supplies",
            "Invoice Number: INV-2024-0042",
            "Date: 2024-06-15",
            "Subtotal    $1,200.00",
            "Tax         $120.00",
            "TOTAL       $1,320.00",
        ],
    ),
    (
        "invoice_b.png",
        [
            "Beta Tools Inc.",
            "INV-2201-9987",
            "Invoice Date: 12/05/2025",
            "TOTAL       $634.00",
            "Payment Due: 05/06/2025",
        ],
    ),
]


def make_invoice(lines, path):
    img = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("arial.ttf", 28)
    y = 30
    for line in lines:
        draw.text((30, y), line, fill="black", font=font)
        y += 60
    img.save(path)
    return img


def main():
    for path, lines in INVOICES:
        img = make_invoice(lines, path)
        prepped = preprocess_image(img)
        text = run_ocr(prepped)
        print(f"=== {path} ===")
        print("--- RAW OCR ---")
        print(text)
        print("--- EXTRACTED ---")
        data = extract_invoice_data(text, prepped)
        for k in ("vendor_name", "amount", "invoice_number", "date"):
            print(f"{k}: {data[k]}")
        print()


if __name__ == "__main__":
    main()
