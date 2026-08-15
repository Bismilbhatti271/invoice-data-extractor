import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from paddleocr import PaddleOCR

ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False)

for path in ["invoice 3.jpg", "invoice 5.webp", "invoice 6.jpg", "invoice 7.jpg"]:
    print("=" * 60)
    print(path)
    try:
        result = ocr.predict(path)
        for item in result[0].get("rec_texts", []):
            print(item)
    except Exception as e:
        print("ERROR:", repr(e)[:200])
    print()