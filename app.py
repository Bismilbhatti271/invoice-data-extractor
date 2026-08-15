import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytesseract
import requests
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

try:
    from rapidocr_onnxruntime import RapidOCR

    RAPID_OCR = RapidOCR()
    RAPID_AVAILABLE = True
except Exception:
    RAPID_OCR = None
    RAPID_AVAILABLE = False

try:
    from paddleocr import PaddleOCR

    PADDLE_OCR = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        text_detection_model_name="PP-OCRv6_medium_det",
        text_recognition_model_name="PP-OCRv6_medium_rec",
    )
    PADDLE_AVAILABLE = True
except Exception:
    PADDLE_OCR = None
    PADDLE_AVAILABLE = False

N8N_WEBHOOK_URL = "https://demoprojects1.app.n8n.cloud/webhook-test/invoice-webhook"

DIGIT_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789.,"
MAX_BATCH_SIZE = 7
UPLOAD_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]

AMOUNT_KEYWORDS = {
    "balance due": 5,
    "grand total": 4,
    "amount due": 4,
    "invoice total": 4,
    "total due": 4,
    "total": 3,
    "subtotal": 2,
    "amount": 2,
    "pay": 1,
}

INHERIT_LABELS = {
    "balance due": 5,
    "grand total": 4,
    "amount due": 4,
    "invoice total": 4,
    "total due": 4,
    "total amount": 3,
    "total": 3,
    "subtotal": 2,
    "pay": 1,
}

SKIP_WORDS = re.compile(
    r"\b(total|amount|invoice|date|tax|subtotal|bill to|ship to|balance|due|payment|"
    r"receipt|address|tel|phone|email|www|http)\b",
    re.IGNORECASE,
)

MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"

DATE_PATTERNS = [
    r"\b(?:invoice\s*date|due\s*date|tax\s*date|date|issued|dated)\b[^A-Za-z0-9]{0,25}((?:\d{1,2}(?:st|nd|rd|th)?\s+)?" + MONTHS + r"\.?\s*,?\s*(?:\d{1,2}(?:st|nd|rd|th)?\s*,?\s*)?\d{2,4})",
    r"\b(?:invoice\s*date|due\s*date|tax\s*date|date|issued|dated)\b[^A-Za-z0-9]{0,20}(\d{1,2}[/\-\.\|]\d{1,2}[/\-\.\|]\d{2,4})",
    r"\b(?:invoice\s*date|due\s*date|tax\s*date|date|issued|dated)\b[^A-Za-z0-9]{0,20}(\d{4}[/\-\.\|]\d{1,2}[/\-\.\|]\d{1,2})",
    r"\b(\d{1,2}(?:st|nd|rd|th)?\s+" + MONTHS + r"\.?\s*,?\s*(?:\d{1,2}(?:st|nd|rd|th)?\s*,?\s*)?\d{2,4})\b",
    r"\b(" + MONTHS + r"\.?\s*,?\s*\d{1,2}(?:st|nd|rd|th)?\s*,?\s*\d{2,4})\b",
    r"\b(\d{1,2}[/\-\.\|]\d{1,2}[/\-\.\|]\d{2,4})\b",
    r"\b(\d{4}[/\-\.\|]\d{1,2}[/\-\.\|]\d{1,2})\b",
]

INVOICE_PATTERNS = [
    r"\b(invoice\s*(?:number|no\.?)|inv\.?|invoice)\b[\s:#]*(?:-)?([A-Za-z0-9][A-Za-z0-9\-/_]*[A-Za-z0-9\-/_]{2,})",
    r"\b(?:invoice|inv)\b[\s:#\-]*([A-Za-z0-9][A-Za-z0-9\-/_]*\d[A-Za-z0-9\-/_]*)",
]

COMMON_WORDS = {"number", "no", "date", "dated", "total", "amount", "subtotal", "tax", "balance", "due", "payment"}


# ---------------------------------------------------------------------------
# Image preparation
# ---------------------------------------------------------------------------

def _smart_scale(img: Image.Image) -> Image.Image:
    longest = max(img.size)
    if longest < 800:
        scale = 3.0
    elif longest < 1600:
        scale = 2.0
    else:
        scale = 1.5
    return img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)


def _auto_crop_gray(gray: Image.Image) -> Image.Image:
    arr = np.asarray(gray)
    non_white = arr < 235
    if not non_white.any():
        return gray
    rows = np.where(non_white.any(axis=1))[0]
    cols = np.where(non_white.any(axis=0))[0]
    pad = 12
    box = (
        max(0, int(cols[0]) - pad),
        max(0, int(rows[0]) - pad),
        min(gray.width, int(cols[-1]) + 1 + pad),
        min(gray.height, int(rows[-1]) + 1 + pad),
    )
    return gray.crop(box)


def _otsu_threshold(gray_min: np.ndarray) -> int:
    hist, _ = np.histogram(gray_min, bins=256, range=(0, 256))
    total = gray_min.size
    sum_all = (hist * np.arange(256)).sum()
    weight_b, sum_b = 0.0, 0.0
    best_var, best_t = -1.0, 127
    for t in range(256):
        weight_b += hist[t]
        if weight_b == 0:
            continue
        weight_f = total - weight_b
        if weight_f == 0:
            break
        sum_b += t * hist[t]
        mean_b = sum_b / weight_b
        mean_f = (sum_all - sum_b) / weight_f
        var = weight_b * weight_f * (mean_b - mean_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def _otsu_binarize(gray: Image.Image) -> Image.Image:
    thresh = _otsu_threshold(np.asarray(gray))
    arr = (np.asarray(gray) > thresh).astype(np.uint8) * 255
    return Image.fromarray(arr, mode="L").filter(ImageFilter.MedianFilter(3))


def _adaptive_binarize(gray: Image.Image) -> Image.Image:
    blur = gray.filter(ImageFilter.BoxBlur(15))
    arr = np.asarray(gray).astype(np.int16)
    bl = np.asarray(blur).astype(np.int16)
    out = np.where(arr > bl - 12, 255, 0).astype(np.uint8)
    return Image.fromarray(out, mode="L").filter(ImageFilter.MedianFilter(3))


def _orient_up(image: Image.Image) -> Image.Image:
    try:
        small = ImageOps.autocontrast(image.convert("L").copy())
        small.thumbnail((900, 900))
        osd = pytesseract.image_to_osd(small)
        deg = int(re.search(r"Orientation in degrees:\s*(\d+)", osd).group(1)) % 360
        if deg == 90:
            return image.transpose(Image.ROTATE_270)
        if deg == 270:
            return image.transpose(Image.ROTATE_90)
        if deg == 180:
            return image.transpose(Image.ROTATE_180)
    except Exception:
        pass
    return image


def prepare_base(image: Image.Image) -> Image.Image:
    img = image.convert("RGB")
    img = ImageOps.exif_transpose(img)
    img = _orient_up(img)
    img = ImageOps.autocontrast(img.convert("L"))
    img = _auto_crop_gray(img)
    return img


def preprocess_image(image: Image.Image) -> Image.Image:
    return _otsu_binarize(_smart_scale(prepare_base(image)))


# ---------------------------------------------------------------------------
# OCR (multi-variant, confidence-selected)
# ---------------------------------------------------------------------------

def _parse_data(data: dict, img_height: int) -> tuple:
    """Reconstruct text lines and whether each line sits in the bottom of the image."""
    lines = {}
    order = []
    ymap = {}
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        if not word:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if key not in lines:
            lines[key] = []
            order.append(key)
            ymap[key] = (data["top"][i] + data["height"][i] / 2) / max(1, img_height)
        lines[key].append(word)
    text = "\n".join(" ".join(lines[key]) for key in order)
    bottoms = [ymap[key] > 0.6 for key in order]
    return text, bottoms


def _score(data: dict) -> float:
    confs = [int(c) for c in data["conf"] if c != "-1" and int(c) > 0]
    total = sum(confs)
    blob = " ".join(data["text"]).lower()
    found = 0
    for kw in list(AMOUNT_KEYWORDS) + ["invoice", "date", "due", "balance"]:
        if re.search(r"\b" + re.escape(kw) + r"\b", blob):
            found += 1
    return total + 500 * found


def _ocr_pass(img: Image.Image, psm: int) -> tuple:
    data = pytesseract.image_to_data(
        img, config=f"--psm {psm} -c preserve_interword_spaces=1",
        output_type=pytesseract.Output.DICT,
    )
    text, bottoms = _parse_data(data, img.height)
    return _score(data), text, bottoms


def run_ocr_best(image: Image.Image) -> tuple:
    """Run several (variant, PSM) combinations and keep the most confident."""
    base = prepare_base(image)
    contrast = _smart_scale(base)

    flipped = contrast.transpose(Image.ROTATE_180)
    score_0, _, _ = _ocr_pass(contrast, 3)
    score_180, _, _ = _ocr_pass(flipped, 3)
    orient = flipped if score_180 > score_0 else contrast

    otsu = _otsu_binarize(orient.copy())
    adaptive = _adaptive_binarize(orient.copy())
    variants = {"contrast": (orient, (3, 6)), "otsu": (otsu, (3, 6)), "adaptive": (adaptive, (3,))}
    best_text, best_score, best_image, best_bottoms = "", -1.0, orient, None
    for name, (variant, psms) in variants.items():
        for psm in psms:
            score, text, bottoms = _ocr_pass(variant, psm)
            if score > best_score:
                best_score, best_text, best_image, best_bottoms = score, text, variant, bottoms
    return best_text, best_image, best_bottoms


def run_ocr(image: Image.Image) -> str:
    return run_ocr_best(image)[0]


def run_rapid_ocr(image: Image.Image) -> tuple:
    if not RAPID_AVAILABLE:
        return None, None
    try:
        result, _ = RAPID_OCR(np.array(image.convert("RGB")))
        lines, bottoms = [], []
        height = max(1, image.height)
        for item in result or []:
            text = item[1].strip()
            if not text:
                continue
            lines.append(text)
            try:
                box = np.asarray(item[0], dtype=float)
                bottoms.append(box[:, 1].mean() / height > 0.6)
            except Exception:
                bottoms.append(False)
        return ("\n".join(lines) or None), bottoms
    except Exception:
        return None, None


def run_paddle_ocr(image: Image.Image) -> tuple:
    if not PADDLE_AVAILABLE:
        return None, None
    try:
        result = PADDLE_OCR.predict(np.array(image.convert("RGB")), use_doc_orientation_classify=False)
        lines, bottoms = [], []
        height = max(1, image.height)
        for page in result:
            texts = page.get("rec_texts", []) or []
            polys = page.get("rec_polys", []) or []
            for j, text in enumerate(texts):
                text = str(text).strip()
                if not text:
                    continue
                lines.append(text)
                try:
                    poly = np.asarray(polys[j], dtype=float)
                    bottoms.append(poly[:, 1].max() / height > 0.6)
                except Exception:
                    bottoms.append(False)
        return ("\n".join(lines) or None), bottoms
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------

def _normalize_number(s: str) -> str:
    if "," in s and "." in s:
        return s.replace(",", "")
    if "," in s:
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
            return s.replace(",", "")
        return s.replace(',', ".")
    if "." in s:
        parts = s.split(".")
        if len(parts) == 2 and len(parts[1]) == 3:
            return s.replace(".", "")
    return s


FALLBACK_SKIP_LINE = re.compile(
    r"\b(address|street|avenue|road|calif|california|zip|postal|code|phone|tel|fax|email|www|"
    r"@|bank|branch|account|established|since|founded|pan|gst|tax|rate|rate/u|mumbai|nagar|india|"
    r"city|state|no\.?|bill|serial|inv|descrip|qty|pcs|unit)\b",
    re.IGNORECASE,
)

PHONE_PAIR = re.compile(r"\d{4,}[\s\-/]*\d{4,}")


def _fallback_blocked(line: str, value: float, raw: str) -> bool:
    if value >= 10000:
        return True
    if PHONE_PAIR.search(line):
        return True
    if FALLBACK_SKIP_LINE.search(line):
        return True
    stripped = re.sub(r"[\d\s.,:/-]+", "", line)
    if not stripped:
        return True
    if "." not in raw and 1900 <= value <= 2099:
        return True
    return False


def extract_amount(text: str, bottoms: list = None) -> tuple:
    best = None
    fallback = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        lower = line.lower()
        rank = -1
        for kw, r in AMOUNT_KEYWORDS.items():
            if re.search(r"\b" + re.escape(kw) + r"\b", lower):
                rank = max(rank, r)
        if rank < 0 and i > 0:
            prev = lines[i - 1].lower()
            for kw, r in INHERIT_LABELS.items():
                if re.search(r"\b" + re.escape(kw) + r"\b", prev):
                    rank = max(rank, r)
        is_bottom = bool(bottoms and i < len(bottoms) and bottoms[i])
        matches = list(re.finditer(r"\d{1,3}(?:[,\s]\d{3})+(?:\.\d{1,4})?|\d[\d,]*(?:\.\d{1,4})?", line))
        for idx, m in enumerate(matches):
            cleaned = _normalize_number(m.group(0))
            try:
                value = float(cleaned)
            except ValueError:
                continue
            if value < 1:
                continue
            has_dec = "." in m.group(0)
            last_on_line = idx == len(matches) - 1
            eligible = has_dec or value >= 100
            if rank >= 0:
                key = (rank, 1 if has_dec else 0, 1 if last_on_line else 0, 1 if is_bottom else 0, value)
                if eligible and (best is None or key > best[0]):
                    best = (key, cleaned)
            else:
                blocked = _fallback_blocked(line, value, m.group(0))
                stripped = re.sub(r"[\d\s.,:/-]+", "", line)
                if not blocked or (is_bottom and not stripped):
                    fkey = (1 if is_bottom else 0, value)
                    if eligible and (fallback is None or fkey > fallback[0]):
                        fallback = (fkey, cleaned)
    if best is None and fallback is not None:
        return fallback[1], True
    return (best[1], False) if best else (None, True)


def correct_amount_with_digits(image: Image.Image, text: str, amount: str) -> str:
    if not amount:
        return amount
    amount_digits = re.sub(r"[^\d]", "", amount)
    try:
        data = pytesseract.image_to_data(image, config="--psm 6", output_type=pytesseract.Output.DICT)
    except Exception:
        return amount

    row = None
    for i in range(len(data["text"])):
        word = re.sub(r"[^\d.]", "", data["text"][i].strip())
        if not word:
            continue
        word_digits = word.replace(".", "")
        if word_digits and (amount_digits in word_digits or word_digits in amount_digits):
            if row is None or len(word_digits) > len(
                re.sub(r"[^\d.]", "", data["text"][row].strip()).replace(".", "")
            ):
                row = i
    if row is None:
        return amount

    pad = 12
    left, top = int(data["left"][row]), int(data["top"][row])
    w, h = int(data["width"][row]), int(data["height"][row])
    box = (
        max(0, left - pad),
        max(0, top - pad),
        min(image.width, left + w + pad * 3),
        min(image.height, top + h + pad * 3),
    )
    crop = image.crop(box)
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
    try:
        digits_text = pytesseract.image_to_string(crop, config=DIGIT_CONFIG)
    except Exception:
        return amount

    nums = re.findall(r"\d[\d,]*(?:\.\d{1,2})?", digits_text)
    if not nums:
        return amount

    def key(n):
        return (re.search(r"\.\d{2}$", n) is not None, len(re.sub(r"[^\d]", "", n)))

    best = max(nums, key=key)
    corrected = best.replace(",", "")
    corrected_digits = re.sub(r"[^\d]", "", corrected)
    if amount_digits not in corrected_digits and corrected_digits not in amount_digits:
        return amount
    if amount_digits in corrected_digits and len(corrected_digits) >= len(amount_digits):
        return corrected
    return amount


def extract_invoice_number(text: str) -> str:
    for pattern in INVOICE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            keyword = m.group(1)
            candidate = m.groups()[-1].strip().strip(":,-")
            if re.fullmatch(r"inv\.?", keyword, re.IGNORECASE):
                candidate = "INV-" + candidate
            if re.fullmatch(r"\d{4}[-/._]\d{1,2}[-/._]\d{1,2}", candidate):
                continue
            if candidate.lower() in COMMON_WORDS:
                continue
            if re.search(r"\d", candidate):
                return candidate
    return None


def extract_date(text: str) -> str:
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip().strip(":,")
    return None


def _is_noise_line(line: str) -> bool:
    letters = re.findall(r"[A-Za-z]", line)
    if len(letters) < 5:
        return True
    if len(letters) / max(1, len(line)) < 0.4:
        return True
    if re.search(r"[@#%*~_=+\[\]{}<>|]", line):
        return True
    return False


def extract_vendor(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if not line or not re.search(r"[A-Za-z]", line):
            continue
        if _is_noise_line(line):
            continue
        if SKIP_WORDS.search(line):
            continue
        if re.search(r"\d{4,}", line):
            continue
        if re.fullmatch(r"[\d\s\-/:.,]+", line):
            continue
        line = re.sub(r"[^A-Za-z0-9&.\-\s']+$", "", line).strip()
        if line:
            return line[:100]
    return None


def extract_invoice_data(text: str, image: Image.Image = None, bottoms: list = None) -> dict:
    text = text.replace("\ufffd", " ").replace("\u00e2\u0080\u0093", "-")
    amount, amount_fallback = extract_amount(text, bottoms)
    if image is not None and amount:
        amount = correct_amount_with_digits(image, text, amount)
    vendor_name = extract_vendor(text)
    if not vendor_name and amount_fallback and not amount:
        status = "FAILED"
    elif amount_fallback:
        status = "REVIEW"
    else:
        status = "OK"
    return {
        "vendor_name": vendor_name,
        "amount": amount,
        "invoice_number": extract_invoice_number(text),
        "date": extract_date(text),
        "raw_text": text,
        "amount_fallback": amount_fallback,
        "status": status,
    }


def merge_invoice_data(primary: dict, secondary: dict) -> dict:
    """Fill missing fields from a second OCR engine's extraction."""
    merged = dict(primary)
    for field in ("vendor_name", "amount", "invoice_number", "date"):
        if not merged.get(field) and secondary.get(field):
            merged[field] = secondary[field]
            if field == "amount":
                merged["amount_fallback"] = secondary.get("amount_fallback", True)
    if merged.get("amount"):
        merged["amount"] = str(merged["amount"])
    if not merged.get("vendor_name") and not merged.get("amount"):
        merged["status"] = "FAILED"
    elif merged.get("amount_fallback"):
        merged["status"] = "REVIEW"
    else:
        merged["status"] = "OK"
    return merged


def process_invoice(file) -> dict:
    image = Image.open(file)
    text, best_image, bottoms = run_ocr_best(image)
    tesseract_data = extract_invoice_data(text, best_image, bottoms)

    paddle_text, paddle_bottoms = run_paddle_ocr(image)
    if paddle_text:
        data = extract_invoice_data(paddle_text, best_image, paddle_bottoms)
        data = merge_invoice_data(data, tesseract_data)
        data["paddle_text"] = paddle_text
    else:
        data = tesseract_data

    rapid_text, rapid_bottoms = run_rapid_ocr(best_image)
    if not rapid_text:
        rapid_text, rapid_bottoms = run_rapid_ocr(image)
    if rapid_text:
        rapid_data = extract_invoice_data(rapid_text, best_image, rapid_bottoms)
        data = merge_invoice_data(data, rapid_data)
        data["rapid_text"] = rapid_text

    data["file_name"] = file.name
    return data


def build_batch_payload(results: list) -> dict:
    invoices = []
    for r in results:
        invoices.append(
            {
                "file_name": r.get("file_name"),
                "vendor": r.get("vendor_name"),
                "amount": r.get("amount"),
                "invoice_number": r.get("invoice_number"),
                "date": r.get("date"),
                "status": r.get("status"),
            }
        )
    return {
        "invoices": invoices,
        "count": len(invoices),
        "timestamp": datetime.now().isoformat(),
    }


def send_to_n8n(payload: dict) -> tuple:
    webhook_url = st.session_state.webhook_url
    response = requests.post(webhook_url, json=payload, timeout=15)
    return response, payload


def main() -> None:
    st.set_page_config(page_title="Invoice Data Extractor", page_icon="🧾", layout="wide")

    if "webhook_url" not in st.session_state:
        st.session_state.webhook_url = N8N_WEBHOOK_URL

    with st.sidebar:
        st.header("Settings")
        st.session_state.webhook_url = st.text_input("n8n Webhook URL", value=st.session_state.webhook_url)

    st.title("🧾 Invoice Data Extractor")
    st.caption("Upload up to 7 invoices at once (PNG/JPG/WebP/TIFF) — OCR extracts vendor, amount, invoice number and date.")

    uploaded_files = st.file_uploader(
        "Upload invoice images — up to 7 at a time",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
    )

    if uploaded_files:
        files = list(uploaded_files[:MAX_BATCH_SIZE])
        if len(uploaded_files) > MAX_BATCH_SIZE:
            st.warning(f"Only the first {MAX_BATCH_SIZE} invoices will be processed.")

        cols = st.columns(min(4, len(files)))
        for i, f in enumerate(files):
            with cols[i % 4]:
                try:
                    st.image(Image.open(f), caption=f.name, width=120)
                except Exception as e:
                    st.warning(f"{f.name}: {e}")
            f.seek(0)

        if st.button(f"Extract Data from {len(files)} Invoices", type="primary"):
            results = []
            progress = st.progress(0)
            status = st.empty()
            for i, f in enumerate(files):
                status.text(f"Processing {i + 1}/{len(files)}: {f.name}")
                try:
                    results.append(process_invoice(f))
                except Exception as e:
                    results.append(
                        {
                            "file_name": f.name,
                            "vendor_name": None,
                            "amount": None,
                            "invoice_number": None,
                            "date": None,
                            "raw_text": f"ERROR: {e}",
                            "status": "FAILED",
                        }
                    )
                progress.progress((i + 1) / len(files))
            status.text("Done.")
            st.session_state.batch_results = results

    results = st.session_state.get("batch_results")
    if results:
        failed = sum(1 for r in results if r.get("status") == "FAILED")
        review = sum(1 for r in results if r.get("status") == "REVIEW")
        msg = f"Extracted {len(results)} invoice(s)."
        if failed or review:
            msg += f" {failed} failed, {review} need review — check raw text before submitting."
        st.success(msg)

        df = pd.DataFrame(results)[["file_name", "status", "vendor_name", "amount", "invoice_number", "date"]]
        df.columns = ["File", "Status", "Vendor", "Amount", "Invoice #", "Date"]
        st.dataframe(df, width="stretch")

        for r in results:
            with st.expander(f"Details: {r.get('file_name')}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.table(
                        pd.DataFrame(
                            {
                                "Field": ["Vendor Name", "Amount", "Invoice Number", "Date"],
                                "Value": [
                                    r.get("vendor_name"),
                                    r.get("amount"),
                                    r.get("invoice_number"),
                                    r.get("date"),
                                ],
                            }
                        )
                    )
                with col2:
                    with st.expander("View Raw OCR Text"):
                        st.text(r.get("raw_text"))
                    if r.get("paddle_text"):
                        with st.expander("View PaddleOCR Text"):
                            st.text(r.get("paddle_text"))
                    if r.get("rapid_text"):
                        with st.expander("View RapidOCR Text"):
                            st.text(r.get("rapid_text"))

        payload = build_batch_payload(results)
        json_str = json.dumps(payload, indent=2, ensure_ascii=False)
        st.download_button(
            "Download JSON file",
            data=json_str,
            file_name="invoices_extracted.json",
            mime="application/json",
        )

        with st.expander("Preview JSON payload"):
            st.code(json_str, language="json")

        if st.button("Send All to n8n (single request)", type="primary"):
            if not st.session_state.webhook_url or st.session_state.webhook_url == "YOUR_N8N_WEBHOOK_URL_HERE":
                st.warning("Please set your n8n webhook URL in the sidebar first.")
            else:
                with st.spinner("Sending all invoices to n8n..."):
                    try:
                        response, payload = send_to_n8n(payload)
                    except requests.exceptions.RequestException as e:
                        st.error(f"Failed to reach n8n: {e}")
                    else:
                        if response.status_code == 200:
                            st.success(f"Success! Sent {payload['count']} invoice(s) in one request (status {response.status_code}).")
                            with st.expander("Payload sent to n8n"):
                                st.json(payload)
                        else:
                            st.error(f"n8n responded with status {response.status_code}: {response.text[:300]}")


if __name__ == "__main__":
    main()