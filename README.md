# Invoice Data Extractor

An automated invoice processing web app. Upload invoice images, extract vendor name, amount, invoice number and date with a multi-engine OCR pipeline, then send the structured data to an n8n workflow for approval — no manual data entry.

## How It Works

```
User Uploads Invoice Images (Web Browser)
        ↓
   Streamlit Web App (Python)
        ↓
   Multi-Engine OCR (Tesseract + PaddleOCR + RapidOCR)
        ↓
   Extracted Data (JSON: Vendor, Amount, Date)
        ↓
   n8n Webhook (Receives JSON)
        ↓
   Google Sheets (Logs the invoice)
        ↓
   Gmail (Sends approval email to manager)
```

1. A user uploads up to 7 invoice images (PNG/JPG/WebP/TIFF) in the Streamlit app.
2. Tesseract OCR extracts the text (multiple image variants and PSM modes, best confidence wins); PaddleOCR and RapidOCR fill in any missing fields.
3. Regex patterns pull out the key fields; each invoice gets a status of `OK`, `REVIEW` (amount guessed without a label), or `FAILED`.
4. Extracted fields are shown in a table and per-invoice detail panels with raw OCR text.
5. One click sends all invoices as a single JSON request to an n8n webhook.
6. The n8n workflow normalizes the data, logs the invoices to Google Sheets and emails the manager for approval.

## Features

- Batch upload of up to 7 invoices at once with previews and a progress bar
- Multi-engine OCR (Tesseract / PaddleOCR / RapidOCR) with confidence-based merging
- Image preprocessing: EXIF orientation fix, rotation detection, autocontrast, smart scaling, Otsu and adaptive binarization, auto-crop
- Extraction of:
  - Vendor name
  - Total amount (with digit-level re-verification via targeted Tesseract pass)
  - Invoice number
  - Invoice date
- Per-invoice status: `OK` / `REVIEW` / `FAILED`
- Results table + detail expanders with raw OCR text from each engine
- Download extracted data as JSON, or preview the payload
- One-click submission of all invoices to an n8n webhook (single request)
- Configurable webhook URL (sidebar)

## Tech Stack

- **Python 3.10+**
- **Streamlit** — web UI
- **Pillow / numpy** — image handling and preprocessing
- **pytesseract / Tesseract OCR** — primary text extraction
- **PaddleOCR (PaddlePaddle)** — secondary OCR engine
- **RapidOCR (ONNX Runtime)** — secondary OCR engine
- **pandas** — results table
- **requests** — webhook submission
- **n8n** — workflow automation (Webhook, Code, Google Sheets, Gmail)

## Prerequisites

- Python 3.10+
- Tesseract OCR installed on your system:
  - **Windows:** [Download from GitHub](https://github.com/UB-Mannheim/tesseract/wiki) (installed at `C:\Program Files\Tesseract-OCR\tesseract.exe` by default)
  - **macOS:** `brew install tesseract`
  - **Linux:** `sudo apt install tesseract-ocr`

> If Tesseract is installed somewhere else, update `pytesseract.pytesseract.tesseract_cmd` at the top of `app.py`.

## Installation

```bash
# 1. Clone or copy the project, then create a virtual environment
python -m venv .venv

# 2. Activate it
# Windows (PowerShell):
.\.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies (PaddleOCR/PP-OCRv6 models download on first run)
pip install -r requirements.txt
```

## Running the App

```bash
streamlit run app.py
```

Then open the printed URL in your browser (default: `http://localhost:8501`).

### Usage

1. Open the **Settings** sidebar and paste your n8n webhook URL (production or test URL).
2. Upload up to 7 invoice images.
3. Click **Extract Data from N Invoices** — each invoice appears in the results table with its status.
4. Review the details; check raw OCR text for any `REVIEW` or `FAILED` invoices.
5. Download the JSON payload or click **Send All to n8n (single request)**.
6. Check your n8n workflow, Google Sheet, and Gmail for the result.

## n8n Workflow Setup

1. Create a new workflow in n8n.
2. Add a **Webhook** node (method `POST`, path `invoice-webhook`) — this receives the JSON from the app.
3. Add a **Code** node (`Normalize Invoice`) — the app sends an array of invoices; normalize each one: trim whitespace, strip currency symbols/commas from the amount, format it to 2 decimals, and map the fields to `Vendor`, `Invoice Number`, `Amount`, `Date`, `Received`.
4. Chain the nodes: **Webhook → Normalize Invoice → Google Sheets → Gmail**.
5. Google Sheets should have a sheet with headers: `Vendor | Invoice Number | Amount | Date | Received`.
6. Set the Gmail recipient to the manager's email address.
7. Copy the webhook's **Production URL** (the workflow must be **Active** for it to work).
8. Paste that URL into the app's sidebar.

### Batch Payload Format

The app sends a single POST with all invoices:

```json
{
  "invoices": [
    {
      "file_name": "invoice_a.png",
      "vendor": "Acme Corp",
      "amount": "1234.56",
      "invoice_number": "INV-2026-001",
      "date": "Aug 15, 2026",
      "status": "OK"
    }
  ],
  "count": 1,
  "timestamp": "2026-08-15T10:00:00.000000"
}
```

> Note: the `status` field is for your reference — the n8n workflow typically logs only invoices with status `OK` (or skips `FAILED` ones). Adjust the Code node to filter if desired.

The repo includes the workflow as `invoice_workflow.json` (n8n: Workflows → Import from File). Credentials, spreadsheet selection, and the email recipient are intentionally stripped from the file for privacy — after importing, connect your Google Sheets and Gmail accounts, select your spreadsheet, and set the recipient in the node settings.

## Project Structure

```
Invoice Data Extractor/
├── app.py                 # Streamlit app (UI + multi-engine OCR + extraction + submission)
├── requirements.txt       # Python dependencies
├── invoice_workflow.json  # Configured n8n workflow: Webhook → Normalize → Google Sheets → Gmail
├── test_ocr.py            # OCR/extraction sanity test script
├── debug_paddle.py        # Standalone PaddleOCR debugging script
├── test_invoice.png       # Generated sample invoice for testing
├── invoice *.jpg/png/webp # Sample invoices for trying the app
└── .venv/                 # Virtual environment (not shared)
```

## Notes & Troubleshooting

- **Webhook returns 404:** The n8n workflow isn't Active, or the URL path doesn't match the webhook node. Toggle the workflow Active and copy the Production URL fresh from the node.
- **Extraction quality:** Depends on image clarity — higher resolution, straight-on scans work best. The app auto-crops, deskews via rotation detection, and binarizes before OCR.
- **Test webhooks:** n8n test URLs (`/webhook-test/...`) only listen while the workflow is in test mode and executions expire — use the Production URL for real runs.
- **Missing fields** show as `None` in the results table; OCR output from all three engines can be checked in the per-invoice detail panels.
- **PaddleOCR models:** The PP-OCRv6 models download automatically on first use and are cached locally.
- **First run slowness:** PaddleOCR/RapidOCR engines load lazily; the first extraction after startup takes a few extra seconds.
