# 🗂 Structured RAG Chatbot
**PDF Form → Extracted JSON Dataset via React Agent + FAISS**

Upload any PDF form (college applications, medical forms, government documents) and the LangChain React Agent extracts all structured data into persistent JSON records, forming a dataset usable by downstream LLMs.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  FRONTEND (React + Vite)           Port 5173               │
│  ┌──────────────┐  ┌─────────────────┐  ┌───────────────┐  │
│  │ PDF Uploader │  │ Chat Interface  │  │ Dataset       │  │
│  │ (drag & drop)│  │ (React Agent)   │  │ Manager       │  │
│  └──────────────┘  └─────────────────┘  └───────────────┘  │
└──────────────────────────┬──────────────────────────────────┘
                           │ REST API
┌──────────────────────────▼──────────────────────────────────┐
│  BACKEND (FastAPI)                Port 8000                 │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              LangChain React Agent                  │   │
│  │  Tools:                                             │   │
│  │  • retrieve_chunks   ← FAISS similarity search      │   │
│  │  • extract_fields    ← full-doc LLM extraction      │   │
│  │  • validate_json     ← JSON cleanup                 │   │
│  │  • query_field       ← targeted RAG lookup          │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ PDF Processor│  │ FAISS Vector │  │ JSON Store       │  │
│  │ (pdfplumber) │  │ Store        │  │ (persistent FS)  │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

| Tool     | Version   | Install                                  |
|----------|-----------|------------------------------------------|
| Python   | ≥ 3.10    | https://python.org                       |
| Poetry   | ≥ 1.8     | `curl -sSL https://install.python-poetry.org \| python3 -` |
| Node.js  | ≥ 18      | https://nodejs.org                       |
| npm      | ≥ 9       | bundled with Node                        |

---

## Step-by-Step Setup

### Step 1 — Clone / Download the project

```bash
# If cloning from git:
git clone <your-repo-url>
cd structured-rag-chatbot

# Or if you have the folder already:
cd structured-rag-chatbot
```

---

### Step 2 — Backend setup

```bash
cd backend
```

#### 2a. Install Poetry (if not installed)

```bash
# macOS / Linux:
curl -sSL https://install.python-poetry.org | python3 -

# Windows (PowerShell):
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -

# Verify:
poetry --version
```

#### 2b. Install Python dependencies with Poetry

```bash
poetry install
```

This creates a virtual environment and installs all packages from `pyproject.toml`.

#### 2c. Configure environment variables

```bash
cp .env.example .env
```

Now edit `.env`:

```bash
# Using nano:
nano .env

# Or VS Code:
code .env
```

**Minimum required settings:**

```dotenv
# Choose your LLM:
LLM_PROVIDER=openai            # or "anthropic"
OPENAI_API_KEY=sk-...          # your OpenAI key
# ANTHROPIC_API_KEY=sk-ant-... # if using Anthropic

# Embeddings (huggingface runs locally, no key needed):
EMBEDDING_PROVIDER=huggingface

# These are fine as defaults:
FAISS_INDEX_PATH=./faiss_index
EXTRACTED_DATA_DIR=./extracted_data
UPLOADS_DIR=./uploads
```

**Using Anthropic instead of OpenAI:**
```dotenv
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-your-key-here
ANTHROPIC_MODEL=claude-sonnet-4-20250514

# Still can use huggingface for embeddings (free, local)
EMBEDDING_PROVIDER=huggingface
```

**Using OpenAI for embeddings (optional, costs $):**
```dotenv
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

#### 2d. Start the backend server

```bash
poetry run uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
```

Visit http://localhost:8000/docs to see the interactive API docs.

---

### Step 3 — Frontend setup

Open a **new terminal**:

```bash
cd frontend
```

#### 3a. Install Node.js dependencies

```bash
npm install
```

#### 3b. Start the frontend dev server

```bash
npm run dev
```

You should see:
```
  VITE v5.x.x  ready in xxx ms

  ➜  Local:   http://localhost:5173/
```

---

### Step 4 — Use the app

1. Open **http://localhost:5173** in your browser
2. Drag & drop a PDF form onto the upload zone
3. Wait for indexing (FAISS index is built)
4. Click **"Extract all fields from this form"** or type a custom query
5. The React Agent will:
   - Use RAG to retrieve relevant chunks
   - Run LLM-powered extraction
   - Return structured JSON
6. View extracted data in the chat panel
7. Switch to **Dataset** tab to see all records, export as JSON

---

## API Reference

### Upload a PDF
```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@my_form.pdf"
# Returns: { "doc_id": "uuid", "filename": "...", "page_count": 5 }
```

### Chat / Extract
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "your-doc-id-here",
    "message": "Extract all fields from this form"
  }'
# Returns: { "answer": "...", "extracted_json": {...} }
```

### List all extracted records
```bash
curl http://localhost:8000/api/records
```

### Export full dataset (for downstream LLMs)
```bash
curl http://localhost:8000/api/dataset > dataset.json
```

### Delete a record
```bash
curl -X DELETE http://localhost:8000/api/records/{record_id}
```

---

## Data Persistence

Extracted JSON records are stored as individual files:
```
backend/
├── extracted_data/
│   ├── manifest.json           ← index of all records
│   ├── <uuid1>.json            ← individual extraction records
│   └── <uuid2>.json
└── faiss_index/
    └── <doc_id>/               ← per-document FAISS indices
        ├── index.faiss
        └── index.pkl
```

The `extracted_data/` directory persists between server restarts.

---

## Using the Dataset with Another LLM

```python
import requests
import json

# Fetch the full dataset
response = requests.get("http://localhost:8000/api/dataset")
dataset = response.json()["dataset"]

# dataset is a list of extracted JSON objects:
# [
#   { "student_name": "Alice", "email": "...", "gpa": 3.8, ... },
#   { "student_name": "Bob",   "email": "...", "gpa": 3.5, ... },
# ]

# Feed to your LLM:
for record in dataset:
    prompt = f"Analyze this application: {json.dumps(record)}"
    # ... call your LLM API
```

---

## Changing the LLM

Edit `backend/.env`:

```dotenv
# Switch to Anthropic Claude:
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-opus-4-6

# Or GPT-4o-mini (cheaper):
LLM_PROVIDER=openai
OPENAI_MODEL=gpt-4o-mini
```

No code changes needed.

---

## Production Build

```bash
# Build frontend
cd frontend
npm run build         # outputs to frontend/dist/

# Run backend in production mode
cd backend
poetry run uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2
```

For serving the frontend build, you can use nginx or serve the `dist/` directory statically.

---

## Troubleshooting

**`ModuleNotFoundError`** after `poetry install`
→ Make sure you're using `poetry run` prefix, e.g., `poetry run uvicorn ...`

**HuggingFace model download slow on first run**
→ The `sentence-transformers/all-MiniLM-L6-v2` model (~80MB) downloads once and is cached at `~/.cache/huggingface/`

**CORS errors in browser**
→ Make sure `FRONTEND_URL=http://localhost:5173` in `.env` and backend is running on port 8000

**PDF extraction returns empty / garbled text**
→ The PDF may be scanned (image-only). Install Tesseract OCR for such files: `brew install tesseract` (macOS) or `sudo apt install tesseract-ocr` (Linux)

**Agent not finding fields**
→ Try a more specific prompt: "Extract student_name, date_of_birth, gpa, and phone_number"
