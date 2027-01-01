# EvalAI — AI-Assisted Handwritten Answer-Sheet Evaluation

EvalAI is a teacher-in-the-loop prototype for evaluating handwritten examination answer sheets. It extracts text and question structures, proposes rubric-bounded marks with exact answer evidence, and requires teacher approval for every result.

> **Important:** EvalAI is an **assistant, not an examiner**. No result is ever finalized or approved autonomously.

## Current Status
- Phase 1 repository structure, configuration (`config/models.yaml`, `config/thresholds.yaml`), evaluation records (`docs/`), and backend scaffold in progress.
- **English Handwriting OCR (`microsoft/trocr-base-handwritten`):** Implemented as a **manually triggered Kaggle GPU batch workflow** — pressing Evaluate does **not** automatically trigger Kaggle.
- **Grading Reasoning Model (`openai/gpt-oss-120b`):** Configured via GroqCloud OpenAI-compatible API (`GROQ_API_KEY`). No local large model weights are downloaded on developer laptops.

## Directory Layout
- `backend/` — FastAPI monolith (`document`, `preprocessing`, `ocr`, `question_paper`, `question_mapping`, `rubric`, `grading`, `review`, `export`, `retrieval`)
- `frontend/` — React + Vite + TypeScript + Tailwind teacher dashboard
- `config/` — Model registry (`models.yaml`) and validation thresholds (`thresholds.yaml`)
- `docs/` — Repository/model/dataset evaluation records
- `kaggle/` — Manually triggered TrOCR batch inference notebook
- `scripts/` — CLI helpers for OCR export/import and reproducible evaluation

## Environment Setup
Copy `.env.example` to `.env` and fill in your secrets (never commit `.env`):
- `GROQ_API_KEY` — Required for live grading via GroqCloud (`openai/gpt-oss-120b`)
- `GROQ_MODEL` — Defaults to `openai/gpt-oss-120b`
- `GROQ_BASE_URL` — Defaults to `https://api.groq.com/openai/v1`
