# Repository & Library Evaluation

**Date checked:** 2026-12-29  
**Purpose:** Track open-source dependencies and candidate repositories before adopting them into EvalAI.

| Component / Repo | URL | EvalAI Requirement | Licence | Integration Plan & Notes | Risks / Watchouts | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| FastAPI | https://github.com/fastapi/fastapi | Backend monolith REST API, Pydantic validation, background tasks | MIT | Core backend framework under `backend/app/`. | Keep route handlers thin; isolate model calls in service adapters. | **Adopt** |
| `pypdfium2` | https://github.com/pypdfium2-team/pypdfium2 | F1/F2 PDF page splitting at 300 DPI | Apache-2.0 / BSD-3 | Primary PDF renderer inside `document_service.py` (preinstalled `5.9.0` on Python 3.14.2). | Permissive licence; no AGPLv3 copyleft risk. | **Adopt** |
| PyMuPDF (`pymupdf`) | https://github.com/pymupdf/PyMuPDF | F1/F2 PDF page splitting (replaced) | Dual: **AGPLv3** or Commercial | Replaced by `pypdfium2` due to AGPLv3 licence risk and large 63 MB wheel on Python 3.14. | Copyleft risk and heavy optional dependencies (`onnxruntime`). | **Reject (replaced by `pypdfium2`)** |
| OpenCV (`opencv-python-headless`) | https://github.com/opencv/opencv-python | F3/F4/F5 preprocessing, deskew, blur/contrast quality scoring, line detection, Phase 2 flowchart CV | Apache-2.0 | Local classical CV inside `preprocessing_service.py` and `ocr_service.py`. | Verify wheel availability on Python 3.14 on Windows before locking versions. | **Adopt** |
| FAISS (`faiss-cpu`) | https://github.com/facebookresearch/faiss | Phase 2 textbook RAG vector search | MIT | Local index inside `retrieval_service.py` (Phase 2). | Verify Windows Python 3.14 wheel availability; may need Python 3.11/3.12 venv. | **Adopt (Phase 2)** |
| `groq` / OpenAI-compatible `httpx` | https://github.com/groq/groq-python | §10.5 hosted `openai/gpt-oss-120b` grading calls | Apache-2.0 | Wrap inside `grading_service.py` adapter using `GROQ_BASE_URL` and `GROQ_API_KEY`. | Enforce strict JSON schema, bounded retries, timeouts, and deterministic backend validation. | **Adopt** |
| `openpyxl` | https://foss.heptagon.net/openpyxl/openpyxl | F25 Excel export (one row per student, one column per question, summary sheet) | MIT | Used inside `export_service.py` with CSV fallback. | Ensure exported totals always recalculate from persisted authoritative marks. | **Adopt** |
| React + Vite + TypeScript + Tailwind | https://github.com/vitejs/vite | §14 Teacher dashboard & review UI | MIT | Frontend SPA under `frontend/`. | Keep AI-proposed vs teacher-approved marks visually distinct. | **Adopt** |
| `IIIT-INDIC-HW-WORDS` (dataset) | https://huggingface.co/datasets/c3rl/IIIT-INDIC-HW-WORDS-Hindi | §15 Hindi OCR CER evaluation | CC-BY-4.0 (community mirror; verify original terms) | Evaluation-only benchmark dataset; never commit raw dataset to Git. | Verify attribution and dataset access terms before use. | **Reference only (eval)** |

## Policy Reminder
- Never vendor large external repos without reviewing license and security scripts.
- Pin repository commits / package versions once verified in the active environment.
