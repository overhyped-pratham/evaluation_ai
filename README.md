# EvalAI - AI-Assisted Handwritten Answer-Sheet Evaluation

EvalAI is a teacher-in-the-loop prototype that evaluates handwritten examination answer sheets. It processes question papers and answer sheets, extracts handwritten text, maps answers to questions, proposes rubric-bounded marks with evidence, and requires a teacher to review and approve every finalized sheet.

> **EvalAI is an assistant, not an examiner.** It does not autonomously approve a sheet or finalize marks.

## System Purpose

The system turns uploaded PDFs/images into a reviewable evaluation workflow:

1. A teacher creates an exam and uploads a question paper.
2. The question paper is extracted or manually edited and confirmed.
3. A handwritten answer sheet is uploaded.
4. OpenCV preprocesses pages, detects lines, and produces visual diagnostics.
5. Handwritten lines are OCR'd through a Kaggle batch job, local TrOCR, or a configured local/automatic mode.
6. OCR text is mapped to confirmed questions.
7. The hosted grading model proposes marks against rubric criteria and exact answer evidence.
8. Deterministic checks, review flags, anomaly detection, and audit history support teacher review.
9. The teacher edits marks, approves the sheet, optionally unlocks it, and exports results.

## High-Level Architecture

```mermaid
flowchart LR
    Teacher[Teacher / Operator] --> UI[React + Vite Teacher Dashboard]
    UI -->|HTTP / JSON / multipart| API[FastAPI API v1]

    API --> Exam[Exam and Question Paper Services]
    API --> Doc[Document and Preprocessing Services]
    API --> OCR[OCR / Batch / Local TrOCR Services]
    API --> Map[Question Mapping Service]
    API --> Grade[Rubric and Grading Services]
    API --> Review[Review / Approval / Audit Services]
    API --> Export[Excel / CSV / Annotation Export]

    Exam --> DB[(SQLite via SQLAlchemy)]
    Doc --> Storage[(Local File Storage)]
    OCR --> Storage
    Review --> DB
    Export --> DB

    Doc --> OpenCV[OpenCV Image Processing]
    OCR --> Kaggle[Kaggle TrOCR Batch Notebook]
    OCR --> LocalOCR[Local TrOCR Runner]
    Grade --> Groq[GroqCloud OpenAI-Compatible API]
    Grade --> Sympy[SymPy Deterministic Verifiers]
    Grade --> Retrieval[Retrieval / Reference Support]

    Kaggle -->|ocr_results.json| API
    LocalOCR --> API
    Groq -->|structured proposed marks| Grade
    API -->|SSE scan events| UI
    API -->|images / crops / PDFs| UI
```

## Runtime Components

### React Teacher Dashboard

- Located in `frontend/`.
- React 18, TypeScript, Vite, and Tailwind CSS.
- Uses `VITE_API_BASE_URL` for API access; defaults to `/api/v1`.
- Provides exam creation, question-paper upload/edit/confirmation, sheet upload, live scan progress, OpenCV proof, marking proof, evaluation summary, annotations, audit history, anomaly reporting, and CSV/Excel export.
- Uses Server-Sent Events from `/api/v1/sheets/{sheet_id}/events` for live scan/grading progress.

### FastAPI Application

- Located in `backend/app/main.py` and `backend/app/api/routes.py`.
- Runs the application at `/api/v1` and exposes `/health`.
- Uses FastAPI dependency injection for database sessions.
- Initializes SQLAlchemy tables at application startup.
- Supports CORS for the local Vite development server.
- Contains the HTTP contracts for exams, question papers, sheets, pages, OCR jobs, grading, review, annotations, verification, anomalies, and export.

### Service Layer

The backend is a modular monolith. Major services are under `backend/app/services/`:

- `document_service.py` - document upload and page rendering.
- `preprocessing_service.py` - OpenCV deskew, quality diagnostics, line detection, and image processing.
- `ocr_service.py` - OCR job export/import and line result handling.
- `question_paper_extraction.py` / `question_paper_service.py` - question-paper extraction and confirmation.
- `question_mapping_service.py` - maps OCR lines to confirmed question numbers.
- `rubric_service.py` - creates/activates rubric versions and criteria.
- `grading_service.py` - builds grading prompts, calls hosted reasoning, validates evidence, and writes proposed marks.
- `review_service.py` - teacher edits, approval, unlock, and audit operations.
- `annotation/*` - annotation placement, rendering, versioning, audit history, and PDF generation.
- `verification/*` - SymPy math, units, relevance, concept graph, and language checks.
- `retrieval_service.py` - retrieval/reference support.
- `anomaly_detector.py` - anomaly and drift reporting.
- `export_service.py` - CSV and Excel export.
- `kaggle_runner.py` / `local_trocr_runner.py` - OCR execution modes.
- `scan_events.py` - scan snapshot and SSE event generation.

### Persistence and Storage

- SQLAlchemy ORM models are in `backend/app/db/models.py`.
- The prototype uses SQLite by default (`DATABASE_URL=sqlite:///./data/evalai.db`).
- SQLite WAL and busy timeout pragmas are enabled for concurrent reads/writes.
- Local files are stored below `STORAGE_DIR`, defaulting to `data/storage/`.
- The database stores exams, question papers, questions, rubrics, criteria, answer sheets, pages, lines, OCR jobs, marks, audit entries, model runs, evaluation runs, and annotation versions.
- Uploaded PDFs/images, rendered page images, processed images, line crops, OCR packages, annotation PDFs, and generated exports are file-backed.

### Model and Policy Configuration

- `config/models.yaml` centralizes model capabilities, providers, model IDs, execution modes, revisions, schemas, thresholds, and enabled flags.
- `config/thresholds.yaml` centralizes page-processing, OCR, grading, upload, and auto-approval policy.
- `auto_approve_enabled` is `false`; teacher approval is mandatory.
- Secrets are read from environment variables and must not be placed in YAML files.

## Main Evaluation Data Flow

```mermaid
sequenceDiagram
    participant T as Teacher
    participant UI as React Dashboard
    participant API as FastAPI
    participant DB as SQLite / SQLAlchemy
    participant FS as Local Storage
    participant CV as OpenCV
    participant OCR as Kaggle / Local TrOCR
    participant LLM as GroqCloud
    participant V as Deterministic Verifiers

    T->>UI: Create exam and upload question paper
    UI->>API: POST question paper
    API->>FS: Save source
    API->>DB: Create paper and questions
    T->>UI: Edit / confirm questions
    UI->>API: PUT questions / POST confirm
    API->>DB: Store confirmed paper

    T->>UI: Upload answer sheet
    UI->>API: POST multipart sheet
    API->>FS: Save PDF/image
    API->>CV: Render pages, deskew, detect lines
    CV-->>API: Page quality, transforms, line crops
    API->>DB: Store pages and lines

    API->>OCR: Export pending lines / run configured OCR mode
    OCR-->>API: OCR text and status
    API->>DB: Update line OCR results
    API->>API: Map lines to confirmed questions

    T->>UI: Start evaluation
    UI->>API: POST start-evaluation
    API->>LLM: Structured rubric-bounded grading request
    LLM-->>API: Proposed marks, evidence, missing concepts
    API->>V: Validate math / units / relevance / concepts
    V-->>API: Verification results
    API->>DB: Store marks, evidence, review flags, audit
    API-->>UI: SSE events / scan snapshots

    T->>UI: Review evidence and edit marks
    UI->>API: PATCH marks
    T->>UI: Approve sheet
    UI->>API: POST approve
    API->>DB: Lock sheet and store approval
    T->>UI: Export CSV / Excel / annotation PDF
```

## OCR Execution Modes

The English OCR model is `microsoft/trocr-base-handwritten`.

### Manual Kaggle Batch

- The backend exports pending line crops into an OCR job package.
- The Kaggle notebook `kaggle/trocr_batch_inference.ipynb` runs inference.
- `ocr_results.json` is imported through the operator-protected API or CLI.
- This is the default/manual workflow and does not automatically start Kaggle when Evaluate is pressed.

### Local TrOCR

- `LOCAL_TROCR_ENABLED=true` enables the local runner.
- It can use an NVIDIA CUDA GPU or CPU depending on the installed PyTorch/runtime environment.
- The model may be downloaded/cached by Transformers/Hugging Face at runtime.
- The local runner is optional and is not included in the core backend requirements.

### Automatic Kaggle CLI

- `KAGGLE_AUTO_TRIGGER=true` enables the optional Kaggle CLI runner.
- It requires `kaggle` to be installed and `~/.kaggle/kaggle.json` to be configured.
- Dataset/kernel references and polling/timeout values come from environment settings.

## Grading and Review Architecture

The grading path separates proposal from approval:

- `question_mapping_service.py` associates OCR lines with confirmed questions.
- `rubric_service.py` ensures a question has an active rubric.
- `grading_service.py` requests structured output from the hosted model.
- Proposed marks, exact evidence, missing concepts, confidence hints, and model metadata are persisted.
- `verification/*` adds deterministic checks for math, units, relevance, concept graph, and language.
- `review_service.py` allows a teacher to edit marks and comments.
- `approve_sheet` locks the sheet and records approver/time.
- `unlock_sheet` records a reason and user before reopening.
- `audit_history.py` / `AuditEntry` preserve edit and approval history.
- `annotation/version_manager.py` creates versioned marking PDFs/images.

No result is automatically approved. `auto_approve_enabled` is hard-disabled by configuration.

## API Surface

The API is mounted under `/api/v1`. Key route groups include:

- `/exams` - exam create/list.
- `/exams/{exam_id}/question-paper` - question-paper upload/read.
- `/question-papers/{paper_id}/extract` and `/questions` - extraction/edit.
- `/question-papers/{paper_id}/confirm` - teacher confirmation.
- `/questions/{question_id}/rubrics` - rubric versions.
- `/exams/{exam_id}/sheets` and `/sheets` - answer-sheet upload/list.
- `/sheets/{sheet_id}/pages`, `/pages/{page_id}/diagnostics`, `/lines/{line_id}/crop` - OpenCV proof.
- `/sheets/{sheet_id}/scan-data`, `/events`, `/evaluation-summary` - live scan/evaluation state.
- `/sheets/{sheet_id}/start-evaluation` - starts mapping/grading workflow.
- `/ocr-jobs/*` - operator-protected batch export/import/run.
- `/marks/{mark_id}` - teacher mark edits.
- `/sheets/{sheet_id}/approve` / `/unlock` - approval lifecycle.
- `/sheets/{sheet_id}/annotations/*` - annotation versioning/PDF.
- `/exams/{exam_id}/export/*` - CSV/Excel export.
- `/verify/*` - deterministic verification endpoints.
- `/sheets/{sheet_id}/anomalies` and `/exams/{exam_id}/anomalies` - anomaly reports.
- `/audit` - audit history.

FastAPI's interactive documentation is available at `/docs` when the server is running.

## Directory Layout

```text
evalai/
|-- backend/app/
|   |-- api/routes.py              # HTTP routes and workflow orchestration
|   |-- core/config.py             # environment settings and YAML loaders
|   |-- db/models.py               # SQLAlchemy schema
|   |-- db/session.py              # engine, sessions, SQLite pragmas
|   |-- schemas/contracts.py       # API request/response contracts
|   `-- services/                  # document, OCR, grading, review, export, etc.
|-- frontend/src/
|   |-- App.tsx                    # dashboard composition
|   |-- services/api.ts            # typed API client
|   `-- components/                # scan, proof, summary, paper panels
|-- config/
|   |-- models.yaml                # model registry
|   `-- thresholds.yaml            # validation/review policy
|-- kaggle/trocr_batch_inference.ipynb
|-- scripts/                       # OCR, grading, smoke, and E2E helpers
|-- docs/                          # repository/model/dataset evaluation records
|-- data/                          # local SQLite/storage (ignored/generated)
|-- .env.example                   # environment template
`-- README.md
```

## Local Setup

### Prerequisites

- Python 3.11+ recommended.
- Node.js 18+ and npm.
- A GroqCloud API key for live hosted grading.
- Optional Kaggle account/notebook access for batch OCR.

### Backend

```bash
cd E:\evalai
python -m venv .venv
.venv\Scripts\activate
pip install -r backend\requirements.txt
copy .env.example .env
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

On Linux/macOS, activate with `source .venv/bin/activate` and use `/` paths.

### Frontend

```bash
cd E:\evalai\frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend reads `VITE_API_BASE_URL`, defaulting to `/api/v1`. For a separate backend host, set it in `frontend/.env` or the shell.

### Environment

Copy `.env.example` to `.env` and configure:

- `GROQ_API_KEY` - live grading API key.
- `GROQ_MODEL` - defaults to `openai/gpt-oss-120b`.
- `GROQ_BASE_URL` - defaults to GroqCloud's OpenAI-compatible endpoint.
- `DATABASE_URL` - defaults to local SQLite.
- `STORAGE_DIR` - local file storage.
- `OPERATOR_API_TOKEN` - protects OCR batch export/import/run endpoints.
- `LOCAL_TROCR_ENABLED` / `LOCAL_TROCR_MODEL_ID` - optional local OCR.
- `KAGGLE_AUTO_TRIGGER` / dataset/kernel references - optional automatic Kaggle CLI.
- `VITE_API_BASE_URL` - frontend API URL.

Never commit `.env`, API keys, Kaggle credentials, or operator tokens.

## Validation and Testing

```bash
cd E:\evalai
pytest
cd frontend
npm run build
```

The repository includes smoke/E2E helpers under `scripts/`, including full workflow, Groq, OpenCV, OCR evaluation, grading evaluation, and CBSE sample runs. These scripts may require configured API keys, sample files, or optional dependencies.

## Deployment Notes

This repository is currently a prototype architecture:

- The default deployment is a local FastAPI process plus Vite dev server.
- SQLite and local filesystem storage are suitable for a single-node prototype, not horizontal scale.
- A production deployment would replace SQLite with a managed database and local files with object storage.
- The hosted grading model is external; API credentials and network availability are required.
- OCR batch execution is external/manual by default.
- Authentication/authorization is not a complete multi-user production identity system.
- `OPERATOR_API_TOKEN` protects selected OCR operator endpoints but the teacher dashboard is not a production IAM layer.
- Production hardening should add user identity, RBAC, TLS, rate limiting, secret management, backups, observability, and audit retention.

## Safety and Human-in-the-loop Policy

- Teacher confirmation is required before question-paper structure is treated as authoritative.
- Marks are proposals until a teacher reviews them.
- Exact evidence and review flags are preserved with proposed marks.
- Deterministic verification supplements, but does not replace, teacher judgment.
- Every sheet approval is recorded with approver and timestamp.
- Unlocking records a reason and user.
- Auto-approval is disabled.
