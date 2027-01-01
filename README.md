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

## System Design

### Design Goals and Constraints

- **Teacher-in-the-loop by construction.** The backend separates AI *proposals* from teacher *approval*. `auto_approve_enabled` is hard-disabled; a sheet is locked only by `POST /sheets/{sheet_id}/approve`, and every lock/unlock is audited.
- **Evidence-grounded, rubric-bounded grading.** The grading model receives only the question text, active rubric criteria, and mapped student OCR lines. Output is validated deterministically before any mark is persisted: criterion IDs must match, marks must lie within `[0, criterion.max_marks]`, the question total cannot exceed `question.max_marks`, and `ocr_text` evidence quotes must be exact substrings of the referenced OCR lines (whitespace/case normalization per `config/thresholds.yaml`).
- **Fail closed on prerequisites.** Grading requires: (1) a teacher-confirmed question paper, (2) completed OCR lines, (3) mapped answer lines for the question, and (4) `GROQ_API_KEY` configured. Approval requires no stale marks and at least one mark.
- **Resumable, inspectable OCR.** OCR is an explicit job (`OcrJob`) with a versioned ZIP package and `ocr_results.json` contract, so it can be run manually on Kaggle, automatically via Kaggle CLI, or locally with TrOCR without changing downstream grading logic.
- **Local-first prototype.** SQLite (WAL) and local file storage keep the system runnable on a single machine while keeping persistence behind SQLAlchemy and storage access behind service helpers.

### Layered Architecture

```mermaid
flowchart TB
    subgraph Client["Presentation Layer"]
        UI["React 18 + TypeScript + Vite<br/>Teacher Dashboard"]
        SSE["EventSource client<br/>Live scan events"]
    end

    subgraph API["API Layer (FastAPI)"]
        Routes["REST /api/v1 routes<br/>validation + orchestration"]
        Guard["Operator token guard"]
        Health["/health"]
    end

    subgraph Services["Service Layer"]
        DocSvc["Document + Preprocessing"]
        PaperSvc["Question Paper + Rubric"]
        OcrSvc["OCR Batch / Local TrOCR / Kaggle"]
        MapSvc["Question Mapping"]
        GradeSvc["Dynamic Grading"]
        VerifySvc["Deterministic Verification"]
        ReviewSvc["Review + Approval + Audit"]
        AnnSvc["Annotations + Versioning"]
        ExportSvc["CBSE OSM Export"]
        ScanSvc["Scan Snapshot + SSE Events"]
        AnomalySvc["Anomaly + Drift Detection"]
    end

    subgraph Data["Domain and Persistence"]
        ORM["SQLAlchemy ORM Models"]
        Sessions["Session-per-request +<br/>background session factory"]
    end

    subgraph Infra["Infrastructure and External Services"]
        DB[("SQLite (WAL)")]
        FS[("Local file storage")]
        OpenCV["OpenCV + Pillow"]
        TrOCR["Kaggle TrOCR / Local TrOCR"]
        Groq["GroqCloud GPT-OSS 120B"]
        SymPy["SymPy"]
    end

    UI --> Routes
    SSE --> Routes
    Routes --> Guard
    Routes --> Services
    DocSvc --> OpenCV
    DocSvc --> FS
    OcrSvc --> TrOCR
    OcrSvc --> FS
    GradeSvc --> Groq
    GradeSvc --> VerifySvc
    VerifySvc --> SymPy
    Services --> ORM
    ORM --> Sessions
    Sessions --> DB
    AnnSvc --> FS
    ExportSvc --> ORM
    ScanSvc --> ORM
    ScanSvc --> UI
```

### Component Responsibilities

| Layer | Component | Responsibility |
| --- | --- | --- |
| Presentation | React dashboard (`frontend/src/`) | Exam/question-paper management, sheet upload, live scan visualization, marking proof, review, annotations, export |
| API | `backend/app/api/routes.py` | HTTP contracts, request validation, operator auth, workflow orchestration, background task scheduling, HTTP error mapping |
| API | `backend/app/main.py` | App factory, CORS, router mounting, `/health` |
| Service | `document_service.py` | Upload validation, safe filename handling, storage containment, PDF/image page splitting |
| Service | `preprocessing_service.py` | Deskew, page quality diagnostics, processed page rendering, crop transforms |
| Service | `question_paper_extraction.py` / `question_paper_service.py` | Question-paper extraction, hierarchy validation, manual edits, confirmation gate |
| Service | `rubric_service.py` | Versioned rubrics and dynamic rubric creation with strict max-mark validation |
| Service | `ocr_service.py` | Line detection, OCR job packaging, idempotent result import, stale-mark invalidation on OCR edits |
| Service | `kaggle_runner.py` / `local_trocr_runner.py` | OCR execution adapters that both feed the same import contract |
| Service | `question_mapping_service.py` | Question-number marker detection and line-to-question mapping |
| Service | `grading_service.py` | Prompt assembly, hosted model calls, strict JSON/schema validation, mark persistence |
| Service | `review_service.py` | Teacher mark edits, approval/lock, unlock with reason, audit entries |
| Service | `annotation/*` | Placement, rendering, PDF generation, immutable annotation versions, audit history |
| Service | `scan_events.py` | Snapshot building, pipeline status, SSE publish/subscribe |
| Service | `export_service.py` | Active-paper selection, natural question ordering, Excel/CSV export |
| Service | `anomaly_detector.py` | Unchecked-answer, deduction-invariant, and scoring-drift checks |
| Service | `verification/*` | SymPy math, unit, relevance, concept-graph, and language checks |
| Domain | `db/models.py`, `schemas/contracts.py` | SQLAlchemy entities, Pydantic boundary contracts |
| Infra | `core/config.py`, `config/*.yaml` | Environment settings, model registry, policy thresholds |

### Data Model

```mermaid
erDiagram
    EXAM ||--o{ QUESTION_PAPER : has
    EXAM ||--o{ ANSWER_SHEET : has
    EXAM ||--o{ OCR_JOB : tracks
    QUESTION_PAPER ||--o{ QUESTION : contains
    QUESTION ||--o{ RUBRIC : versions
    RUBRIC ||--o{ CRITERION : defines
    ANSWER_SHEET ||--o{ PAGE : contains
    ANSWER_SHEET ||--o{ MARK : receives
    ANSWER_SHEET ||--o{ ANNOTATION_VERSION : snapshots
    PAGE ||--o{ LINE : contains
    QUESTION ||--o{ LINE : mapped_to
    QUESTION ||--o{ MARK : scored_by
    CRITERION ||--o{ MARK : evaluated_by

    EXAM {
        string id PK
        string name
        string subject
        string language
        string status
    }
    QUESTION_PAPER {
        string id PK
        string exam_id FK
        string source_file
        bool is_confirmed
        string confirmed_by
    }
    QUESTION {
        string id PK
        string paper_id FK
        string number
        float max_marks
        bool has_diagram
    }
    RUBRIC {
        string id PK
        string question_id FK
        int version
        bool is_active
    }
    CRITERION {
        string id PK
        string rubric_id FK
        string name
        float max_marks
    }
    ANSWER_SHEET {
        string id PK
        string exam_id FK
        string anonymized_student_ref
        string status
        bool is_locked
        string approved_by
        datetime approved_at
    }
    PAGE {
        string id PK
        string sheet_id FK
        int page_number
        string image_path
        string processed_image_path
        float quality_score
        float skew_angle_deg
    }
    LINE {
        string id PK
        string page_id FK
        string question_id FK
        int line_order
        string text
        string ocr_status
        string mapping_status
        bool needs_review
    }
    MARK {
        string id PK
        string sheet_id FK
        string question_id FK
        string criterion_id FK
        float awarded
        float configured_max
        string status
        bool is_teacher_edited
    }
    OCR_JOB {
        string id PK
        string exam_id FK
        string status
        string package_path
        string model_id
    }
    ANNOTATION_VERSION {
        string id PK
        string sheet_id FK
        int version
        string trigger
        float total_awarded
        string pdf_path
    }
```

Supporting tables not shown: `AuditEntry` (immutable action log), `ModelRun` (provider/model/latency/input hash), `EvaluationRun` (dataset metric snapshots).

### Processing Pipeline

| Stage | Trigger | Core logic | Persisted result | Gate to next stage |
| --- | --- | --- | --- | --- |
| 1. Question paper | `POST /exams/{id}/question-paper` | Save file, split pages, extract or accept manual questions | `QuestionPaper`, `Question` | Teacher confirms (`POST /question-papers/{id}/confirm`) |
| 2. Sheet ingest | `POST /exams/{id}/sheets` | Validate upload, render pages at 300 DPI, deskew, quality diagnostics, line detection/crops | `AnswerSheet`, `Page`, `Line` | Lines exist; OCR scheduled/exported |
| 3. OCR | Auto/manual/operator endpoint | Package ZIP -> run TrOCR (Kaggle or local) -> import `ocr_results.json` | `OcrJob`, updated `Line` OCR fields | Completed lines available |
| 4. Mapping | `start-evaluation` / `map-questions` / post-OCR | Detect question markers (`Q1`, `2(a)`, `(i)`, OCR-confusion fixes), propagate context | `Line.question_id`, `mapping_status` | Mapped lines for confirmed questions |
| 5. Grading | `start-evaluation` / `grade` | Active rubric lookup, prompt assembly, strict schema validation, evidence check | `Mark` (`ai_proposed`), `ModelRun`, audit | Teacher review |
| 6. Review | `PATCH /marks/{id}`, `PATCH /lines/{id}`, approve/unlock | Edit within bounds, invalidate stale marks on OCR edits, lock/unlock with audit | Updated `Mark`, `AnswerSheet`, audit | Approval unlocks export |
| 7. Annotations & export | `annotations/*`, `export/*` | Render immutable versioned annotated pages/PDF; OSM Excel/CSV from active paper | `AnnotationVersion`, files | Terminal |

### State Machines and Invariants

- **Question paper:** `awaiting_teacher_confirmation` -> `confirmed`; editing questions resets to `edited_requires_reconfirmation`.
- **Sheet:** `awaiting_ocr_batch`/`awaiting_kaggle_run` -> evaluated -> `approved` (locked) -> `needs_reapproval` (unlocked with reason).
- **OCR job:** `queued` -> `prepared_for_kaggle` -> `scheduled_kaggle_run`/`local_loading_model` -> `running`/`local_running` -> `polling`/`processing_result` -> `completed`/`partially_completed`/`failed`.
- **Stale marks:** editing OCR text after grading sets existing marks to `stale_regrade_required`; approval is blocked until re-graded. Re-importing changed OCR text invalidates affected marks.
- **No silent overwrite:** `grade_question_for_sheet` refuses to re-grade a question with teacher-edited or approved marks and refuses locked sheets.
- **Rubric integrity:** criterion maxima must sum exactly to `question.max_marks`.

### Concurrency, Storage, and Failure Handling

- **Database sessions:** one SQLAlchemy session per request via `get_db()`. Background work opens its own session from a factory bound to the same engine and calls `rollback()` after per-question failures so subsequent work is not poisoned.
- **SQLite:** WAL journal mode and 30s busy timeout support concurrent readers and background writers on a single node.
- **SSE:** subscribers are registered per sheet with a bounded queue (500). `publish_sheet_event` is thread-safe (`loop.call_soon_threadsafe`) and drops the oldest queued event if a slow client fills the queue. The stream replays current DB state, then stays alive with keep-alives.
- **Files:** original uploads and source pages are never modified in place. Generated artifacts are namespaced: `data/storage/papers/{exam_id}/`, `sheets/{exam_id}/`, `ocr_batches/{job_id}/`, and `annotations/{sheet_id}/vNNN/`. Annotation versions are append-only.
- **Upload safety:** extension allow-list, size limits, sanitized filenames, UUID prefixes, and resolved-path containment under `STORAGE_DIR`.
- **External failures:** Groq failures surface as `503` with retries; Kaggle/operator errors as `503`; validation failures as `422`; lock conflicts as `409`; annotation generation failures degrade gracefully on review/approve endpoints and return `400` when explicitly requested.

### Deployment Topology

```mermaid
flowchart LR
    subgraph Workstation["Single-node prototype"]
        Browser["Browser<br/>http://localhost:5173"]
        Vite["Vite dev server"]
        Uvicorn["Uvicorn<br/>FastAPI :8000"]
        SQLite[("data/evalai.db")]
        Storage[("data/storage/")]
    end

    Browser --> Vite
    Vite -->|/api/v1 proxy or VITE_API_BASE_URL| Uvicorn
    Uvicorn --> SQLite
    Uvicorn --> Storage
    Uvicorn -->|HTTPS| GroqCloud["GroqCloud API"]
    Uvicorn -.->|optional CLI| Kaggle["Kaggle kernel"]
```

**Production scaling path:** move from SQLite to PostgreSQL; move local files to object storage; replace FastAPI `BackgroundTasks` with a durable queue/worker pool; put OCR execution on GPU workers; add OIDC/SSO + role-based access control, TLS, rate limiting, secret manager, structured logs/metrics/traces, and database/file backups. The service boundaries above map directly to those workers.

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
