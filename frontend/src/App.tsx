import { useEffect, useState } from "react";
import { EvaluationSummaryPanel } from "./components/EvaluationSummaryPanel";
import { LiveAnswerSheetScanner } from "./components/LiveAnswerSheetScanner";
import { MarkingProofPanel } from "./components/MarkingProofPanel";
import { OpenCvProofPanel } from "./components/OpenCvProofPanel";
import { QuestionPaperPanel } from "./components/QuestionPaperPanel";
import { api, AuditEntry, Exam, HealthStatus, QuestionPaperResponse, SheetSummary } from "./services/api";

type Stage = "setup" | "sheets" | "evaluate" | "records";
type SetupView = "paper" | "exam" | "rubric";
type SheetsView = "upload" | "opencv";
type EvaluateView = "scan" | "marked" | "summary";
type RecordsView = "export" | "anomalies" | "audit";

interface ExamAnomalyReport {
  exam_id: string;
  sheet_count: number;
  flagged_sheet_count: number;
  total_anomaly_count: number;
  drift_alert: {
    anomaly_type: string;
    risk_score: number;
    recent_mean: number;
    benchmark_mean: number;
    z_score: number;
    description: string;
  } | null;
  sheet_anomalies: Array<{
    sheet_id: string;
    exam_id: string;
    anomaly_count: number;
    requires_review: boolean;
    anomalies: Array<{
      anomaly_type: string;
      question_number?: string;
      risk_score: number;
      description: string;
    }>;
  }>;
}

export default function App() {
  const [stage, setStage] = useState<Stage>("evaluate");
  const [setupView, setSetupView] = useState<SetupView>("paper");
  const [sheetsView, setSheetsView] = useState<SheetsView>("upload");
  const [evaluateView, setEvaluateView] = useState<EvaluateView>("scan");
  const [recordsView, setRecordsView] = useState<RecordsView>("export");

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthFailed, setHealthFailed] = useState(false);
  const [exams, setExams] = useState<Exam[]>([]);
  const [selectedExamId, setSelectedExamId] = useState<string>("");
  const [audit, setAudit] = useState<AuditEntry[]>([]);
  const [anomalyReport, setAnomalyReport] = useState<ExamAnomalyReport | null>(null);
  const [message, setMessage] = useState<string>("");
  const [error, setError] = useState<string>("");

  // Exam form
  const [examName, setExamName] = useState("");
  const [examSubject, setExamSubject] = useState("Physics");
  const [examLang, setExamLang] = useState("en");

  // Sheet upload & manual Kaggle batch state
  const [studentRef, setStudentRef] = useState("STU-001");
  const [sheetFile, setSheetFile] = useState<File | null>(null);
  const [uploadingSheet, setUploadingSheet] = useState(false);
  const [sheets, setSheets] = useState<SheetSummary[]>([]);
  const [selectedSheetId, setSelectedSheetId] = useState("");
  const [questionPaper, setQuestionPaper] = useState<QuestionPaperResponse | null>(null);
  const [lastJobId, setLastJobId] = useState("");
  const [ocrResultFile, setOcrResultFile] = useState<File | null>(null);
  const [operatorToken, setOperatorToken] = useState("");

  // Rubric live sum validator preview
  const [questionMax, setQuestionMax] = useState(10);
  const [criteria, setCriteria] = useState([
    { name: "Conceptual correctness", max_marks: 4 },
    { name: "Explanation", max_marks: 3 },
    { name: "Mathematical expression", max_marks: 3 },
  ]);
  const criteriaSum = criteria.reduce((acc, c) => acc + Number(c.max_marks || 0), 0);

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    const checkHealth = () => {
      api
        .health()
        .then((res) => {
          if (!active) return;
          setHealth(res);
          setHealthFailed(false);
        })
        .catch(() => {
          if (!active) return;
          setHealth(null);
          setHealthFailed(true);
          timer = window.setTimeout(checkHealth, 5000);
        });
    };
    checkHealth();
    Promise.all([
      api.listExams().catch(() => [] as Exam[]),
      api.listAllSheets().catch(() => [] as SheetSummary[]),
    ]).then(([examRows, sheetRows]) => {
      if (!active) return;
      setExams(examRows);
      setSheets(sheetRows);
      if (sheetRows.length > 0) {
        const latest = sheetRows[0];
        setSelectedSheetId(latest.sheet_id);
        setSelectedExamId(latest.exam_id ?? examRows[0]?.id ?? "");
      } else if (examRows.length > 0) {
        setSelectedExamId(examRows[0].id);
        setStage("setup");
      } else {
        setStage("setup");
        setSetupView("exam");
      }
    });
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (stage === "records" && recordsView === "audit") {
      api.listAudit().then(setAudit).catch((e) => setError(String(e)));
    }
    if (stage === "records" && recordsView === "anomalies" && selectedExamId) {
      api.getExamAnomalies(selectedExamId).then(setAnomalyReport).catch((e) => setError(String(e)));
    }
  }, [stage, recordsView, selectedExamId]);

  useEffect(() => {
    if (!selectedExamId) {
      setQuestionPaper(null);
      return;
    }
    api
      .getQuestionPaper(selectedExamId)
      .then(setQuestionPaper)
      .catch(() => setQuestionPaper(null));
  }, [selectedExamId]);

  function handleSelectSheet(sheetId: string) {
    setSelectedSheetId(sheetId);
    const match = sheets.find((s) => s.sheet_id === sheetId);
    if (match?.exam_id && match.exam_id !== selectedExamId) {
      setSelectedExamId(match.exam_id);
    }
  }

  function handleSelectExam(examId: string) {
    setSelectedExamId(examId);
    setError("");
    setMessage("");
    const firstSheetForExam = sheets.find((s) => s.exam_id === examId);
    setSelectedSheetId(firstSheetForExam?.sheet_id ?? "");
  }

  async function handleCreateExam(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setMessage("");
    try {
      const created = await api.createExam({ name: examName, subject: examSubject, language: examLang });
      setExams((prev) => [...prev, created]);
      setSelectedExamId(created.id);
      setExamName("");
      setSetupView("paper");
      setMessage(`Created exam "${created.name}". Next, upload and confirm the question paper.`);
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleUploadSheet(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedExamId || !sheetFile) return;
    setError("");
    setMessage("");
    setUploadingSheet(true);
    try {
      const res = await api.uploadSheet(selectedExamId, studentRef, examLang, sheetFile);
      const updatedSheets = await api.listAllSheets();
      setSheets(updatedSheets);
      setSelectedSheetId(res.sheet_id);
      setSheetFile(null);
      setMessage(
        `Processed sheet ${res.sheet_id} (${res.page_count} page(s), ${res.total_lines} line(s)).`
      );
      setStage("evaluate");
      setEvaluateView("scan");
    } catch (err) {
      setError(String(err));
    } finally {
      setUploadingSheet(false);
    }
  }

  async function handleExportOcr() {
    if (!selectedExamId) return;
    setError("");
    setMessage("");
    try {
      const res = await api.exportOcrJob(selectedExamId, operatorToken || undefined);
      setLastJobId(res.job_id);
      setMessage(`Exported Kaggle OCR batch ${res.job_id} (${res.line_count} lines). Download at ${res.download_url}`);
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleImportOcr(e: React.FormEvent) {
    e.preventDefault();
    if (!lastJobId || !ocrResultFile) return;
    setError("");
    setMessage("");
    try {
      const res = await api.importOcrResults(lastJobId, ocrResultFile, operatorToken || undefined);
      setMessage(`Imported ${res.job_id}: status=${res.status}, succeeded=${res.succeeded}, failed=${res.failed}.`);
    } catch (err) {
      setError(String(err));
    }
  }

  const activeExamSheets = selectedExamId ? sheets.filter((s) => !s.exam_id || s.exam_id === selectedExamId) : sheets;
  const isLiveScanFullStage = stage === "evaluate" && evaluateView === "scan";

  const workflowSteps: Array<{ id: Stage; step: string; label: string; meta: string }> = [
    {
      id: "setup",
      step: "1",
      label: "Setup",
      meta: questionPaper?.is_confirmed ? "Paper confirmed" : selectedExamId ? "Paper pending" : "No exam",
    },
    {
      id: "sheets",
      step: "2",
      label: "Sheets & OCR",
      meta: `${activeExamSheets.length} sheet${activeExamSheets.length === 1 ? "" : "s"}`,
    },
    {
      id: "evaluate",
      step: "3",
      label: "Evaluate",
      meta: selectedSheetId ? "Active" : "Select sheet",
    },
    {
      id: "records",
      step: "4",
      label: "Records & Export",
      meta: "Audit & QA",
    },
  ];

  const subTabs =
    stage === "setup"
      ? ([
          ["paper", "Question Paper"],
          ["exam", "Exam Details"],
          ["rubric", "Rubric Validator"],
        ] as Array<[string, string]>)
      : stage === "sheets"
        ? ([
            ["upload", "Upload & Kaggle OCR"],
            ["opencv", "OpenCV Proof"],
          ] as Array<[string, string]>)
        : stage === "evaluate"
          ? ([
              ["scan", "Live Scan"],
              ["marked", "Marked Proof"],
              ["summary", "Summary"],
            ] as Array<[string, string]>)
          : ([
              ["export", "Export Marks"],
              ["anomalies", "QA Anomalies"],
              ["audit", "Audit Trail"],
            ] as Array<[string, string]>);

  const activeSubTab =
    stage === "setup"
      ? setupView
      : stage === "sheets"
        ? sheetsView
        : stage === "evaluate"
          ? evaluateView
          : recordsView;

  function setActiveSubTab(val: string) {
    if (stage === "setup") setSetupView(val as SetupView);
    else if (stage === "sheets") setSheetsView(val as SheetsView);
    else if (stage === "evaluate") setEvaluateView(val as EvaluateView);
    else setRecordsView(val as RecordsView);
  }

  return (
    <div className="min-h-screen bg-[#f8f7f4] text-stone-900">
      {/* Primary header: calm editorial chrome */}
      <header className="sticky top-0 z-30 border-b border-stone-200 bg-white">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-5">
          <div className="flex items-center gap-4 min-w-0">
            <span className="text-[15px] font-semibold tracking-tight text-stone-900">EvalAI</span>
            <span className="h-4 w-px bg-stone-200" />
            {exams.length > 0 ? (
              <select
                aria-label="Active exam"
                value={selectedExamId}
                onChange={(e) => handleSelectExam(e.target.value)}
                className="max-w-[260px] truncate rounded-md border border-stone-200 bg-stone-50 px-2.5 py-1 text-xs font-medium text-stone-800 focus:border-[#1e3a5f] focus:outline-none"
              >
                {exams.map((ex) => (
                  <option key={ex.id} value={ex.id}>
                    {ex.name} ({ex.subject})
                  </option>
                ))}
              </select>
            ) : (
              <span className="text-xs text-stone-500">No exams created</span>
            )}
          </div>

          <nav aria-label="Evaluation workflow" className="hidden items-center gap-1 md:flex">
            {workflowSteps.map((ws) => {
              const active = stage === ws.id;
              return (
                <button
                  key={ws.id}
                  type="button"
                  onClick={() => setStage(ws.id)}
                  className={`flex items-center gap-2 rounded-md px-3 py-1.5 text-left transition ${
                    active
                      ? "bg-[#1e3a5f] text-white"
                      : "text-stone-600 hover:bg-stone-100 hover:text-stone-900"
                  }`}
                >
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-semibold ${
                      active ? "bg-white/20 text-white" : "bg-stone-200/80 text-stone-700"
                    }`}
                  >
                    {ws.step}
                  </span>
                  <span className="text-xs font-medium whitespace-nowrap">{ws.label}</span>
                  <span
                    className={`hidden text-[11px] xl:inline ${
                      active ? "text-stone-200" : "text-stone-400"
                    }`}
                  >
                    {ws.meta}
                  </span>
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <span
              className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                health?.groq_configured
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : healthFailed
                    ? "border-amber-200 bg-amber-50 text-amber-800"
                    : !health
                      ? "border-stone-200 bg-stone-50 text-stone-600"
                      : "border-rose-200 bg-rose-50 text-rose-800"
              }`}
            >
              {health?.groq_configured
                ? `Model: ${health.groq_model}`
                : healthFailed
                  ? "API unreachable"
                  : !health
                    ? "Connecting..."
                    : "API key unset"}
            </span>
          </div>
        </div>

        {/* Mobile workflow bar */}
        <div className="flex items-center gap-1 overflow-x-auto border-t border-stone-100 px-4 py-1.5 md:hidden">
          {workflowSteps.map((ws) => (
            <button
              key={ws.id}
              type="button"
              onClick={() => setStage(ws.id)}
              className={`whitespace-nowrap rounded px-2.5 py-1 text-xs font-medium ${
                stage === ws.id ? "bg-[#1e3a5f] text-white" : "text-stone-600 hover:bg-stone-100"
              }`}
            >
              {ws.step}. {ws.label}
            </button>
          ))}
        </div>

        {/* Secondary sub-view bar for active stage */}
        <div className="border-t border-stone-200 bg-[#f8f7f4]">
          <div className="mx-auto flex h-10 max-w-[1440px] items-center justify-between px-5">
            <div className="flex items-center gap-5 overflow-x-auto">
              {subTabs.map(([key, label]) => {
                const isActive = activeSubTab === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setActiveSubTab(key)}
                    className={`relative h-10 whitespace-nowrap text-xs font-medium transition ${
                      isActive ? "text-[#1e3a5f]" : "text-stone-500 hover:text-stone-800"
                    }`}
                  >
                    {label}
                    {isActive && (
                      <span className="absolute inset-x-0 bottom-0 h-0.5 bg-[#1e3a5f]" />
                    )}
                  </button>
                );
              })}
            </div>
            <span className="hidden text-[11px] text-stone-500 sm:inline">
              Teacher approval required before any mark is finalized
            </span>
          </div>
        </div>
      </header>

      {/* Alerts */}
      {(message || error) && (
        <div className="mx-auto max-w-[1440px] px-5 pt-4">
          {message && (
            <div className="flex items-center justify-between rounded-md border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-900">
              <span>{message}</span>
              <button
                type="button"
                onClick={() => setMessage("")}
                className="ml-4 text-xs font-medium text-emerald-800 hover:underline"
              >
                Dismiss
              </button>
            </div>
          )}
          {error && (
            <div className="flex items-center justify-between rounded-md border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm text-rose-900">
              <span>{error}</span>
              <button
                type="button"
                onClick={() => setError("")}
                className="ml-4 text-xs font-medium text-rose-800 hover:underline"
              >
                Dismiss
              </button>
            </div>
          )}
        </div>
      )}

      {/* Stage 3 / Live Scan keeps full-width canvas for image inspection */}
      {isLiveScanFullStage ? (
        <div className="bg-[#0b1220]">
          <LiveAnswerSheetScanner
            examId={selectedExamId}
            sheets={sheets}
            selectedSheetId={selectedSheetId}
            paperConfirmed={Boolean(questionPaper?.is_confirmed)}
            paperTotalMarks={questionPaper?.total_marks ?? 0}
            onSelectSheet={handleSelectSheet}
            onUploadClick={() => {
              setStage("sheets");
              setSheetsView("upload");
            }}
            onInspectCropsClick={() => {
              setStage("sheets");
              setSheetsView("opencv");
            }}
            onSummaryClick={() => {
              setStage("evaluate");
              setEvaluateView("summary");
            }}
          />
        </div>
      ) : (
        <main className="mx-auto max-w-6xl px-5 py-6">
          {/* STAGE 1: SETUP */}
          {stage === "setup" && setupView === "paper" && (
            <div className="space-y-4">
              {!selectedExamId ? (
                <section className="rounded-lg border border-stone-200 bg-white p-6">
                  <h2 className="text-base font-semibold text-stone-900">Create an exam first</h2>
                  <p className="mt-1 text-sm text-stone-600">
                    Before uploading a question paper, create an exam container with its subject and language.
                  </p>
                  <button
                    type="button"
                    onClick={() => setSetupView("exam")}
                    className="mt-4 rounded-md bg-[#1e3a5f] px-4 py-2 text-sm font-medium text-white hover:bg-[#162c48]"
                  >
                    Go to Exam Details
                  </button>
                </section>
              ) : (
                <QuestionPaperPanel examId={selectedExamId} onPaperChanged={setQuestionPaper} />
              )}
            </div>
          )}

          {stage === "setup" && setupView === "exam" && (
            <section className="rounded-lg border border-stone-200 bg-white p-6">
              <h2 className="text-base font-semibold text-stone-900">Create Exam</h2>
              <p className="mt-1 mb-5 text-sm text-stone-600">
                Grading remains locked until a teacher confirms the extracted question paper.
              </p>
              <form onSubmit={handleCreateExam} className="grid max-w-lg gap-4">
                <div>
                  <label className="mb-1 block text-xs font-medium text-stone-700">Exam Name</label>
                  <input
                    required
                    placeholder="e.g. Midterm 2026"
                    value={examName}
                    onChange={(e) => setExamName(e.target.value)}
                    className="w-full rounded-md border border-stone-300 px-3 py-2 text-sm focus:border-[#1e3a5f] focus:outline-none"
                  />
                </div>
                <div className="grid gap-4 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-700">Subject</label>
                    <input
                      required
                      placeholder="e.g. Physics"
                      value={examSubject}
                      onChange={(e) => setExamSubject(e.target.value)}
                      className="w-full rounded-md border border-stone-300 px-3 py-2 text-sm focus:border-[#1e3a5f] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-700">Language</label>
                    <select
                      value={examLang}
                      onChange={(e) => setExamLang(e.target.value)}
                      className="w-full rounded-md border border-stone-300 bg-white px-3 py-2 text-sm focus:border-[#1e3a5f] focus:outline-none"
                    >
                      <option value="en">English (en)</option>
                      <option value="hi">Hindi (hi — benchmark/fallback)</option>
                      <option value="en-hi">Mixed (en-hi)</option>
                    </select>
                  </div>
                </div>
                <button
                  type="submit"
                  className="w-fit rounded-md bg-[#1e3a5f] px-4 py-2 text-sm font-medium text-white hover:bg-[#162c48]"
                >
                  Create Exam
                </button>
              </form>
            </section>
          )}

          {stage === "setup" && setupView === "rubric" && (
            <section className="rounded-lg border border-stone-200 bg-white p-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-stone-900">Rubric Sum Validator</h2>
                  <p className="mt-0.5 text-sm text-stone-600">
                    Criterion maximums must add up exactly to the question maximum.
                  </p>
                </div>
                <span
                  className={`rounded border px-3 py-1 text-xs font-semibold ${
                    Math.abs(criteriaSum - questionMax) < 1e-6
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                      : "border-rose-200 bg-rose-50 text-rose-800"
                  }`}
                >
                  Sum: {criteriaSum} / {questionMax}
                </span>
              </div>
              <div className="mb-4 flex items-center gap-3 text-sm">
                <label className="text-xs font-medium text-stone-700">Question Max Marks</label>
                <input
                  type="number"
                  step="0.5"
                  value={questionMax}
                  onChange={(e) => setQuestionMax(Number(e.target.value))}
                  className="w-24 rounded-md border border-stone-300 px-2.5 py-1 text-sm focus:border-[#1e3a5f] focus:outline-none"
                />
              </div>
              <div className="max-w-xl space-y-2">
                {criteria.map((c, idx) => (
                  <div key={idx} className="flex items-center gap-2">
                    <input
                      className="flex-1 rounded-md border border-stone-300 px-3 py-1.5 text-sm focus:border-[#1e3a5f] focus:outline-none"
                      value={c.name}
                      onChange={(e) =>
                        setCriteria((prev) => prev.map((it, i) => (i === idx ? { ...it, name: e.target.value } : it)))
                      }
                    />
                    <input
                      type="number"
                      step="0.5"
                      className="w-24 rounded-md border border-stone-300 px-2.5 py-1.5 text-sm focus:border-[#1e3a5f] focus:outline-none"
                      value={c.max_marks}
                      onChange={(e) =>
                        setCriteria((prev) =>
                          prev.map((it, i) => (i === idx ? { ...it, max_marks: Number(e.target.value) } : it))
                        )
                      }
                    />
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* STAGE 2: SHEETS & OCR */}
          {stage === "sheets" && sheetsView === "upload" && (
            <div className="grid gap-6 md:grid-cols-2">
              <section className="rounded-lg border border-stone-200 bg-white p-6">
                <h2 className="text-base font-semibold text-stone-900">Upload Student Answer Sheet</h2>
                <p className="mt-1 mb-4 text-sm text-stone-600">
                  OpenCV splits pages, corrects skew, and detects line crops before opening the evaluation view.
                </p>
                <form onSubmit={handleUploadSheet} className="space-y-4">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-700">Anonymized Student Ref</label>
                    <input
                      required
                      placeholder="STU-001"
                      value={studentRef}
                      onChange={(e) => setStudentRef(e.target.value)}
                      className="w-full rounded-md border border-stone-300 px-3 py-2 text-sm focus:border-[#1e3a5f] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-700">Sheet File (PDF or Image)</label>
                    <input
                      required
                      type="file"
                      accept=".pdf,.png,.jpg,.jpeg,.webp"
                      onChange={(e) => setSheetFile(e.target.files?.[0] ?? null)}
                      className="block w-full text-sm text-stone-700"
                    />
                  </div>
                  <button
                    disabled={!selectedExamId || !sheetFile || uploadingSheet}
                    className="rounded-md bg-[#1e3a5f] px-4 py-2 text-sm font-medium text-white hover:bg-[#162c48] disabled:opacity-40"
                  >
                    {uploadingSheet ? "Processing pages..." : "Upload & Open Live Scan"}
                  </button>
                </form>
              </section>

              <section className="rounded-lg border border-stone-200 bg-white p-6">
                <h2 className="text-base font-semibold text-stone-900">Manual Kaggle OCR Batch</h2>
                <p className="mt-1 mb-4 text-sm text-stone-600">
                  Export line crops as a ZIP, run <code className="rounded bg-stone-100 px-1 text-xs">kaggle/trocr_batch_inference.ipynb</code>, and import <code className="rounded bg-stone-100 px-1 text-xs">ocr_results.json</code>.
                </p>
                <div className="space-y-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-700">Operator Token (optional)</label>
                    <input
                      placeholder="X-Operator-Token"
                      value={operatorToken}
                      onChange={(e) => setOperatorToken(e.target.value)}
                      className="w-full rounded-md border border-stone-300 px-3 py-1.5 text-sm focus:border-[#1e3a5f] focus:outline-none"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleExportOcr}
                    disabled={!selectedExamId}
                    className="rounded-md border border-stone-300 bg-stone-50 px-4 py-2 text-sm font-medium text-stone-800 hover:bg-stone-100 disabled:opacity-40"
                  >
                    Export Kaggle Batch ZIP
                  </button>
                </div>

                <form onSubmit={handleImportOcr} className="mt-5 space-y-3 border-t border-stone-200 pt-4">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-stone-700">OCR Job ID</label>
                    <input
                      placeholder="job_..."
                      value={lastJobId}
                      onChange={(e) => setLastJobId(e.target.value)}
                      className="w-full rounded-md border border-stone-300 px-3 py-1.5 text-sm focus:border-[#1e3a5f] focus:outline-none"
                    />
                  </div>
                  <input
                    type="file"
                    accept=".json"
                    onChange={(e) => setOcrResultFile(e.target.files?.[0] ?? null)}
                    className="block w-full text-sm text-stone-700"
                  />
                  <button
                    disabled={!lastJobId || !ocrResultFile}
                    className="rounded-md bg-[#1e3a5f] px-4 py-2 text-sm font-medium text-white hover:bg-[#162c48] disabled:opacity-40"
                  >
                    Import ocr_results.json
                  </button>
                </form>
              </section>
            </div>
          )}

          {stage === "sheets" && sheetsView === "opencv" && (
            <OpenCvProofPanel
              examId={selectedExamId}
              sheets={sheets}
              selectedSheetId={selectedSheetId}
              onSelectSheet={handleSelectSheet}
            />
          )}

          {/* STAGE 3: EVALUATE */}
          {stage === "evaluate" && evaluateView === "marked" && (
            <MarkingProofPanel
              examId={selectedExamId}
              sheets={sheets}
              selectedSheetId={selectedSheetId}
              onSelectSheet={handleSelectSheet}
              onGoToUploadOcr={() => {
                setStage("sheets");
                setSheetsView("upload");
              }}
              onGoToLiveScan={() => {
                setStage("evaluate");
                setEvaluateView("scan");
              }}
            />
          )}

          {stage === "evaluate" && evaluateView === "summary" && (
            <EvaluationSummaryPanel
              examId={selectedExamId}
              sheets={sheets}
              selectedSheetId={selectedSheetId}
              onSelectSheet={handleSelectSheet}
            />
          )}

          {/* STAGE 4: RECORDS & EXPORT */}
          {stage === "records" && recordsView === "export" && (
            <section className="rounded-lg border border-stone-200 bg-white p-6">
              <h2 className="text-base font-semibold text-stone-900">Export Authoritative Marks</h2>
              <p className="mt-1 mb-5 text-sm text-stone-600">
                Download teacher-reviewed marks and provenance details for the active exam.
              </p>
              {selectedExamId ? (
                <div className="flex flex-wrap gap-3">
                  <a
                    href={api.excelExportUrl(selectedExamId)}
                    className="rounded-md bg-[#1e3a5f] px-4 py-2 text-sm font-medium text-white hover:bg-[#162c48]"
                  >
                    Download Excel (.xlsx)
                  </a>
                  <a
                    href={api.csvExportUrl(selectedExamId)}
                    className="rounded-md border border-stone-300 bg-white px-4 py-2 text-sm font-medium text-stone-800 hover:bg-stone-50"
                  >
                    Download CSV
                  </a>
                </div>
              ) : (
                <p className="text-sm text-stone-500">Select an exam in the header to export marks.</p>
              )}
            </section>
          )}

          {stage === "records" && recordsView === "anomalies" && (
            <section className="rounded-lg border border-stone-200 bg-white p-6">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold text-stone-900">QA Anomalies & Scoring Drift</h2>
                  <p className="mt-0.5 text-sm text-stone-600">
                    Flags unchecked mapped questions, deduction-invariant mismatches, and batch scoring drift for human review.
                  </p>
                </div>
                {selectedExamId && (
                  <button
                    type="button"
                    onClick={() =>
                      api.getExamAnomalies(selectedExamId).then(setAnomalyReport).catch((e) => setError(String(e)))
                    }
                    className="rounded-md border border-stone-300 bg-white px-3 py-1.5 text-xs font-medium text-stone-700 hover:bg-stone-50"
                  >
                    Refresh
                  </button>
                )}
              </div>

              {!selectedExamId ? (
                <p className="text-sm text-stone-500">Select an exam to inspect anomalies.</p>
              ) : !anomalyReport ? (
                <p className="text-sm text-stone-500">Loading anomaly scan...</p>
              ) : anomalyReport.total_anomaly_count === 0 ? (
                <div className="rounded-md border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900">
                  No anomalies detected across {anomalyReport.sheet_count} sheet(s).
                </div>
              ) : (
                <div className="space-y-4">
                  {anomalyReport.drift_alert && (
                    <div className="rounded-md border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950">
                      <span className="font-semibold">{anomalyReport.drift_alert.anomaly_type}:</span>{" "}
                      {anomalyReport.drift_alert.description}
                    </div>
                  )}
                  <div className="divide-y divide-stone-200 rounded-md border border-stone-200">
                    {anomalyReport.sheet_anomalies.map((sr) => (
                      <div key={sr.sheet_id} className="p-4">
                        <div className="mb-2 flex items-center justify-between">
                          <span className="text-xs font-semibold text-stone-800">{sr.sheet_id}</span>
                          <span className="text-xs text-rose-700">{sr.anomaly_count} flag(s)</span>
                        </div>
                        <ul className="space-y-1 text-xs text-stone-600">
                          {sr.anomalies.map((a, idx) => (
                            <li key={idx}>
                              <span className="font-medium text-stone-800">{a.anomaly_type}</span>
                              {a.question_number ? ` (Q${a.question_number})` : ""}: {a.description}
                            </li>
                          ))}
                        </ul>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          )}

          {stage === "records" && recordsView === "audit" && (
            <section className="rounded-lg border border-stone-200 bg-white p-6">
              <h2 className="mb-4 text-base font-semibold text-stone-900">Immutable Audit Trail</h2>
              {audit.length === 0 ? (
                <p className="text-sm text-stone-500">No audit entries recorded yet.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-stone-200 text-stone-500">
                      <tr>
                        <th className="py-2 pr-4 font-medium">Timestamp</th>
                        <th className="py-2 pr-4 font-medium">Entity</th>
                        <th className="py-2 pr-4 font-medium">Action</th>
                        <th className="py-2 pr-4 font-medium">User</th>
                        <th className="py-2 font-medium">Comment</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-stone-100">
                      {audit.map((a) => (
                        <tr key={a.id}>
                          <td className="py-2 pr-4 whitespace-nowrap text-stone-600">{a.timestamp ?? "-"}</td>
                          <td className="py-2 pr-4 font-mono text-[11px] text-stone-700">
                            {a.entity}:{a.entity_id}
                          </td>
                          <td className="py-2 pr-4 font-medium text-stone-900">{a.action}</td>
                          <td className="py-2 pr-4 text-stone-700">{a.user}</td>
                          <td className="py-2 text-stone-600">{a.comment ?? "-"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}
        </main>
      )}
    </div>
  );
}
