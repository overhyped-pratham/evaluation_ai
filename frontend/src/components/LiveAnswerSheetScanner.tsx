import { useEffect, useMemo, useRef, useState } from "react";
import {
  AnnotationVersionData,
  api,
  ScanDiagramRegion,
  ScanLineItem,
  ScanPageData,
  ScanQuestionEvaluation,
  SheetScanSnapshot,
  SheetSummary,
} from "../services/api";

interface Props {
  examId: string;
  sheets: SheetSummary[];
  selectedSheetId: string;
  paperConfirmed: boolean;
  paperTotalMarks: number;
  onSelectSheet: (sheetId: string) => void;
  onUploadClick: () => void;
  onInspectCropsClick: () => void;
  onSummaryClick: () => void;
}

interface PageLiveState {
  lines: Map<string, ScanLineItem>;
  diagrams: Map<string, ScanDiagramRegion>;
  recognizedIds: Set<string>;
  questionDetected: Map<string, string>; // line_id -> question_number
  questionMatched: Map<string, string>;  // line_id -> question_number
  reviewFlags: Map<string, string>;      // line_id -> reason
  evaluations: Map<string, ScanQuestionEvaluation>; // question_id -> eval
  completed: boolean;
}

function emptyPageState(): PageLiveState {
  return {
    lines: new Map(),
    diagrams: new Map(),
    recognizedIds: new Set(),
    questionDetected: new Map(),
    questionMatched: new Map(),
    reviewFlags: new Map(),
    evaluations: new Map(),
    completed: false,
  };
}

function toPctBox(
  bbox: [number, number, number, number],
  tx: { raw_width: number; raw_height: number; offset_x: number; offset_y: number }
) {
  const [x0, y0, x1, y1] = bbox;
  const rw = Math.max(1, tx.raw_width);
  const rh = Math.max(1, tx.raw_height);
  return {
    left: `${((x0 + tx.offset_x) / rw) * 100}%`,
    top: `${((y0 + tx.offset_y) / rh) * 100}%`,
    width: `${((x1 - x0) / rw) * 100}%`,
    height: `${((y1 - y0) / rh) * 100}%`,
    bottomPct: ((y1 + tx.offset_y) / rh) * 100,
    topPct: ((y0 + tx.offset_y) / rh) * 100,
  };
}

export function LiveAnswerSheetScanner({
  examId,
  sheets,
  selectedSheetId,
  paperConfirmed,
  paperTotalMarks,
  onSelectSheet,
  onUploadClick,
  onInspectCropsClick,
  onSummaryClick,
}: Props) {
  const [snapshot, setSnapshot] = useState<SheetScanSnapshot | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [statusNote, setStatusNote] = useState("");

  const [currentPageNum, setCurrentPageNum] = useState(1);
  const [zoom, setZoom] = useState(1);
  const [autoAdvance, setAutoAdvance] = useState(true);
  const [isScanning, setIsScanning] = useState(false);
  const [beamPct, setBeamPct] = useState<number | null>(null);
  const [activeLineId, setActiveLineId] = useState<string | null>(null);
  const [evaluatingQuestionId, setEvaluatingQuestionId] = useState<string | null>(null);
  const [startingEval, setStartingEval] = useState(false);
  const [streamRunId, setStreamRunId] = useState(0);
  const [latestAnnotation, setLatestAnnotation] = useState<AnnotationVersionData | null>(null);
  const [showMarkedCopy, setShowMarkedCopy] = useState(false);

  const [liveByPage, setLiveByPage] = useState<Record<string, PageLiveState>>({});
  const [selectedEval, setSelectedEval] = useState<ScanQuestionEvaluation | null>(null);
  const [selectedLine, setSelectedLine] = useState<ScanLineItem | null>(null);
  const [editingMarkId, setEditingMarkId] = useState<string | null>(null);
  const [editMarkValue, setEditMarkValue] = useState("");
  const [editMarkComment, setEditMarkComment] = useState("");
  const [approvingSheet, setApprovingSheet] = useState(false);

  const eventSourceRef = useRef<EventSource | null>(null);
  const autoAdvanceRef = useRef(autoAdvance);
  autoAdvanceRef.current = autoAdvance;

  // Load real sheet snapshot whenever selectedSheetId changes
  useEffect(() => {
    eventSourceRef.current?.close();
    eventSourceRef.current = null;
    setSelectedEval(null);
    setSelectedLine(null);
    setEvaluatingQuestionId(null);
    setActiveLineId(null);
    setBeamPct(null);
    setIsScanning(false);
    setLiveByPage({});
    setStatusNote("");

    if (!selectedSheetId) {
      setSnapshot(null);
      setLatestAnnotation(null);
      setShowMarkedCopy(false);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError("");
    api.getLatestAnnotations(selectedSheetId).then((ann) => {
      if (!cancelled) setLatestAnnotation(ann);
    }).catch(() => undefined);
    api
      .getSheetScanData(selectedSheetId)
      .then((snap) => {
        if (cancelled) return;
        setSnapshot(snap);
        setCurrentPageNum(1);
        // Hydrate any already-completed overlays immediately so revisiting shows real state
        const hydrated: Record<string, PageLiveState> = {};
        for (const pg of snap.pages) {
          const st = emptyPageState();
          for (const d of pg.diagrams) st.diagrams.set(d.id, d);
          for (const ln of pg.lines) {
            st.lines.set(ln.line_id, ln);
            if (ln.ocr_status === "completed" && ln.text.trim()) st.recognizedIds.add(ln.line_id);
            if (ln.mapping_status === "mapped_by_marker" && ln.question_number) {
              st.questionDetected.set(ln.line_id, ln.question_number);
            }
            if (ln.question_id && ln.question_number) {
              st.questionMatched.set(ln.line_id, ln.question_number);
            }
            if (ln.needs_review || ln.ocr_status === "failed" || ln.ocr_status === "missing_from_batch") {
              st.reviewFlags.set(
                ln.line_id,
                ln.ocr_error || (ln.ocr_status === "pending_kaggle_batch" ? "Awaiting OCR" : "Review")
              );
            }
          }
          for (const ev of pg.evaluations) st.evaluations.set(ev.question_id, ev);
          st.completed = true;
          hydrated[pg.page_id] = st;
        }
        setLiveByPage(hydrated);
        // Auto-start a real synchronized SSE pass over the page on first load
        setStreamRunId((n) => n + 1);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedSheetId]);

  // Open SSE connection whenever streamRunId increments
  useEffect(() => {
    if (!selectedSheetId || !snapshot || streamRunId === 0) return;

    eventSourceRef.current?.close();
    const es = new EventSource(api.sheetEventsUrl(selectedSheetId, currentPageNum));
    eventSourceRef.current = es;
    setIsScanning(true);
    setBeamPct(0);

    const ensurePage = (prev: Record<string, PageLiveState>, pageId: string): PageLiveState => {
      const existing = prev[pageId];
      if (!existing) return emptyPageState();
      return {
        lines: new Map(existing.lines),
        diagrams: new Map(existing.diagrams),
        recognizedIds: new Set(existing.recognizedIds),
        questionDetected: new Map(existing.questionDetected),
        questionMatched: new Map(existing.questionMatched),
        reviewFlags: new Map(existing.reviewFlags),
        evaluations: new Map(existing.evaluations),
        completed: existing.completed,
      };
    };

    const pageById = new Map<string, ScanPageData>();
    for (const p of snapshot.pages) pageById.set(p.page_id, p);

    es.addEventListener("sheet_state", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setSnapshot((prev) =>
        prev
          ? {
              ...prev,
              workflow_mode: data.workflow_mode ?? prev.workflow_mode,
              ocr_job: data.ocr_job !== undefined ? data.ocr_job : prev.ocr_job,
              status: data.status ?? prev.status,
            }
          : prev
      );
      if (data.note) setStatusNote(data.note);
    });

    es.addEventListener("page_start", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      if (autoAdvanceRef.current) {
        setCurrentPageNum(data.page_number);
      }
      setBeamPct(2);
      setActiveLineId(null);
      setLiveByPage((prev) => ({
        ...prev,
        [data.page_id]: emptyPageState(),
      }));
    });

    es.addEventListener("diagram_detected", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.diagrams.set(data.id, {
          id: data.id,
          bbox: data.bbox,
          shape: data.shape,
          vertices: data.vertices,
        });
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("line_detected", (ev) => {
      const ln = JSON.parse((ev as MessageEvent).data) as ScanLineItem;
      const pg = pageById.get(ln.page_id);
      if (pg) {
        const pct = toPctBox(ln.bbox, pg.transform).bottomPct;
        setBeamPct(Math.min(99, Math.max(2, pct)));
      }
      setActiveLineId(ln.line_id);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, ln.page_id);
        next.lines.set(ln.line_id, ln);
        return { ...prev, [ln.page_id]: next };
      });
    });

    es.addEventListener("ocr_recognized", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.recognizedIds.add(data.line_id);
        const cur = next.lines.get(data.line_id);
        if (cur) {
          next.lines.set(data.line_id, {
            ...cur,
            text: data.text,
            confidence: data.confidence,
            is_equation_hint: data.is_equation_hint,
            ocr_status: "completed",
          });
        }
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("question_detected", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.questionDetected.set(data.line_id, data.question_number);
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("question_matched", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.questionMatched.set(data.line_id, data.question_number);
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("review_flag", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.reviewFlags.set(data.line_id, data.reason);
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("evaluating_question", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setEvaluatingQuestionId(data.question_id);
    });

    es.addEventListener("evaluation_completed", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data) as ScanQuestionEvaluation & { page_id: string };
      setEvaluatingQuestionId(null);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.evaluations.set(data.question_id, data);
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("evaluation_finished", () => {
      setEvaluatingQuestionId(null);
      setStatusNote("Evaluation finished — click any score badge on the page to inspect evidence.");
    });

    es.addEventListener("annotated_copy_ready", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data) as AnnotationVersionData;
      setLatestAnnotation(data);
      setStatusNote(`AI-marked copy v${data.version} ready (${data.total_awarded}/${data.total_max_marks}).`);
    });

    es.addEventListener("ocr_batch_imported", () => {
      setStatusNote("New Kaggle OCR results imported! Refreshing live scan...");
      api.getSheetScanData(selectedSheetId).then((fresh) => {
        setSnapshot(fresh);
        setStreamRunId((n) => n + 1);
      });
    });

    es.addEventListener("page_complete", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setBeamPct(100);
      setActiveLineId(null);
      setLiveByPage((prev) => {
        const next = ensurePage(prev, data.page_id);
        next.completed = true;
        return { ...prev, [data.page_id]: next };
      });
    });

    es.addEventListener("scan_pass_complete", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      setIsScanning(false);
      setActiveLineId(null);
      setTimeout(() => setBeamPct(null), 500);
      // Close idle SSE stream when no live backend job is actively running
      // so the browser's 6 HTTP/1.1 connection slots stay free for UI actions.
      if (data.workflow_mode !== "kaggle_running" && !startingEval) {
        es.close();
        eventSourceRef.current = null;
      }
    });

    es.onerror = () => {
      setIsScanning(false);
      setBeamPct(null);
    };

    return () => {
      es.close();
      eventSourceRef.current = null;
    };
    // Intentionally re-open only when user triggers a new scan pass or switches sheets
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [streamRunId, selectedSheetId]);

  const currentPage = useMemo(() => {
    if (!snapshot) return null;
    return snapshot.pages.find((p) => p.page_number === currentPageNum) ?? snapshot.pages[0] ?? null;
  }, [snapshot, currentPageNum]);

  const pageLive = currentPage ? liveByPage[currentPage.page_id] : undefined;

  async function handleStartEvaluation() {
    if (!selectedSheetId) return;
    setStartingEval(true);
    setError("");
    setStatusNote("");
    try {
      const res = await api.startEvaluation(selectedSheetId);
      setStatusNote(res.message);
      const fresh = await api.getSheetScanData(selectedSheetId);
      setSnapshot(fresh);
      setStreamRunId((n) => n + 1);
    } catch (err) {
      setError(String(err));
    } finally {
      setStartingEval(false);
    }
  }

  function handleReplayPageScan() {
    if (!selectedSheetId) return;
    setAutoAdvance(false);
    setStreamRunId((n) => n + 1);
  }

  function handleManualPageChange(pageNum: number) {
    setAutoAdvance(false);
    setSelectedLine(null);
    setCurrentPageNum(pageNum);
  }

  async function handleSaveDrawerMark(markId: string) {
    if (!selectedSheetId) return;
    setError("");
    try {
      await api.editMark(markId, Number(editMarkValue), editMarkComment, "teacher");
      setEditingMarkId(null);
      setEditMarkComment("");
      const fresh = await api.getSheetScanData(selectedSheetId);
      setSnapshot(fresh);
      setLiveByPage((prev) => {
        const next = { ...prev };
        for (const pg of fresh.pages) {
          const existing = next[pg.page_id];
          if (!existing) continue;
          const evMap = new Map(existing.evaluations);
          for (const ev of pg.evaluations) evMap.set(ev.question_id, ev);
          next[pg.page_id] = { ...existing, evaluations: evMap };
          if (selectedEval) {
            const updated = pg.evaluations.find((ev) => ev.question_id === selectedEval.question_id);
            if (updated) setSelectedEval(updated);
          }
        }
        return next;
      });
      setStatusNote("Teacher mark override saved and audited.");
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleApproveSheet() {
    if (!selectedSheetId) return;
    setApprovingSheet(true);
    setError("");
    try {
      await api.approveSheet(selectedSheetId, "teacher", "Approved from Live Scan drawer");
      setStatusNote("Sheet approved and locked! Export available in Summary / Export.");
    } catch (err) {
      setError(String(err));
    } finally {
      setApprovingSheet(false);
    }
  }

  const workflowBadge = useMemo(() => {
    if (!snapshot) return null;
    const jobText = snapshot.ocr_job ? ` (${snapshot.ocr_job.job_id}: ${snapshot.ocr_job.status})` : "";
    switch (snapshot.workflow_mode) {
      case "evaluated":
        return {
          label: `Evaluated · ${snapshot.evaluated_question_count} question(s) marked`,
          cls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-200",
        };
      case "ocr_completed_awaiting_eval":
        return {
          label: `OCR ready (${snapshot.ocr_completed_count}/${snapshot.total_lines} lines)`,
          cls: "border-cyan-500/40 bg-cyan-500/15 text-cyan-200",
        };
      case "kaggle_running":
        return {
          label: `Kaggle TrOCR running${jobText}`,
          cls: "border-sky-500/40 bg-sky-500/15 text-sky-200",
        };
      case "awaiting_kaggle_ocr":
        return {
          label: `OpenCV scan only · Awaiting Kaggle OCR${jobText}`,
          cls: "border-amber-500/40 bg-amber-500/15 text-amber-200",
        };
      default:
        return {
          label: "OpenCV geometry scan",
          cls: "border-slate-500/40 bg-slate-500/15 text-slate-200",
        };
    }
  }, [snapshot]);

  // Empty state — clean centered invitation to upload or choose a sheet
  if (!examId || sheets.length === 0) {
    return (
      <div className="flex min-h-[calc(100vh-56px)] flex-col items-center justify-center bg-[#050a14] px-6 text-center">
        <div className="max-w-md rounded-2xl border border-cyan-500/20 bg-slate-900/60 p-8 backdrop-blur">
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full border border-cyan-400/40 bg-cyan-500/10 text-cyan-300">
            <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.6">
              <path d="M4 7V5a1 1 0 0 1 1-1h2M20 7V5a1 1 0 0 0-1-1h-2M4 17v2a1 1 0 0 0 1 1h2M20 17v2a1 1 0 0 1-1 1h-2" />
              <line x1="3" y1="12" x2="21" y2="12" />
            </svg>
          </div>
          <h2 className="text-lg font-semibold text-white">No answer sheet loaded</h2>
          <p className="mt-2 text-sm text-slate-400">
            Upload a student answer sheet (PDF or image) to watch EvalAI scan the actual page, highlight
            handwriting regions, and surface real OCR & grading overlays.
          </p>
          <button
            type="button"
            onClick={onUploadClick}
            className="mt-6 rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
          >
            Upload Answer Sheet
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="relative flex h-[calc(100vh-56px)] flex-col overflow-hidden bg-[#050a14]">
      {/* Slim floating control bar */}
      <div className="z-20 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#070d1a]/90 px-4 py-2.5 backdrop-blur">
        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedSheetId}
            onChange={(e) => onSelectSheet(e.target.value)}
            className="rounded-md border border-slate-700 bg-slate-900/90 px-2.5 py-1.5 text-xs font-medium text-slate-100 outline-none focus:border-cyan-400"
          >
            {sheets.map((s) => (
              <option key={s.sheet_id} value={s.sheet_id}>
                {s.student_ref} · {s.source_filename} ({s.page_count}p)
              </option>
            ))}
          </select>

          {workflowBadge && (
            <span className={`rounded-full border px-2.5 py-1 text-[11px] font-medium ${workflowBadge.cls}`}>
              {isScanning && (
                <span className="mr-1.5 inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-300 align-middle" />
              )}
              {workflowBadge.label}
            </span>
          )}

          <button
            type="button"
            onClick={onUploadClick}
            className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
              paperConfirmed
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                : "border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
            }`}
            title="Upload or confirm the question paper"
          >
            {paperConfirmed ? `QP Confirmed · ${paperTotalMarks}m` : "Upload / Confirm QP"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center overflow-hidden rounded-md border border-slate-700 bg-slate-900/80 text-xs">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}
              className="px-2 py-1 text-slate-300 hover:bg-slate-800 hover:text-white"
              title="Zoom out"
            >
              −
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="border-x border-slate-700 px-2 py-1 font-mono text-[11px] text-slate-200 hover:bg-slate-800"
              title="Reset zoom"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.2, Number((z + 0.15).toFixed(2))))}
              className="px-2 py-1 text-slate-300 hover:bg-slate-800 hover:text-white"
              title="Zoom in"
            >
              +
            </button>
          </div>

          <button
            type="button"
            onClick={handleReplayPageScan}
            className="rounded-md border border-slate-700 bg-slate-900/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
          >
            Re-scan
          </button>

          <button
            type="button"
            onClick={onSummaryClick}
            className="rounded-md border border-slate-700 bg-slate-900/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 hover:text-white"
          >
            Summary
          </button>

          {latestAnnotation && (
            <>
              <button
                type="button"
                onClick={() => setShowMarkedCopy((v) => !v)}
                className={`rounded-md border px-2.5 py-1.5 text-xs font-semibold transition ${
                  showMarkedCopy
                    ? "border-rose-400/60 bg-rose-500/20 text-rose-100"
                    : "border-slate-700 bg-slate-900/80 text-rose-300 hover:bg-slate-800"
                }`}
              >
                {showMarkedCopy ? "Viewing Marked Copy" : `View Marked (v${latestAnnotation.version})`}
              </button>
              <a
                href={latestAnnotation.pdf_download_url}
                className="rounded-md border border-rose-500/40 bg-rose-950/60 px-2.5 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-900/70"
              >
                Marked PDF
              </a>
            </>
          )}

          <button
            type="button"
            onClick={onInspectCropsClick}
            className="rounded-md border border-slate-700 bg-slate-900/80 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white"
          >
            OpenCV Proof
          </button>

          <button
            type="button"
            disabled={startingEval}
            onClick={handleStartEvaluation}
            className="rounded-md bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 shadow-sm shadow-cyan-500/20 transition hover:bg-cyan-400 disabled:opacity-50"
          >
            {startingEval ? "Starting..." : "Start Evaluation"}
          </button>
        </div>
      </div>

      {/* Subtle status / error toast strip */}
      {(error || statusNote) && (
        <div
          className={`z-20 flex items-center justify-between gap-3 border-b px-4 py-1.5 text-xs ${
            error
              ? "border-rose-500/30 bg-rose-950/60 text-rose-200"
              : "border-cyan-500/20 bg-slate-900/90 text-cyan-100"
          }`}
        >
          <span>{error || statusNote}</span>
          <button
            type="button"
            onClick={() => {
              setError("");
              setStatusNote("");
            }}
            className="text-slate-400 hover:text-white"
          >
            ✕
          </button>
        </div>
      )}

      {/* Main full-stage answer sheet viewer */}
      <div className="relative flex-1 overflow-auto px-6 py-6">
        {loading || !currentPage ? (
          <div className="flex h-full items-center justify-center text-sm text-slate-400">
            Loading original answer sheet...
          </div>
        ) : (
          <div className="mx-auto flex justify-center">
            <div
              className="relative inline-block origin-top transition-all duration-200 ease-out"
              style={{ width: `${Math.round(Math.min(100, 74 * zoom))}%`, minWidth: "320px", maxWidth: `${Math.round(980 * zoom)}px` }}
            >
              {/* Original white answer sheet page container (or immutable AI-marked copy) */}
              <div className="relative overflow-hidden rounded-md bg-white shadow-[0_24px_80px_rgba(0,0,0,0.75)] ring-1 ring-white/10">
                <img
                  key={`${currentPage.page_id}-${showMarkedCopy ? latestAnnotation?.version : "orig"}`}
                  src={
                    showMarkedCopy && latestAnnotation?.page_image_urls[currentPage.page_id]
                      ? latestAnnotation.page_image_urls[currentPage.page_id]
                      : currentPage.image_url
                  }
                  alt={`Answer sheet page ${currentPage.page_number}`}
                  className="block h-auto w-full select-none"
                  draggable={false}
                />

                {/* Overlay layer anchored pixel-exactly to original page dimensions */}
                {!showMarkedCopy && (
                <div className="pointer-events-none absolute inset-0">
                  {/* Subtle paragraph outlines while scanning */}
                  {currentPage.paragraphs.map((para) => {
                    const anyScanned = para.line_ids.some((id) => pageLive?.lines.has(id));
                    if (!anyScanned) return null;
                    const pos = toPctBox(para.bbox, currentPage.transform);
                    const isEvaluating =
                      evaluatingQuestionId && para.question_id === evaluatingQuestionId;
                    const hasActive = activeLineId ? para.line_ids.includes(activeLineId) : false;
                    if (!hasActive && !isEvaluating) return null;
                    return (
                      <div
                        key={para.id}
                        style={{ left: pos.left, top: pos.top, width: pos.width, height: pos.height }}
                        className={`absolute rounded-[3px] transition-all duration-300 ${
                          isEvaluating
                            ? "animate-eval-pulse border border-emerald-400/80 bg-emerald-400/[0.06]"
                            : "border border-cyan-400/35 bg-cyan-400/[0.02]"
                        }`}
                      />
                    );
                  })}

                  {/* OpenCV detected diagram / enclosed shape regions */}
                  {pageLive &&
                    Array.from(pageLive.diagrams.values()).map((diag) => {
                      const pos = toPctBox(diag.bbox, currentPage.transform);
                      return (
                        <div
                          key={diag.id}
                          style={{ left: pos.left, top: pos.top, width: pos.width, height: pos.height }}
                          className="animate-region-in absolute rounded border border-dashed border-indigo-400/75 bg-indigo-400/[0.06]"
                        >
                          <span className="absolute -top-4 left-0 whitespace-nowrap rounded bg-indigo-950/90 px-1.5 py-0.5 text-[9px] font-medium tracking-wide text-indigo-200 ring-1 ring-indigo-400/40">
                            Diagram region
                          </span>
                        </div>
                      );
                    })}

                  {/* Real detected handwritten text lines */}
                  {pageLive &&
                    Array.from(pageLive.lines.values()).map((ln) => {
                      const pos = toPctBox(ln.bbox, currentPage.transform);
                      const isActive = activeLineId === ln.line_id;
                      const isRecognized = pageLive.recognizedIds.has(ln.line_id);
                      const qDetected = pageLive.questionDetected.get(ln.line_id);
                      const qMatched = pageLive.questionMatched.get(ln.line_id);
                      const reviewReason = pageLive.reviewFlags.get(ln.line_id);
                      const isPendingOcr = ln.ocr_status === "pending_kaggle_batch";
                      const isFailedOcr =
                        ln.ocr_status === "failed" || ln.ocr_status === "missing_from_batch";

                      let boxClass =
                        "border border-cyan-400/30 bg-cyan-300/[0.07] hover:bg-cyan-300/[0.14]";
                      if (isActive) {
                        boxClass =
                          "border border-cyan-300 bg-cyan-400/20 shadow-[0_0_16px_rgba(34,211,238,0.45)]";
                      } else if (isFailedOcr) {
                        boxClass =
                          "border border-dashed border-amber-500/80 bg-amber-400/15 hover:bg-amber-400/25";
                      } else if (qDetected) {
                        boxClass =
                          "border border-sky-400/70 bg-sky-400/[0.14] hover:bg-sky-400/25";
                      } else if (ln.is_equation_hint) {
                        boxClass =
                          "border border-dashed border-teal-400/70 bg-teal-400/[0.10] hover:bg-teal-400/20";
                      } else if (isRecognized) {
                        boxClass =
                          "border border-cyan-400/45 bg-cyan-400/[0.10] hover:bg-cyan-400/20";
                      } else if (isPendingOcr) {
                        boxClass =
                          "border border-cyan-400/25 bg-cyan-400/[0.05] hover:border-amber-400/60 hover:bg-amber-300/10";
                      }

                      // Keep floating labels minimal so the page never gets cluttered
                      const showLabel =
                        isActive || Boolean(qDetected) || isFailedOcr || ln.is_equation_hint;

                      return (
                        <button
                          key={ln.line_id}
                          type="button"
                          onClick={() => setSelectedLine(ln)}
                          style={{ left: pos.left, top: pos.top, width: pos.width, height: pos.height }}
                          className={`pointer-events-auto animate-region-in absolute rounded-[2px] text-left transition-all duration-300 ${boxClass}`}
                          title={`Line ${ln.line_order} — ${ln.ocr_status}`}
                        >
                          {showLabel && (
                            <span
                              className={`animate-badge-pop absolute -top-4 left-0 z-10 whitespace-nowrap rounded px-1.5 py-[1px] text-[9px] font-semibold tracking-wide shadow-sm ${
                                isFailedOcr
                                  ? "bg-amber-950/95 text-amber-200 ring-1 ring-amber-400/60"
                                  : qDetected
                                    ? "bg-sky-950/95 text-sky-200 ring-1 ring-sky-400/60"
                                    : ln.is_equation_hint
                                      ? "bg-teal-950/95 text-teal-200 ring-1 ring-teal-400/50"
                                      : isRecognized
                                        ? "bg-slate-950/90 text-cyan-200 ring-1 ring-cyan-400/50"
                                        : "bg-slate-950/90 text-amber-200 ring-1 ring-amber-400/40"
                              }`}
                            >
                              {isFailedOcr
                                ? "Needs review"
                                : qDetected
                                  ? `Q${qDetected} detected`
                                  : ln.is_equation_hint
                                    ? "Equation"
                                    : isRecognized
                                      ? qMatched
                                        ? "Question matched"
                                        : "Text recognized"
                                      : reviewReason
                                        ? "Awaiting OCR"
                                        : `Line ${ln.line_order}`}
                            </span>
                          )}
                        </button>
                      );
                    })}

                  {/* Real evaluation answer-region highlights & examiner-style crimson circled score badges */}
                  {pageLive &&
                    Array.from(pageLive.evaluations.values()).map((ev) => {
                      const pos = toPctBox(ev.bbox, currentPage.transform);
                      return (
                        <div
                          key={ev.question_id}
                          style={{ left: pos.left, top: pos.top, width: pos.width, height: pos.height }}
                          className={`animate-region-in absolute rounded border-l-2 ${
                            ev.needs_review
                              ? "border-amber-600/80 bg-amber-400/[0.04]"
                              : "border-rose-700/80 bg-rose-500/[0.03]"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => setSelectedEval(ev)}
                            className={`pointer-events-auto animate-badge-pop absolute -right-2 -top-4 z-20 flex flex-col items-center justify-center rounded-full border-2 px-2.5 py-1 shadow-lg transition hover:scale-105 ${
                              ev.needs_review
                                ? "border-amber-700 bg-amber-50/95 text-amber-900"
                                : "border-rose-700 bg-rose-50/95 text-rose-800"
                            }`}
                            title="Click to inspect evaluation, evidence, or override marks"
                          >
                            <span className="text-[8px] font-bold uppercase leading-none tracking-wide">
                              Q{ev.question_number}
                            </span>
                            <span className="font-serif text-xs font-bold leading-tight">
                              {ev.awarded}/{ev.max_marks}
                            </span>
                          </button>
                        </div>
                      );
                    })}

                  {/* Animated cyan scanning beam */}
                  {beamPct !== null && (
                    <div
                      className="pointer-events-none absolute inset-x-0 z-30 transition-[top] duration-150 ease-linear"
                      style={{ top: `${beamPct}%` }}
                    >
                      {/* Soft upward light trail */}
                      <div className="absolute inset-x-0 bottom-0 h-16 bg-gradient-to-t from-cyan-400/25 via-cyan-400/8 to-transparent" />
                      {/* Sharp glowing laser line */}
                      <div className="animate-scan-beam h-[2px] w-full bg-gradient-to-r from-transparent via-cyan-300 to-transparent" />
                    </div>
                  )}
                </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Floating bottom page navigation pill */}
      {snapshot && snapshot.pages.length > 0 && (
        <div className="pointer-events-none fixed bottom-5 left-1/2 z-30 -translate-x-1/2">
          <div className="pointer-events-auto flex items-center gap-2 rounded-full border border-slate-700/90 bg-slate-950/90 px-3 py-1.5 text-xs text-slate-200 shadow-2xl backdrop-blur">
            <button
              type="button"
              disabled={currentPageNum <= 1}
              onClick={() => handleManualPageChange(currentPageNum - 1)}
              className="rounded-full px-2.5 py-1 text-slate-300 transition hover:bg-slate-800 hover:text-white disabled:opacity-35"
            >
              Prev
            </button>
            <span className="px-1 font-medium text-white">
              Page {currentPageNum} of {snapshot.page_count}
            </span>
            <button
              type="button"
              disabled={currentPageNum >= snapshot.page_count}
              onClick={() => handleManualPageChange(currentPageNum + 1)}
              className="rounded-full px-2.5 py-1 text-slate-300 transition hover:bg-slate-800 hover:text-white disabled:opacity-35"
            >
              Next
            </button>
            <span className="mx-1 h-4 w-px bg-slate-700" />
            <label className="flex cursor-pointer items-center gap-1.5 pr-1 text-[11px] text-slate-400">
              <input
                type="checkbox"
                checked={autoAdvance}
                onChange={(e) => setAutoAdvance(e.target.checked)}
                className="accent-cyan-400"
              />
              Auto-next
            </label>
          </div>
        </div>
      )}

      {/* Slide-over Evidence & Evaluation Drawer (opens when teacher clicks a score badge) */}
      {selectedEval && (
        <aside className="fixed right-0 top-14 z-40 flex h-[calc(100vh-56px)] w-full max-w-md flex-col border-l border-slate-800 bg-[#080f1d]/95 text-slate-100 shadow-2xl backdrop-blur">
          <div className="flex items-start justify-between gap-3 border-b border-slate-800 px-5 py-4">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base font-semibold text-white">
                  Question {selectedEval.question_number}
                </h3>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-bold ${
                    selectedEval.needs_review
                      ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/40"
                      : "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/40"
                  }`}
                >
                  {selectedEval.awarded} / {selectedEval.max_marks}
                </span>
              </div>
              {selectedEval.question_text && (
                <p className="mt-1 text-xs text-slate-400">{selectedEval.question_text}</p>
              )}
            </div>
            <button
              type="button"
              onClick={() => setSelectedEval(null)}
              className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              ✕
            </button>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4 text-xs">
            <div className="rounded-md border border-slate-800 bg-slate-900/70 px-3 py-2 text-[11px] text-slate-400">
              AI-proposed score — requires teacher review and approval before finalization.
            </div>

            {selectedEval.review_flags.length > 0 && (
              <div className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-amber-200">
                <div className="font-semibold">Review flags</div>
                <div className="mt-0.5">{selectedEval.review_flags.join(", ")}</div>
              </div>
            )}

            {selectedEval.criteria.map((c) => (
              <div key={c.mark_id} className="rounded-lg border border-slate-800 bg-slate-900/60 p-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-white">
                    {c.criterion_name}
                    {c.is_teacher_edited && (
                      <span className="ml-1.5 rounded bg-indigo-500/25 px-1.5 py-0.5 text-[9px] text-indigo-200">
                        Edited
                      </span>
                    )}
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-bold text-cyan-300">
                      {c.awarded} / {c.max_marks}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setEditingMarkId(c.mark_id);
                        setEditMarkValue(String(c.awarded));
                        setEditMarkComment("");
                      }}
                      className="text-[10px] font-medium text-slate-400 underline hover:text-white"
                    >
                      Edit
                    </button>
                  </div>
                </div>
                {c.explanation && <p className="mt-1.5 text-slate-300">{c.explanation}</p>}
                {c.evidence.length > 0 && (
                  <div className="mt-2 space-y-1">
                    <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                      Exact Evidence
                    </div>
                    {c.evidence.map((ev, i) => (
                      <blockquote
                        key={i}
                        className="rounded border-l-2 border-cyan-400/70 bg-cyan-500/10 px-2.5 py-1.5 italic text-cyan-100"
                      >
                        “{ev.quote}”
                      </blockquote>
                    ))}
                  </div>
                )}
                {c.missing_concepts.length > 0 && (
                  <div className="mt-2 text-[11px] text-amber-300">
                    Missing: {c.missing_concepts.join(", ")}
                  </div>
                )}
                {editingMarkId === c.mark_id && (
                  <div className="mt-2.5 flex flex-col gap-2 border-t border-slate-800 pt-2">
                    <div className="flex gap-2">
                      <input
                        type="number"
                        step="0.5"
                        min="0"
                        max={c.max_marks}
                        value={editMarkValue}
                        onChange={(e) => setEditMarkValue(e.target.value)}
                        className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-white"
                      />
                      <input
                        value={editMarkComment}
                        onChange={(e) => setEditMarkComment(e.target.value)}
                        placeholder="Override reason"
                        className="flex-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
                      />
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => handleSaveDrawerMark(c.mark_id)}
                        className="rounded bg-cyan-500 px-3 py-1 text-[11px] font-semibold text-slate-950"
                      >
                        Save Mark
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingMarkId(null)}
                        className="rounded border border-slate-700 px-2.5 py-1 text-[11px] text-slate-300"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ))}

            <div className="border-t border-slate-800 pt-3">
              <button
                type="button"
                disabled={approvingSheet}
                onClick={handleApproveSheet}
                className="w-full rounded-md bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
              >
                {approvingSheet ? "Approving..." : "Approve & Lock Sheet"}
              </button>
            </div>
          </div>
        </aside>
      )}

      {/* Compact Line Inspector popover when clicking any highlighted line */}
      {selectedLine && !selectedEval && (
        <div className="fixed bottom-16 right-5 z-40 w-80 overflow-hidden rounded-xl border border-slate-700 bg-[#080f1d]/95 shadow-2xl backdrop-blur">
          <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2 text-xs">
            <div className="flex items-center gap-2">
              <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-cyan-200">
                L{selectedLine.line_order}
              </span>
              <span className="text-slate-300">{selectedLine.ocr_status}</span>
            </div>
            <button
              type="button"
              onClick={() => setSelectedLine(null)}
              className="text-slate-400 hover:text-white"
            >
              ✕
            </button>
          </div>
          <div className="space-y-2 p-3 text-xs">
            <img
              src={selectedLine.crop_url}
              alt={`Line ${selectedLine.line_order} crop`}
              className="max-h-20 w-full rounded bg-white object-contain p-1"
            />
            <div className="font-mono text-[10px] text-slate-400">
              bbox [{selectedLine.bbox.join(", ")}]
              {selectedLine.confidence != null
                ? ` · conf ${(selectedLine.confidence * 100).toFixed(0)}%`
                : ""}
            </div>
            {selectedLine.text ? (
              <p className="rounded border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-slate-100">
                {selectedLine.text}
              </p>
            ) : (
              <p className="text-[11px] text-amber-300">
                {selectedLine.ocr_status === "pending_kaggle_batch"
                  ? "OpenCV cropped this line. Waiting for Kaggle TrOCR batch output."
                  : selectedLine.ocr_error || "No OCR text recorded yet."}
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
