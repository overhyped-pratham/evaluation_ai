import { useEffect, useMemo, useRef, useState } from "react";
import {
  AnnotationVersionData,
  api,
  MarkingAuditHistory,
  SheetScanSnapshot,
  SheetSummary,
} from "../services/api";

type ViewMode = "marked" | "side-by-side" | "original";
type StyleMode = "combined" | "cbse_red_ink" | "stepwise_boxes";

interface Props {
  examId: string;
  sheets: SheetSummary[];
  selectedSheetId: string;
  onSelectSheet: (sheetId: string) => void;
  onGoToUploadOcr?: () => void;
  onGoToLiveScan?: () => void;
}

const VERDICT_STYLE = {
  correct: {
    pill: "bg-emerald-600 text-white",
    border: "border-emerald-600",
    bg: "bg-emerald-500/[0.06]",
    badge: "bg-emerald-100 text-emerald-800 border-emerald-300",
    label: "Correct",
  },
  partial: {
    pill: "bg-amber-600 text-white",
    border: "border-amber-500",
    bg: "bg-amber-400/[0.07]",
    badge: "bg-amber-100 text-amber-800 border-amber-300",
    label: "Partial",
  },
  wrong: {
    pill: "bg-rose-700 text-white",
    border: "border-rose-700",
    bg: "bg-rose-500/[0.06]",
    badge: "bg-rose-100 text-rose-800 border-rose-300",
    label: "Wrong",
  },
};

function stageColor(state: string): string {
  switch (state) {
    case "Confirmed":
    case "Completed":
      return "text-emerald-700 bg-emerald-50 border-emerald-200";
    case "Processing":
      return "text-sky-700 bg-sky-50 border-sky-200";
    case "Needs Review":
    case "Completed with Errors":
      return "text-amber-800 bg-amber-50 border-amber-200";
    case "Failed":
      return "text-rose-700 bg-rose-50 border-rose-200";
    default:
      return "text-amber-700 bg-amber-50/70 border-amber-200/80";
  }
}

export function MarkingProofPanel({
  examId,
  sheets,
  selectedSheetId,
  onSelectSheet,
  onGoToUploadOcr,
  onGoToLiveScan,
}: Props) {
  const [snapshot, setSnapshot] = useState<SheetScanSnapshot | null>(null);
  const [versions, setVersions] = useState<AnnotationVersionData[]>([]);
  const [selectedVersionNum, setSelectedVersionNum] = useState<number | null>(null);
  const [audit, setAudit] = useState<MarkingAuditHistory | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("side-by-side");
  const [styleMode, setStyleMode] = useState<StyleMode>("combined");
  const [pageIdx, setPageIdx] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [visitedPages, setVisitedPages] = useState<Set<number>>(new Set([0]));
  const [showAudit, setShowAudit] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const viewerRef = useRef<HTMLElement | null>(null);
  const [generating, setGenerating] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [approving, setApproving] = useState(false);
  const [savingMarkId, setSavingMarkId] = useState<string | null>(null);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  async function refresh(keepPage = false) {
    if (!selectedSheetId) {
      setSnapshot(null);
      setVersions([]);
      setSelectedVersionNum(null);
      setAudit(null);
      return;
    }
    try {
      const [snap, vers, aud] = await Promise.all([
        api.getSheetScanData(selectedSheetId),
        api.listAnnotationVersions(selectedSheetId),
        api.getMarkingAudit(selectedSheetId),
      ]);
      setSnapshot(snap);
      setVersions(vers);
      setAudit(aud);
      setSelectedVersionNum((prev) =>
        prev && vers.some((v) => v.version === prev) ? prev : vers[0]?.version ?? null
      );
      if (!keepPage) {
        setPageIdx(0);
        setVisitedPages(new Set([0]));
      }
    } catch (error) {
      setErr(error instanceof Error ? error.message : String(error));
    }
  }

  useEffect(() => {
    setMsg("");
    setErr("");
    refresh(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSheetId]);

  function goToPage(idx: number) {
    setPageIdx(idx);
    setVisitedPages((prev) => {
      const next = new Set(prev);
      next.add(idx);
      return next;
    });
  }

  async function handleStartEvaluation() {
    if (!selectedSheetId) return;
    setEvaluating(true);
    setMsg("");
    setErr("");
    try {
      const res = await api.startEvaluation(selectedSheetId);
      if (res.started) {
        setMsg(res.message);
      } else {
        setErr(res.message);
      }
      await refresh(true);
    } catch (error) {
      setErr(error instanceof Error ? error.message : String(error));
    } finally {
      setEvaluating(false);
    }
  }

  async function handleGenerate() {
    if (!selectedSheetId) return;
    setGenerating(true);
    setMsg("");
    setErr("");
    try {
      const created = await api.generateAnnotations(selectedSheetId, "teacher", styleMode);
      setMsg(
        `Generated immutable AI-marked copy v${created.version} (${created.total_awarded}/${created.total_max_marks}) — style: ${styleMode}.`
      );
      await refresh(true);
      setSelectedVersionNum(created.version);
    } catch (error) {
      setErr(error instanceof Error ? error.message : String(error));
    } finally {
      setGenerating(false);
    }
  }

  async function handleInlineMarkUpdate(markId: string, newAwarded: number, maxMarks: number) {
    if (Number.isNaN(newAwarded) || newAwarded < 0 || newAwarded > maxMarks) {
      setErr(`Mark must be between 0 and ${maxMarks}.`);
      return;
    }
    setSavingMarkId(markId);
    setErr("");
    setMsg("");
    try {
      await api.editMark(markId, newAwarded, "Inline update in Marked Proof", "teacher");
      await refresh(true);
      setMsg("Updated mark, recalculated total, and generated a new immutable marked version.");
    } catch (error) {
      setErr(error instanceof Error ? error.message : String(error));
    } finally {
      setSavingMarkId(null);
    }
  }

  async function handleApprove() {
    if (!selectedSheetId) return;
    setApproving(true);
    setErr("");
    setMsg("");
    try {
      await api.approveSheet(selectedSheetId, "teacher", "Approved in Marked Proof viewer");
      await refresh(true);
      setMsg("Answer sheet approved and locked. Final annotated PDF is ready for download.");
    } catch (error) {
      setErr(error instanceof Error ? error.message : String(error));
    } finally {
      setApproving(false);
    }
  }

  const activeVersion = versions.find((v) => v.version === selectedVersionNum) ?? versions[0] ?? null;
  const page = snapshot?.pages[pageIdx] ?? null;
  const markedImgUrl = activeVersion && page ? activeVersion.page_image_urls[page.page_id] : null;
  const hasMarks = Boolean(snapshot?.has_validated_marks || activeVersion);

  const pageTotal = useMemo(() => {
    if (!page) return { awarded: 0, max: 0 };
    const awarded = page.evaluations.reduce((s, e) => s + e.awarded, 0);
    const max = page.evaluations.reduce((s, e) => s + e.max_marks, 0);
    return { awarded: Number(awarded.toFixed(2)), max: Number(max.toFixed(2)) };
  }, [page]);

  const missingPrerequisiteReason = useMemo(() => {
    if (!snapshot) return "Select an answer sheet first.";
    if (hasMarks) return "";
    if (snapshot.pipeline_status) {
      if (snapshot.pipeline_status.question_paper.state !== "Confirmed") {
        return snapshot.pipeline_status.question_paper.message;
      }
      if (
        snapshot.pipeline_status.kaggle_ocr.state !== "Completed" &&
        snapshot.pipeline_status.kaggle_ocr.state !== "Completed with Errors"
      ) {
        return snapshot.pipeline_status.kaggle_ocr.message;
      }
      return snapshot.pipeline_status.ai_marks.message;
    }
    return "No validated marks exist for this sheet yet.";
  }, [snapshot, hasMarks]);

  const canRunEvaluation = Boolean(
    snapshot &&
      snapshot.paper_confirmed &&
      snapshot.ocr_completed_count > 0 &&
      snapshot.groq_configured
  );

  const allPageIndices = snapshot
    ? Array.from({ length: snapshot.page_count }, (_, i) => i)
    : [];

  if (!examId) return null;

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  function toggleFullscreen() {
    const el = viewerRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => setIsFullscreen(false));
    } else if (el.requestFullscreen) {
      el.requestFullscreen().catch(() => setIsFullscreen((v) => !v));
    } else {
      setIsFullscreen((v) => !v);
    }
  }

  return (
    <section
      ref={viewerRef}
      className={`overflow-hidden rounded-xl border border-stone-200 bg-white shadow-sm ${
        isFullscreen ? "fixed inset-0 z-50 flex flex-col rounded-none border-0" : ""
      }`}
    >
      {/* Dedicated section header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-stone-200 bg-[#f8f7f4] px-5 py-2.5">
        <div className="flex items-center gap-3">
          <h2 className="text-sm font-semibold tracking-tight text-stone-900">
            AI Evaluation — Marking Proof
          </h2>
          {activeVersion && (
            <span className="rounded border border-stone-300 bg-white px-2 py-0.5 font-mono text-[11px] font-medium text-stone-700">
              v{activeVersion.version} · {activeVersion.total_awarded}/{activeVersion.total_max_marks}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={toggleFullscreen}
          className="rounded-md border border-stone-300 bg-white px-2.5 py-1 text-xs font-medium text-stone-700 hover:bg-stone-100"
        >
          {isFullscreen ? "Exit Full Screen" : "Full Screen"}
        </button>
      </div>

      {/* Top examiner review bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 bg-white px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-4">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
              Student Sheet
            </div>
            <select
              value={selectedSheetId}
              onChange={(e) => onSelectSheet(e.target.value)}
              className="mt-0.5 rounded-md border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-900"
            >
              <option value="">Select sheet...</option>
              {sheets.map((s) => (
                <option key={s.sheet_id} value={s.sheet_id}>
                  {s.student_ref} · {s.source_filename}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
              Current Score
            </div>
            {hasMarks ? (
              <div className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                {(activeVersion?.total_awarded ?? snapshot?.validated_total_awarded ?? 0).toFixed(2)} /{" "}
                {(activeVersion?.total_max_marks ?? snapshot?.validated_total_max_marks ?? 0).toFixed(2)}
              </div>
            ) : (
              <div className="mt-0.5 text-xs font-semibold text-amber-700">
                Not evaluated yet
                {snapshot?.paper_total_marks ? ` (Max ${snapshot.paper_total_marks.toFixed(2)})` : ""}
              </div>
            )}
          </div>

          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
              Marking Style
            </div>
            <select
              value={styleMode}
              onChange={(e) => setStyleMode(e.target.value as StyleMode)}
              className="mt-0.5 rounded-md border border-slate-300 bg-slate-50 px-2 py-1 text-xs font-medium text-slate-800"
            >
              <option value="combined">CBSE Red Ink + Step Boxes</option>
              <option value="cbse_red_ink">CBSE Red Ink Only</option>
              <option value="stepwise_boxes">Color-Coded Step Boxes Only</option>
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center overflow-hidden rounded-md border border-slate-300 bg-slate-50 text-xs">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.15).toFixed(2))))}
              className="px-2 py-1 hover:bg-slate-200"
              title="Zoom out"
            >
              −
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="border-x border-slate-300 px-2 py-1 font-mono text-[11px]"
              title="Reset zoom"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2, Number((z + 0.15).toFixed(2))))}
              className="px-2 py-1 hover:bg-slate-200"
              title="Zoom in"
            >
              +
            </button>
          </div>

          <div className="flex rounded-md border border-slate-300 bg-slate-50 p-0.5 text-xs">
            {(
              [
                ["original", "Original"],
                ["marked", "AI-Marked"],
                ["side-by-side", "Compare"],
              ] as [ViewMode, string][]
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => setViewMode(m)}
                className={`rounded px-2.5 py-1 font-medium ${
                  viewMode === m ? "bg-slate-900 text-white" : "text-slate-700 hover:bg-slate-200/70"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={!selectedSheetId || generating || !hasMarks}
            onClick={handleGenerate}
            title={!hasMarks ? missingPrerequisiteReason : "Render a new immutable annotated copy & PDF"}
            className="rounded-md bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-600 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {generating ? "Rendering..." : activeVersion ? "Regenerate Copy" : "Generate Marked Copy"}
          </button>

          {activeVersion && (
            <a
              href={activeVersion.pdf_download_url}
              className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50"
            >
              Download PDF (v{activeVersion.version})
            </a>
          )}

          <button
            type="button"
            disabled={!selectedSheetId || approving || !hasMarks || Boolean(audit?.is_locked)}
            onClick={handleApprove}
            title={!hasMarks ? "Evaluate sheet before approving" : ""}
            className={`rounded-md px-4 py-1.5 text-xs font-semibold text-white transition disabled:cursor-not-allowed disabled:opacity-45 ${
              audit?.is_locked ? "bg-emerald-700" : "bg-indigo-600 hover:bg-indigo-500"
            }`}
          >
            {audit?.is_locked ? `Approved (${audit.approved_by})` : approving ? "Approving..." : "Approve"}
          </button>
        </div>
      </div>

      {msg && (
        <div className="border-b border-emerald-200 bg-emerald-50 px-5 py-2 text-xs text-emerald-900">
          {msg}
        </div>
      )}
      {err && (
        <div className="border-b border-rose-200 bg-rose-50 px-5 py-2 text-xs text-rose-900">
          {err}
        </div>
      )}
      {!hasMarks && missingPrerequisiteReason && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-amber-200 bg-amber-50 px-5 py-2 text-xs text-amber-950">
          <span>
            <strong>Prerequisite pending:</strong> {missingPrerequisiteReason}
          </span>
          <div className="flex gap-2">
            {onGoToUploadOcr && !canRunEvaluation && (
              <button
                type="button"
                onClick={onGoToUploadOcr}
                className="rounded border border-amber-400 bg-white px-2.5 py-1 text-[11px] font-semibold text-amber-900 hover:bg-amber-100"
              >
                Open Upload & OCR
              </button>
            )}
            {canRunEvaluation && (
              <button
                type="button"
                disabled={evaluating}
                onClick={handleStartEvaluation}
                className="rounded bg-slate-900 px-3 py-1 text-[11px] font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {evaluating ? "Starting Evaluation..." : "Start AI Evaluation"}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Main split workspace */}
      <div className="grid min-h-[680px] lg:grid-cols-[300px_1fr]">
        {/* Left Sidebar */}
        <aside className="flex flex-col border-b border-slate-200 bg-slate-50/70 lg:border-b-0 lg:border-r">
          {/* Pages pager showing ALL pages */}
          <div className="border-b border-slate-200 p-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-bold text-slate-800">
                Page {snapshot && snapshot.page_count > 0 ? pageIdx + 1 : 0} of {snapshot?.page_count ?? 0}
              </span>
              <span className="text-[11px] text-slate-500">
                {visitedPages.size} of {snapshot?.page_count ?? 0} visited
              </span>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={pageIdx <= 0}
                onClick={() => goToPage(Math.max(0, pageIdx - 1))}
                className="shrink-0 rounded border border-slate-300 bg-white px-2 py-1 text-xs disabled:opacity-35"
              >
                &lt;
              </button>
              <div className="flex flex-1 gap-1 overflow-x-auto pb-0.5">
                {allPageIndices.map((idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => goToPage(idx)}
                    className={`min-w-[34px] shrink-0 rounded px-2 py-1 text-xs font-semibold transition ${
                      idx === pageIdx
                        ? "bg-slate-900 text-white"
                        : visitedPages.has(idx)
                          ? "border border-slate-300 bg-slate-100 text-slate-800 hover:bg-slate-200"
                          : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                    }`}
                  >
                    P{idx + 1}
                  </button>
                ))}
              </div>
              <button
                type="button"
                disabled={!snapshot || pageIdx >= snapshot.page_count - 1}
                onClick={() => goToPage(Math.min((snapshot?.page_count ?? 1) - 1, pageIdx + 1))}
                className="shrink-0 rounded border border-slate-300 bg-white px-2 py-1 text-xs disabled:opacity-35"
              >
                &gt;
              </button>
            </div>
          </div>

          {/* Version selector */}
          {versions.length > 0 && (
            <div className="border-b border-slate-200 px-4 py-2.5">
              <label className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                Annotated Copy Version
              </label>
              <select
                value={activeVersion?.version ?? ""}
                onChange={(e) => setSelectedVersionNum(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-[11px]"
              >
                {versions.map((v) => (
                  <option key={v.id} value={v.version}>
                    v{v.version} · {v.trigger} · {v.total_awarded}/{v.total_max_marks}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Questions on this page OR Real Persisted Pipeline Status */}
          <div className="flex-1 overflow-y-auto p-4">
            <h3 className="mb-2 text-xs font-bold text-slate-800">Questions on this page</h3>
            {page && page.evaluations.length > 0 ? (
              <div className="space-y-3">
                <div className="text-[11px] text-slate-500">
                  This page:{" "}
                  <span className="font-mono font-bold text-slate-800">
                    {pageTotal.awarded} / {pageTotal.max}
                  </span>
                </div>
                {page.evaluations.map((ev) => (
                  <div key={ev.question_id} className="rounded-lg border border-slate-200 bg-white p-3">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-bold text-slate-900">Q{ev.question_number}</span>
                      <span className="font-mono text-xs font-bold text-slate-800">
                        {ev.awarded} / {ev.max_marks}
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      {ev.criteria.map((c) => {
                        const verdict =
                          c.verdict ??
                          (c.awarded <= 0 ? "wrong" : c.awarded >= c.max_marks ? "correct" : "partial");
                        const st = VERDICT_STYLE[verdict];
                        return (
                          <div
                            key={c.mark_id}
                            className="flex items-center justify-between gap-2 rounded border border-slate-100 bg-slate-50 px-2 py-1.5"
                          >
                            <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${st.badge}`}>
                              {st.label}
                            </span>
                            <div className="flex items-center gap-1 font-mono text-[11px]">
                              <input
                                type="number"
                                step="0.25"
                                min="0"
                                max={c.max_marks}
                                disabled={Boolean(audit?.is_locked) || savingMarkId === c.mark_id}
                                defaultValue={c.awarded}
                                onBlur={(e) => {
                                  const nextVal = Number(e.target.value);
                                  if (Math.abs(nextVal - c.awarded) > 1e-6) {
                                    handleInlineMarkUpdate(c.mark_id, nextVal, c.max_marks);
                                  }
                                }}
                                className="w-12 rounded border border-slate-300 bg-white px-1 py-0.5 text-center font-bold disabled:opacity-60"
                                title={c.criterion_name}
                              />
                              <span className="text-slate-500">/ {c.max_marks}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="space-y-2.5 rounded-lg border border-dashed border-slate-300 bg-white p-3 text-[11px] text-slate-600">
                <p className="font-semibold text-slate-800">
                  {hasMarks
                    ? `No questions marked on Page ${pageIdx + 1}.`
                    : "Pipeline status (persisted backend state):"}
                </p>
                {snapshot?.pipeline_status && (
                  <div className="space-y-2">
                    <StatusItem
                      title="1. Question Paper"
                      state={snapshot.pipeline_status.question_paper.state}
                      message={snapshot.pipeline_status.question_paper.message}
                    />
                    <StatusItem
                      title="2. Kaggle OCR"
                      state={snapshot.pipeline_status.kaggle_ocr.state}
                      message={snapshot.pipeline_status.kaggle_ocr.message}
                    />
                    <StatusItem
                      title="3. AI Marks"
                      state={snapshot.pipeline_status.ai_marks.state}
                      message={snapshot.pipeline_status.ai_marks.message}
                    />
                  </div>
                )}
                {!hasMarks && onGoToLiveScan && (
                  <button
                    type="button"
                    onClick={onGoToLiveScan}
                    className="mt-1 w-full rounded border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-[11px] font-semibold text-slate-800 hover:bg-slate-100"
                  >
                    Open Live Scan View
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Toggle Audit Trail drawer */}
          <div className="border-t border-slate-200 p-3">
            <button
              type="button"
              onClick={() => setShowAudit((v) => !v)}
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
            >
              {showAudit ? "Hide Audit History" : `Audit History (${audit?.version_count ?? 0}v)`}
            </button>
          </div>
        </aside>

        {/* Central document viewer */}
        <div className="overflow-auto bg-slate-200/80 p-5">
          {!page ? (
            <div className="flex h-full items-center justify-center text-sm text-slate-500">
              Select an answer sheet to inspect original and AI-marked pages.
            </div>
          ) : (
            <div
              className={viewMode === "side-by-side" ? "grid gap-4 xl:grid-cols-2" : "mx-auto"}
              style={
                viewMode !== "side-by-side"
                  ? { width: `${Math.round(Math.min(100, 82 * zoom))}%`, minWidth: "320px", maxWidth: `${Math.round(1080 * zoom)}px` }
                  : undefined
              }
            >
              {(viewMode === "original" || viewMode === "side-by-side") && (
                <figure className="overflow-hidden rounded-lg border border-slate-300 bg-white shadow">
                  <figcaption className="border-b border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700">
                    Original Immutable Sheet — Page {page.page_number} of {snapshot?.page_count}
                  </figcaption>
                  <div className="overflow-auto">
                    <img
                      src={page.image_url}
                      alt={`Original page ${page.page_number}`}
                      style={viewMode === "side-by-side" && zoom !== 1 ? { width: `${Math.round(zoom * 100)}%`, maxWidth: "none" } : undefined}
                      className="block h-auto w-full object-contain"
                    />
                  </div>
                </figure>
              )}

              {(viewMode === "marked" || viewMode === "side-by-side") && (
                <figure className="overflow-hidden rounded-lg border border-rose-300 bg-white shadow">
                  <figcaption className="flex items-center justify-between border-b border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-900">
                    <span>
                      {activeVersion
                        ? `AI-Marked Copy (v${activeVersion.version}) — Page ${page.page_number} of ${snapshot?.page_count}`
                        : "AI-Marked Copy — Waiting for Evaluation"}
                    </span>
                    {activeVersion && (
                      <span className="font-mono text-[11px]">
                        {activeVersion.total_awarded}/{activeVersion.total_max_marks}
                      </span>
                    )}
                  </figcaption>

                  {markedImgUrl ? (
                    <div className="overflow-auto">
                      <img
                        src={markedImgUrl}
                        alt={`AI-marked page ${page.page_number}`}
                        style={viewMode === "side-by-side" && zoom !== 1 ? { width: `${Math.round(zoom * 100)}%`, maxWidth: "none" } : undefined}
                        className="block h-auto w-full object-contain"
                      />
                    </div>
                  ) : page.evaluations.length > 0 ? (
                    <div className="relative overflow-auto">
                      <img
                        src={page.image_url}
                        alt={`Answer sheet page ${page.page_number}`}
                        className="block h-auto w-full"
                      />
                      <div className="pointer-events-none absolute inset-0">
                        {page.evaluations.flatMap((ev) =>
                          ev.criteria.map((c) => {
                            const b = c.bbox ?? ev.bbox;
                            const tx = page.transform;
                            const left = `${((b[0] + tx.offset_x) / Math.max(1, tx.raw_width)) * 100}%`;
                            const top = `${((b[1] + tx.offset_y) / Math.max(1, tx.raw_height)) * 100}%`;
                            const width = `${((b[2] - b[0]) / Math.max(1, tx.raw_width)) * 100}%`;
                            const height = `${((b[3] - b[1]) / Math.max(1, tx.raw_height)) * 100}%`;
                            const verdict =
                              c.verdict ??
                              (c.awarded <= 0 ? "wrong" : c.awarded >= c.max_marks ? "correct" : "partial");
                            const st = VERDICT_STYLE[verdict];
                            return (
                              <div
                                key={c.mark_id}
                                style={{ left, top, width, height }}
                                className={`absolute rounded-[2px] border-2 ${st.border} ${st.bg}`}
                              >
                                <span
                                  className={`absolute -right-1 -top-5 rounded-full px-2 py-0.5 font-mono text-[10px] font-bold shadow ${st.pill}`}
                                >
                                  {c.awarded} / {c.max_marks}
                                </span>
                              </div>
                            );
                          })
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="flex min-h-[420px] flex-col items-center justify-center p-8 text-center text-xs text-slate-600">
                      <p className="text-sm font-semibold text-slate-800">
                        No marked copy exists for this sheet yet.
                      </p>
                      <p className="mt-1 max-w-sm text-slate-500">
                        {missingPrerequisiteReason}
                      </p>
                    </div>
                  )}
                </figure>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Expandable Marking Audit History */}
      {showAudit && audit && (
        <div className="border-t border-slate-200 bg-white p-5">
          <h3 className="mb-3 text-sm font-bold text-slate-900">
            Marking Audit History ({audit.version_count} version(s) · {audit.audit_events.length} event(s))
          </h3>
          {Object.keys(audit.question_history).length > 0 && (
            <div className="mb-4 overflow-x-auto rounded-md border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2">Question</th>
                    <th className="px-3 py-2">Ver.</th>
                    <th className="px-3 py-2">Page</th>
                    <th className="px-3 py-2">AI Proposed</th>
                    <th className="px-3 py-2">Displayed</th>
                    <th className="px-3 py-2">Normalized Anchor</th>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">Status / Comment</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(audit.question_history).flatMap(([qnum, rows]) =>
                    rows.map((r, i) => (
                      <tr key={`${qnum}-${r.version}-${i}`} className="border-b border-slate-100">
                        <td className="px-3 py-2 font-mono font-semibold">Q{qnum}</td>
                        <td className="px-3 py-2">v{r.version}</td>
                        <td className="px-3 py-2">P{r.page_number}</td>
                        <td className="px-3 py-2 font-mono">{r.ai_proposed_awarded}/{r.max_marks}</td>
                        <td className="px-3 py-2 font-mono font-bold text-rose-800">{r.awarded}/{r.max_marks}</td>
                        <td className="px-3 py-2 font-mono text-[11px] text-slate-600">
                          ({r.normalized_anchor?.[0]?.toFixed(3)}, {r.normalized_anchor?.[1]?.toFixed(3)}) · {r.placement_side}
                        </td>
                        <td className="px-3 py-2 text-[11px]">{r.model_id ?? "-"}</td>
                        <td className="px-3 py-2 text-[11px]">
                          {r.approved_by
                            ? `Approved by ${r.approved_by}`
                            : r.teacher_comment || (r.is_teacher_edited ? "Teacher edited" : r.trigger)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          )}
          <div className="max-h-48 overflow-y-auto rounded-md border border-slate-200 bg-slate-50 p-3 text-[11px]">
            {audit.audit_events.length === 0 ? (
              <p className="text-slate-500">No marking audit events recorded yet.</p>
            ) : (
              audit.audit_events.map((ev) => (
                <div key={ev.id} className="flex flex-wrap justify-between gap-2 border-b border-slate-200/70 py-1.5 last:border-0">
                  <div>
                    <span className="font-semibold text-slate-900">{ev.action}</span>{" "}
                    <span className="text-slate-600">by {ev.user}</span>
                    {ev.comment && <span className="ml-2 italic text-slate-700">— {ev.comment}</span>}
                  </div>
                  <span className="font-mono text-slate-500">{ev.timestamp ?? ""}</span>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </section>
  );
}

function StatusItem({ title, state, message }: { title: string; state: string; message: string }) {
  return (
    <div className="rounded border border-slate-200 bg-slate-50/70 p-2">
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-slate-800">{title}</span>
        <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${stageColor(state)}`}>
          {state}
        </span>
      </div>
      <p className="mt-1 text-[10px] leading-snug text-slate-600">{message}</p>
    </div>
  );
}
