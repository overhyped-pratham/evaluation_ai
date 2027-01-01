import { useEffect, useState } from "react";
import { api, SheetEvaluationSummary, SheetSummary } from "../services/api";

interface Props {
  examId: string;
  sheets: SheetSummary[];
  selectedSheetId: string;
  onSelectSheet: (sheetId: string) => void;
}

export function EvaluationSummaryPanel({ examId, sheets, selectedSheetId, onSelectSheet }: Props) {
  const [summary, setSummary] = useState<SheetEvaluationSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [teacherName, setTeacherName] = useState("teacher");
  const [editingMarkId, setEditingMarkId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState("");
  const [editComment, setEditComment] = useState("");
  const [unlockReason, setUnlockReason] = useState("");
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  async function refresh() {
    if (!selectedSheetId) {
      setSummary(null);
      return;
    }
    setLoading(true);
    try {
      const data = await api.getSheetEvaluationSummary(selectedSheetId);
      setSummary(data);
    } catch (error) {
      setErr(String(error));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    setMsg("");
    setErr("");
    refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSheetId]);

  async function handleSaveMark(markId: string) {
    setMsg("");
    setErr("");
    try {
      await api.editMark(markId, Number(editValue), editComment, teacherName || "teacher");
      setEditingMarkId(null);
      setEditComment("");
      setMsg("Updated mark and logged teacher override in audit trail.");
      await refresh();
    } catch (error) {
      setErr(String(error));
    }
  }

  async function handleApprove() {
    if (!selectedSheetId) return;
    setMsg("");
    setErr("");
    try {
      await api.approveSheet(selectedSheetId, teacherName || "teacher", "Approved via summary view");
      setMsg("Sheet approved and locked! Ready for export.");
      await refresh();
    } catch (error) {
      setErr(String(error));
    }
  }

  async function handleUnlock() {
    if (!selectedSheetId || !unlockReason.trim()) return;
    setMsg("");
    setErr("");
    try {
      await api.unlockSheet(selectedSheetId, unlockReason.trim(), teacherName || "teacher");
      setUnlockReason("");
      setMsg("Sheet unlocked for edits (re-approval required).");
      await refresh();
    } catch (error) {
      setErr(String(error));
    }
  }

  return (
    <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Evaluation Summary & Teacher Approval</h2>
          <p className="text-xs text-slate-600">
            AI-proposed marks are never final until approved. Totals are calculated independently by the backend.
          </p>
        </div>
        <select
          value={selectedSheetId}
          onChange={(e) => onSelectSheet(e.target.value)}
          className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium"
        >
          <option value="">Select sheet...</option>
          {sheets.map((s) => (
            <option key={s.sheet_id} value={s.sheet_id}>
              {s.student_ref} — {s.source_filename}
            </option>
          ))}
        </select>
      </div>

      {msg && <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-900">{msg}</div>}
      {err && <div className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">{err}</div>}

      {loading ? (
        <p className="text-sm text-slate-500">Loading evaluation summary...</p>
      ) : !summary ? (
        <p className="text-sm text-slate-500">Select an answer sheet to review its question-wise marks.</p>
      ) : (
        <div className="space-y-5">
          {/* Summary cards */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-slate-500">Student</div>
              <div className="mt-1 text-sm font-bold text-slate-900">{summary.student_ref}</div>
            </div>
            <div className="rounded-md border border-emerald-200 bg-emerald-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-emerald-700">Total Score</div>
              <div className="mt-1 font-mono text-sm font-bold text-emerald-900">
                {summary.total_awarded} / {summary.total_max_marks}
              </div>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-slate-500">Status</div>
              <div className="mt-1 text-xs font-semibold text-slate-900">{summary.completion_status}</div>
            </div>
            <div className="rounded-md border border-amber-200 bg-amber-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-amber-700">Unanswered</div>
              <div className="mt-1 text-xs font-semibold text-amber-900">
                {summary.unanswered_questions.length > 0 ? summary.unanswered_questions.join(", ") : "None"}
              </div>
            </div>
            <div className="rounded-md border border-indigo-200 bg-indigo-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-indigo-700">Needs Review</div>
              <div className="mt-1 text-xs font-semibold text-indigo-900">
                {summary.review_required_questions.length > 0
                  ? summary.review_required_questions.join(", ")
                  : "None"}
              </div>
            </div>
          </div>

          {summary.question_results.length === 0 ? (
            <p className="rounded border border-dashed border-slate-300 p-4 text-center text-xs text-slate-500">
              No question paper configured for this exam yet. Upload & confirm a question paper under Upload & OCR.
            </p>
          ) : (
            <div className="space-y-2.5">
              {summary.question_results.map((qr) => (
                <div key={qr.question_id} className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-xs font-bold text-white">
                        Q{qr.question_number}
                      </span>
                      <span className="text-xs font-medium text-slate-800">{qr.question_text}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                          qr.status === "evaluated"
                            ? "bg-emerald-100 text-emerald-900"
                            : qr.status === "unanswered"
                              ? "bg-slate-200 text-slate-700"
                              : "bg-amber-100 text-amber-900"
                        }`}
                      >
                        {qr.status}
                      </span>
                      <span className="font-mono text-sm font-bold text-slate-900">
                        {qr.awarded} / {qr.max_marks}
                      </span>
                    </div>
                  </div>

                  {qr.criteria.length > 0 && (
                    <div className="mt-2 space-y-2 border-t border-slate-200 pt-2">
                      {qr.criteria.map((c) => (
                        <div key={c.mark_id} className="rounded bg-white p-2.5 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-semibold text-slate-800">
                              {c.criterion_name}{" "}
                              {c.is_teacher_edited && (
                                <span className="ml-1 rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] text-indigo-800">
                                  Teacher edited
                                </span>
                              )}
                            </span>
                            <div className="flex items-center gap-2">
                              <span className="font-mono font-bold text-slate-900">
                                {c.awarded} / {c.max_marks}
                              </span>
                              {!summary.is_locked && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setEditingMarkId(c.mark_id);
                                    setEditValue(String(c.awarded));
                                    setEditComment("");
                                  }}
                                  className="text-[11px] font-medium text-indigo-600 underline"
                                >
                                  Override
                                </button>
                              )}
                            </div>
                          </div>
                          {c.explanation && <p className="mt-1 text-slate-600">{c.explanation}</p>}
                          {c.evidence.length > 0 && (
                            <div className="mt-1.5 space-y-1">
                              {c.evidence.map((ev, i) => (
                                <blockquote
                                  key={i}
                                  className="border-l-2 border-cyan-500 bg-cyan-50 px-2 py-1 text-[11px] italic text-slate-700"
                                >
                                  &ldquo;{ev.quote}&rdquo;
                                </blockquote>
                              ))}
                            </div>
                          )}
                          {c.missing_concepts.length > 0 && (
                            <p className="mt-1 text-[11px] text-amber-800">
                              Missing: {c.missing_concepts.join(", ")}
                            </p>
                          )}

                          {editingMarkId === c.mark_id && (
                            <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2">
                              <input
                                type="number"
                                step="0.5"
                                min="0"
                                max={c.max_marks}
                                value={editValue}
                                onChange={(e) => setEditValue(e.target.value)}
                                className="w-20 rounded border border-slate-300 px-2 py-1 font-mono text-xs"
                              />
                              <input
                                value={editComment}
                                onChange={(e) => setEditComment(e.target.value)}
                                placeholder="Reason / teacher comment"
                                className="flex-1 rounded border border-slate-300 px-2 py-1 text-xs"
                              />
                              <button
                                type="button"
                                onClick={() => handleSaveMark(c.mark_id)}
                                className="rounded bg-slate-900 px-3 py-1 text-xs font-medium text-white"
                              >
                                Save
                              </button>
                              <button
                                type="button"
                                onClick={() => setEditingMarkId(null)}
                                className="rounded border border-slate-300 px-2.5 py-1 text-xs"
                              >
                                Cancel
                              </button>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}

          {/* Approval & export bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-4">
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={teacherName}
                onChange={(e) => setTeacherName(e.target.value)}
                placeholder="Teacher name"
                className="rounded-md border border-slate-300 px-2.5 py-1.5 text-xs"
              />
              {!summary.is_locked ? (
                <button
                  type="button"
                  onClick={handleApprove}
                  className="rounded-md bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  Approve & Lock Sheet
                </button>
              ) : (
                <div className="flex items-center gap-2">
                  <input
                    value={unlockReason}
                    onChange={(e) => setUnlockReason(e.target.value)}
                    placeholder="Reason to unlock"
                    className="rounded-md border border-amber-300 px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    disabled={!unlockReason.trim()}
                    onClick={handleUnlock}
                    className="rounded-md bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-40"
                  >
                    Unlock for Re-approval
                  </button>
                </div>
              )}
            </div>

            {examId && (
              <div className="flex gap-2">
                <a
                  href={api.excelExportUrl(examId)}
                  className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white"
                >
                  Export Excel (.xlsx)
                </a>
                <a
                  href={api.csvExportUrl(examId)}
                  className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
                >
                  Export CSV
                </a>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
