import { useEffect, useState } from "react";
import { api, QuestionPaperResponse, QuestionRow } from "../services/api";

interface Props {
  examId: string;
  onPaperChanged: (paper: QuestionPaperResponse | null) => void;
}

export function QuestionPaperPanel({ examId, onPaperChanged }: Props) {
  const [paper, setPaper] = useState<QuestionPaperResponse | null>(null);
  const [draftRows, setDraftRows] = useState<QuestionRow[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [reextracting, setReextracting] = useState(false);
  const [showJson, setShowJson] = useState(false);
  const [teacherName, setTeacherName] = useState("teacher");
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => {
    setMsg("");
    setErr("");
    if (!examId) {
      setPaper(null);
      setDraftRows([]);
      onPaperChanged(null);
      return;
    }
    api
      .getQuestionPaper(examId)
      .then((res) => {
        setPaper(res);
        setDraftRows(res?.questions ?? []);
        onPaperChanged(res);
      })
      .catch(() => {
        setPaper(null);
        setDraftRows([]);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [examId]);

  const totalDraftMarks = draftRows.reduce((acc, r) => acc + (Number(r.max_marks) || 0), 0);

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!examId || !file) return;
    setUploading(true);
    setMsg("");
    setErr("");
    try {
      const res = await api.uploadQuestionPaper(examId, file, true);
      setPaper(res);
      setDraftRows(res.questions ?? []);
      setFile(null);
      onPaperChanged(res);
      setMsg(
        res.questions.length > 0
          ? `Extracted ${res.questions.length} question(s) totaling ${res.total_marks} marks. Review and confirm below.`
          : "Question paper uploaded. Review any warnings below and add/edit questions before confirming."
      );
    } catch (error) {
      setErr(String(error));
    } finally {
      setUploading(false);
    }
  }

  async function handleReextract() {
    if (!paper) return;
    setReextracting(true);
    setMsg("");
    setErr("");
    try {
      const res = await api.extractQuestionPaper(paper.id);
      setPaper(res);
      setDraftRows(res.questions ?? []);
      onPaperChanged(res);
      setMsg(`Re-extracted ${res.questions.length} question(s) (${res.total_marks} marks).`);
    } catch (error) {
      setErr(String(error));
    } finally {
      setReextracting(false);
    }
  }

  function updateRow(idx: number, patch: Partial<QuestionRow>) {
    setDraftRows((prev) => prev.map((row, i) => (i === idx ? { ...row, ...patch } : row)));
  }

  function addRow() {
    setDraftRows((prev) => [
      ...prev,
      { number: String(prev.length + 1), text: "", max_marks: 5, sub_parts: [], has_diagram: false },
    ]);
  }

  function removeRow(idx: number) {
    setDraftRows((prev) => prev.filter((_, i) => i !== idx));
  }

  async function handleSaveQuestions() {
    if (!paper) return;
    setSaving(true);
    setMsg("");
    setErr("");
    try {
      const cleaned = draftRows.map((r) => ({
        number: r.number.trim(),
        text: r.text.trim(),
        max_marks: Number(r.max_marks),
        sub_parts: r.sub_parts ?? [],
        has_diagram: Boolean(r.has_diagram),
      }));
      await api.upsertQuestions(paper.id, cleaned, teacherName || "teacher", true);
      const refreshed = await api.getQuestionPaper(examId);
      setPaper(refreshed);
      setDraftRows(refreshed?.questions ?? []);
      onPaperChanged(refreshed);
      setMsg("Saved question changes. Confirmation is required before grading.");
    } catch (error) {
      setErr(String(error));
    } finally {
      setSaving(false);
    }
  }

  async function handleConfirm() {
    if (!paper) return;
    setConfirming(true);
    setMsg("");
    setErr("");
    try {
      // Save any pending inline edits first so the confirmed record matches what teacher sees
      if (draftRows.length > 0) {
        const cleaned = draftRows.map((r) => ({
          number: r.number.trim(),
          text: r.text.trim(),
          max_marks: Number(r.max_marks),
          sub_parts: r.sub_parts ?? [],
          has_diagram: Boolean(r.has_diagram),
        }));
        await api.upsertQuestions(paper.id, cleaned, teacherName || "teacher", true);
      }
      await api.confirmPaper(paper.id, teacherName || "teacher");
      const refreshed = await api.getQuestionPaper(examId);
      setPaper(refreshed);
      setDraftRows(refreshed?.questions ?? []);
      onPaperChanged(refreshed);
      setMsg("Question paper confirmed! Dynamic question-aware evaluation is now unlocked.");
    } catch (error) {
      setErr(String(error));
    } finally {
      setConfirming(false);
    }
  }

  return (
    <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">1. Upload & Extract Question Paper</h2>
          <p className="text-xs text-slate-600">
            Upload a question paper (PDF, PNG, JPG). Text-selectable PDFs are automatically parsed with{" "}
            <code>openai/gpt-oss-120b</code> into questions, subquestions, and maximum marks.
          </p>
        </div>
        {paper && (
          <span
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              paper.is_confirmed
                ? "bg-emerald-100 text-emerald-900"
                : "bg-amber-100 text-amber-900"
            }`}
          >
            {paper.is_confirmed ? `Confirmed by ${paper.confirmed_by ?? "teacher"}` : "Awaiting Teacher Confirmation"}
          </span>
        )}
      </div>

      {msg && <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-900">{msg}</div>}
      {err && <div className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">{err}</div>}

      <form onSubmit={handleUpload} className="flex flex-wrap items-center gap-3 rounded-md border border-slate-200 bg-slate-50 p-3">
        <input
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.webp"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="text-sm"
        />
        <button
          disabled={!examId || !file || uploading}
          className="rounded-md bg-slate-900 px-4 py-2 text-xs font-semibold text-white disabled:opacity-40"
        >
          {uploading ? "Extracting questions..." : "Upload Question Paper & Extract"}
        </button>
        {paper && (
          <button
            type="button"
            disabled={reextracting}
            onClick={handleReextract}
            className="rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
          >
            {reextracting ? "Re-extracting..." : "Re-run AI Extraction"}
          </button>
        )}
      </form>

      {paper && (
        <div className="space-y-4 border-t border-slate-100 pt-4">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-700">
            <span className="rounded bg-slate-100 px-2 py-1 font-medium">File: {paper.source_filename}</span>
            {paper.subject && <span className="rounded bg-indigo-50 px-2 py-1 font-medium text-indigo-800">Subject: {paper.subject}</span>}
            {paper.extraction_model && (
              <span className="rounded bg-cyan-50 px-2 py-1 font-medium text-cyan-900">
                Extracted via {paper.extraction_model}
              </span>
            )}
            <span className="rounded bg-emerald-50 px-2 py-1 font-semibold text-emerald-900">
              Calculated Total: {totalDraftMarks} marks
            </span>
            {paper.stated_total_marks > 0 && paper.stated_total_marks !== totalDraftMarks && (
              <span className="rounded bg-amber-100 px-2 py-1 font-medium text-amber-900">
                Stated Total: {paper.stated_total_marks} marks
              </span>
            )}
          </div>

          {paper.warnings.length > 0 && (
            <div className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <div className="font-semibold">Extraction notes</div>
              <ul className="mt-1 list-disc pl-4">
                {paper.warnings.map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {paper.instructions.length > 0 && (
            <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
              <span className="font-semibold">Instructions:</span> {paper.instructions.join(" · ")}
            </div>
          )}

          {paper.topics.length > 0 && (
            <div className="flex flex-wrap gap-1.5 text-[11px]">
              {paper.topics.map((t, i) => (
                <span key={i} className="rounded-full bg-slate-100 px-2.5 py-0.5 text-slate-700">
                  {t}
                </span>
              ))}
            </div>
          )}

          {/* Editable question table */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                Extracted Questions ({draftRows.length})
              </h3>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowJson((v) => !v)}
                  className="text-xs font-medium text-slate-600 underline hover:text-slate-900"
                >
                  {showJson ? "Hide JSON" : "View Structured JSON"}
                </button>
                <button
                  type="button"
                  onClick={addRow}
                  className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  + Add Question
                </button>
              </div>
            </div>

            {showJson && (
              <pre className="max-h-64 overflow-auto rounded-md bg-slate-950 p-3 text-[11px] text-cyan-100">
                {JSON.stringify(
                  {
                    subject: paper.subject,
                    total_marks: totalDraftMarks,
                    questions:
                      paper.extracted_hierarchy.length > 0 ? paper.extracted_hierarchy : draftRows,
                  },
                  null,
                  2
                )}
              </pre>
            )}

            {draftRows.length === 0 ? (
              <p className="rounded border border-dashed border-slate-300 p-4 text-center text-xs text-slate-500">
                No questions yet. Click &ldquo;+ Add Question&rdquo; or upload a text-selectable PDF.
              </p>
            ) : (
              <div className="space-y-2">
                {draftRows.map((row, idx) => (
                  <div
                    key={row.id ?? idx}
                    className="grid gap-2 rounded-md border border-slate-200 bg-slate-50 p-2.5 md:grid-cols-[88px_1fr_90px_auto_auto]"
                  >
                    <input
                      value={row.number}
                      onChange={(e) => updateRow(idx, { number: e.target.value })}
                      placeholder="Q#"
                      className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-semibold"
                    />
                    <input
                      value={row.text}
                      onChange={(e) => updateRow(idx, { text: e.target.value })}
                      placeholder="Question text"
                      className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                    />
                    <input
                      type="number"
                      step="0.5"
                      min="0.5"
                      value={row.max_marks}
                      onChange={(e) => updateRow(idx, { max_marks: Number(e.target.value) })}
                      placeholder="Marks"
                      className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-mono"
                    />
                    <label className="flex items-center gap-1 text-[11px] text-slate-600">
                      <input
                        type="checkbox"
                        checked={row.has_diagram}
                        onChange={(e) => updateRow(idx, { has_diagram: e.target.checked })}
                      />
                      Diagram
                    </label>
                    <button
                      type="button"
                      onClick={() => removeRow(idx)}
                      className="rounded px-2 py-1 text-xs text-rose-600 hover:bg-rose-50"
                      title="Remove question"
                    >
                      Remove
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3 border-t border-slate-100 pt-3">
            <input
              value={teacherName}
              onChange={(e) => setTeacherName(e.target.value)}
              placeholder="Teacher ID / name"
              className="rounded-md border border-slate-300 px-2.5 py-1.5 text-xs"
            />
            <button
              type="button"
              disabled={saving || draftRows.length === 0}
              onClick={handleSaveQuestions}
              className="rounded-md border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-40"
            >
              {saving ? "Saving..." : "Save Edits"}
            </button>
            <button
              type="button"
              disabled={confirming || draftRows.length === 0}
              onClick={handleConfirm}
              className="rounded-md bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              {confirming ? "Confirming..." : paper.is_confirmed ? "Re-confirm Question Paper" : "Confirm Question Paper"}
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
