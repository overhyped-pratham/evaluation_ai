import { useEffect, useState } from "react";
import { api, PageDiagnostics, SheetPagesResponse, SheetSummary } from "../services/api";

type ViewMode = "overlay" | "side-by-side" | "mask" | "raw" | "processed";

interface Props {
  examId: string;
  sheets: SheetSummary[];
  selectedSheetId: string;
  onSelectSheet: (sheetId: string) => void;
}

export function OpenCvProofPanel({ examId, sheets, selectedSheetId, onSelectSheet }: Props) {
  const [sheetData, setSheetData] = useState<SheetPagesResponse | null>(null);
  const [pageIndex, setPageIndex] = useState(0);
  const [viewMode, setViewMode] = useState<ViewMode>("overlay");
  const [diagnostics, setDiagnostics] = useState<PageDiagnostics | null>(null);
  const [loadingPages, setLoadingPages] = useState(false);
  const [loadingDiag, setLoadingDiag] = useState(false);
  const [proofError, setProofError] = useState("");
  const [zoomUrl, setZoomUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedSheetId) {
      setSheetData(null);
      setDiagnostics(null);
      return;
    }
    let cancelled = false;
    setLoadingPages(true);
    setProofError("");
    api
      .getSheetPages(selectedSheetId)
      .then((res) => {
        if (cancelled) return;
        setSheetData(res);
        setPageIndex(0);
      })
      .catch((err) => {
        if (!cancelled) setProofError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoadingPages(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSheetId]);

  const currentPage = sheetData?.pages[pageIndex] ?? null;

  useEffect(() => {
    if (!currentPage) {
      setDiagnostics(null);
      return;
    }
    let cancelled = false;
    setLoadingDiag(true);
    api
      .getPageDiagnostics(currentPage.page_id)
      .then((res) => {
        if (!cancelled) setDiagnostics(res);
      })
      .catch(() => {
        if (!cancelled) setDiagnostics(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingDiag(false);
      });
    return () => {
      cancelled = true;
    };
  }, [currentPage?.page_id]);

  if (!examId) {
    return null;
  }

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-6">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold text-slate-900">OpenCV Processing Proof</h2>
            {diagnostics && (
              <span className="rounded-full bg-indigo-100 px-2.5 py-0.5 text-xs font-semibold text-indigo-900">
                OpenCV v{diagnostics.opencv_version}
              </span>
            )}
            {currentPage && (
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  currentPage.is_poor_quality
                    ? "bg-rose-100 text-rose-900"
                    : "bg-emerald-100 text-emerald-900"
                }`}
              >
                {currentPage.is_poor_quality
                  ? `Flagged: ${currentPage.quality_flags.join(", ")}`
                  : "Quality PASS"}
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-600">
            Inspect raw vs. preprocessed page output, deskew/blur/contrast metrics, ruled-line suppression mask,
            and exact bounding boxes & line crops produced by OpenCV.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedSheetId}
            onChange={(e) => onSelectSheet(e.target.value)}
            className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
          >
            <option value="">Select uploaded sheet...</option>
            {sheets.map((s) => (
              <option key={s.sheet_id} value={s.sheet_id}>
                {s.student_ref} — {s.source_filename} ({s.page_count}p, {s.total_lines} lines)
              </option>
            ))}
          </select>

          {sheetData && sheetData.pages.length > 0 && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={pageIndex === 0}
                onClick={() => setPageIndex((p) => Math.max(0, p - 1))}
                className="rounded-md border border-slate-300 px-2.5 py-1.5 text-xs font-medium text-slate-700 disabled:opacity-40"
              >
                Prev
              </button>
              <select
                value={pageIndex}
                onChange={(e) => setPageIndex(Number(e.target.value))}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
              >
                {sheetData.pages.map((p, idx) => (
                  <option key={p.page_id} value={idx}>
                    Page {p.page_number} ({p.line_count} lines)
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={pageIndex >= sheetData.pages.length - 1}
                onClick={() => setPageIndex((p) => Math.min(sheetData.pages.length - 1, p + 1))}
                className="rounded-md border border-slate-300 px-2.5 py-1.5 text-xs font-medium text-slate-700 disabled:opacity-40"
              >
                Next
              </button>
            </div>
          )}
        </div>
      </div>

      {proofError && (
        <div className="mb-4 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
          {proofError}
        </div>
      )}

      {sheets.length === 0 ? (
        <p className="text-sm text-slate-500">
          Upload an answer sheet above to run OpenCV preprocessing and inspect the visual proof here.
        </p>
      ) : loadingPages ? (
        <p className="text-sm text-slate-500">Loading OpenCV processed pages...</p>
      ) : !currentPage ? (
        <p className="text-sm text-slate-500">Select an uploaded sheet above to inspect OpenCV outputs.</p>
      ) : (
        <div className="space-y-6">
          {/* OpenCV Metrics Cards */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
            <MetricCard
              label="Quality Score"
              value={currentPage.quality_score != null ? currentPage.quality_score.toFixed(3) : "-"}
              sub="0.000 – 1.000"
              accent={currentPage.is_poor_quality ? "rose" : "emerald"}
            />
            <MetricCard
              label="Skew Angle"
              value={currentPage.skew_angle_deg != null ? `${currentPage.skew_angle_deg}°` : "-"}
              sub="minAreaRect"
            />
            <MetricCard
              label="Blur Variance"
              value={diagnostics ? String(diagnostics.blur_variance) : loadingDiag ? "..." : "-"}
              sub={diagnostics ? `min ${diagnostics.thresholds.min_blur_variance}` : "Laplacian"}
              accent={
                diagnostics && diagnostics.blur_variance < diagnostics.thresholds.min_blur_variance
                  ? "rose"
                  : "default"
              }
            />
            <MetricCard
              label="Contrast StdDev"
              value={diagnostics ? String(diagnostics.contrast_stddev) : loadingDiag ? "..." : "-"}
              sub={diagnostics ? `min ${diagnostics.thresholds.min_contrast_stddev}` : "grayscale"}
            />
            <MetricCard
              label="Ink Ratio"
              value={diagnostics ? `${(diagnostics.ink_ratio * 100).toFixed(2)}%` : loadingDiag ? "..." : "-"}
              sub="Otsu binary"
            />
            <MetricCard
              label="Lines Found"
              value={String(currentPage.line_count)}
              sub="projection + valley"
              accent="indigo"
            />
            <MetricCard
              label="Ruled Px Cut"
              value={
                diagnostics ? diagnostics.ruled_line_pixels_removed.toLocaleString() : loadingDiag ? "..." : "-"
              }
              sub="morph. open/sub"
            />
            <MetricCard
              label="Crop Size"
              value={
                diagnostics?.processed_dimensions
                  ? `${diagnostics.processed_dimensions[0]}×${diagnostics.processed_dimensions[1]}`
                  : "-"
              }
              sub={
                diagnostics
                  ? `from ${diagnostics.raw_dimensions[0]}×${diagnostics.raw_dimensions[1]}`
                  : "px"
              }
            />
          </div>

          {/* Visual Proof Tabs */}
          <div>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {(
                  [
                    ["overlay", "Line Boxes Overlay"],
                    ["side-by-side", "Raw vs Processed"],
                    ["mask", "Ruled-Line Suppression Mask"],
                    ["raw", "Raw Original"],
                    ["processed", "Processed Grayscale"],
                  ] as [ViewMode, string][]
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setViewMode(mode)}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                      viewMode === mode
                        ? "bg-slate-900 text-white"
                        : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <span className="text-[11px] text-slate-500">Click any image to open full view</span>
            </div>

            {viewMode === "side-by-side" ? (
              <div className="grid gap-4 md:grid-cols-2">
                <figure className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
                  <figcaption className="border-b border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700">
                    Raw Input Page {currentPage.page_number}
                  </figcaption>
                  <img
                    src={currentPage.raw_image_url}
                    alt={`Raw page ${currentPage.page_number}`}
                    onClick={() => setZoomUrl(currentPage.raw_image_url)}
                    className="max-h-[620px] w-full cursor-zoom-in object-contain p-2"
                  />
                </figure>
                <figure className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
                  <figcaption className="border-b border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700">
                    OpenCV Processed (Grayscale + Deskew + Margin Crop)
                  </figcaption>
                  <img
                    src={currentPage.processed_image_url}
                    alt={`Processed page ${currentPage.page_number}`}
                    onClick={() => setZoomUrl(currentPage.processed_image_url)}
                    className="max-h-[620px] w-full cursor-zoom-in object-contain p-2"
                  />
                </figure>
              </div>
            ) : (
              <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
                {viewMode === "mask" && (
                  <div className="flex flex-wrap items-center gap-4 border-b border-slate-200 bg-white px-3 py-2 text-xs text-slate-700">
                    <span className="flex items-center gap-1.5">
                      <span className="inline-block h-3 w-3 rounded-sm bg-zinc-900" />
                      Kept Handwriting / Text Ink
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="inline-block h-3 w-3 rounded-sm bg-red-600" />
                      Suppressed Ruled / Margin Lines (excluded from detection only)
                    </span>
                  </div>
                )}
                <img
                  src={
                    viewMode === "overlay"
                      ? currentPage.overlay_image_url
                      : viewMode === "mask"
                        ? currentPage.mask_image_url
                        : viewMode === "raw"
                          ? currentPage.raw_image_url
                          : currentPage.processed_image_url
                  }
                  alt={`OpenCV ${viewMode} proof for page ${currentPage.page_number}`}
                  onClick={() =>
                    setZoomUrl(
                      viewMode === "overlay"
                        ? currentPage.overlay_image_url
                        : viewMode === "mask"
                          ? currentPage.mask_image_url
                          : viewMode === "raw"
                            ? currentPage.raw_image_url
                            : currentPage.processed_image_url
                    )
                  }
                  className="max-h-[680px] w-full cursor-zoom-in object-contain p-2"
                />
              </div>
            )}
          </div>

          {/* Individual Detected Line Crops */}
          <div>
            <h3 className="mb-3 text-sm font-semibold text-slate-900">
              OpenCV Cropped Lines ({currentPage.lines.length})
            </h3>
            {currentPage.lines.length === 0 ? (
              <p className="text-xs text-slate-500">No text lines detected on this page.</p>
            ) : (
              <div className="grid gap-3 md:grid-cols-2">
                {currentPage.lines.map((ln) => {
                  const [x0, y0, x1, y1] = ln.bbox;
                  return (
                    <div
                      key={ln.line_id}
                      className="overflow-hidden rounded-md border border-slate-200 bg-slate-50"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-3 py-1.5 text-[11px]">
                        <div className="flex items-center gap-2">
                          <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono font-semibold text-white">
                            L{ln.line_order}
                          </span>
                          <span className="font-mono text-slate-600">
                            bbox [{x0}, {y0}, {x1}, {y1}] ({x1 - x0}×{y1 - y0} px)
                          </span>
                        </div>
                        <span
                          className={`rounded-full px-2 py-0.5 font-medium ${
                            ln.ocr_status === "completed"
                              ? "bg-emerald-100 text-emerald-900"
                              : ln.ocr_status === "failed"
                                ? "bg-rose-100 text-rose-900"
                                : "bg-amber-100 text-amber-900"
                          }`}
                        >
                          {ln.ocr_status}
                        </span>
                      </div>
                      <div className="bg-white p-2">
                        <img
                          src={ln.crop_url}
                          alt={`Line ${ln.line_order} crop`}
                          loading="lazy"
                          onClick={() => setZoomUrl(ln.crop_url)}
                          className="max-h-24 w-full cursor-zoom-in rounded border border-slate-100 object-contain object-left"
                        />
                        {ln.text && (
                          <p className="mt-1.5 border-t border-slate-100 pt-1 text-xs text-slate-700">
                            {ln.text}
                          </p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}

      {zoomUrl && (
        <div
          onClick={() => setZoomUrl(null)}
          className="fixed inset-0 z-50 flex cursor-zoom-out items-center justify-center bg-black/80 p-6"
        >
          <img
            src={zoomUrl}
            alt="Zoomed OpenCV proof"
            className="max-h-full max-w-full rounded bg-white object-contain p-2 shadow-2xl"
          />
        </div>
      )}
    </section>
  );
}

function MetricCard({
  label,
  value,
  sub,
  accent = "default",
}: {
  label: string;
  value: string;
  sub: string;
  accent?: "default" | "emerald" | "rose" | "indigo";
}) {
  const valueClass =
    accent === "emerald"
      ? "text-emerald-700"
      : accent === "rose"
        ? "text-rose-700"
        : accent === "indigo"
          ? "text-indigo-700"
          : "text-slate-900";
  return (
    <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">{label}</div>
      <div className={`mt-0.5 truncate font-mono text-sm font-bold ${valueClass}`}>{value}</div>
      <div className="truncate text-[10px] text-slate-500">{sub}</div>
    </div>
  );
}
