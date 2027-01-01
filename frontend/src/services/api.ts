const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

export interface HealthStatus {
  status: string;
  groq_configured: boolean;
  groq_model: string;
  ocr_execution_mode: string;
}

export interface Exam {
  id: string;
  name: string;
  subject: string;
  language: string;
  status: string;
}

export interface AuditEntry {
  id: string;
  entity: string;
  entity_id: string;
  action: string;
  user: string;
  timestamp: string | null;
  old_value: Record<string, unknown> | null;
  new_value: Record<string, unknown> | null;
  comment: string | null;
}

export interface SheetSummary {
  sheet_id: string;
  exam_id?: string;
  exam_name?: string;
  exam_subject?: string;
  student_ref: string;
  source_filename: string;
  status: string;
  page_count: number;
  total_lines: number;
  created_at: string | null;
}

export interface DetectedLineInfo {
  line_id: string;
  line_order: number;
  bbox: [number, number, number, number];
  ocr_status: string;
  text: string;
  confidence: number | null;
  needs_review: boolean;
  crop_url: string;
}

export interface SheetPageProof {
  page_id: string;
  page_number: number;
  quality_score: number | null;
  skew_angle_deg: number | null;
  is_poor_quality: boolean;
  quality_flags: string[];
  line_count: number;
  raw_image_url: string;
  processed_image_url: string;
  overlay_image_url: string;
  mask_image_url: string;
  lines: DetectedLineInfo[];
}

export interface SheetPagesResponse {
  sheet_id: string;
  student_ref: string;
  status: string;
  page_count: number;
  pages: SheetPageProof[];
}

export interface PageDiagnostics {
  page_id: string;
  page_number: number;
  opencv_version: string;
  raw_dimensions: [number, number];
  processed_dimensions: [number, number] | null;
  blur_variance: number;
  contrast_stddev: number;
  ink_ratio: number;
  skew_angle_deg: number | null;
  quality_score: number | null;
  is_poor_quality: boolean;
  quality_flags: string[];
  line_count: number;
  ruled_line_pixels_removed: number;
  thresholds: {
    min_blur_variance: number;
    min_contrast_stddev: number;
    blank_page_ink_ratio_threshold: number;
  };
}

export interface CropTransform {
  raw_width: number;
  raw_height: number;
  offset_x: number;
  offset_y: number;
  processed_width: number;
  processed_height: number;
  skew_angle_deg: number;
}

export interface ScanLineItem {
  line_id: string;
  page_id: string;
  page_number: number;
  line_order: number;
  bbox: [number, number, number, number];
  text: string;
  ocr_status: string;
  confidence: number | null;
  needs_review: boolean;
  ocr_error: string | null;
  mapping_status: string;
  question_id: string | null;
  question_number: string | null;
  is_equation_hint: boolean;
  crop_url: string;
}

export interface ScanParagraphBlock {
  id: string;
  bbox: [number, number, number, number];
  line_ids: string[];
  question_id: string | null;
  question_number: string | null;
}

export interface ScanDiagramRegion {
  id: string;
  bbox: [number, number, number, number];
  shape: string;
  vertices: number;
}

export interface EvaluationEvidenceItem {
  type?: string;
  quote: string;
  line_ids?: string[];
}

export interface EvaluationCriterionDetail {
  mark_id: string;
  criterion_id: string;
  criterion_name: string;
  awarded: number;
  max_marks: number;
  verdict?: "correct" | "partial" | "wrong";
  bbox?: [number, number, number, number];
  explanation: string;
  evidence: EvaluationEvidenceItem[];
  missing_concepts: string[];
  status: string;
  is_teacher_edited: boolean;
}

export interface ScanQuestionEvaluation {
  question_id: string;
  question_number: string;
  question_text: string;
  bbox: [number, number, number, number];
  line_ids: string[];
  awarded: number;
  max_marks: number;
  validation_status: string;
  review_flags: string[];
  needs_review: boolean;
  criteria: EvaluationCriterionDetail[];
}

export interface ScanPageData {
  page_id: string;
  page_number: number;
  quality_score: number | null;
  skew_angle_deg: number | null;
  is_poor_quality: boolean;
  quality_flags: string[];
  transform: CropTransform;
  image_url: string;
  processed_image_url: string;
  overlay_image_url: string;
  mask_image_url: string;
  line_count: number;
  lines: ScanLineItem[];
  paragraphs: ScanParagraphBlock[];
  diagrams: ScanDiagramRegion[];
  evaluations: ScanQuestionEvaluation[];
}

export interface OcrJobBrief {
  job_id: string;
  status: string;
  model_id: string | null;
  error_message: string | null;
}

export interface StageStatus {
  state: string;
  message: string;
}

export interface SheetScanSnapshot {
  sheet_id: string;
  exam_id: string;
  student_ref: string;
  status: string;
  page_count: number;
  total_lines: number;
  ocr_completed_count: number;
  ocr_pending_count: number;
  ocr_failed_count: number;
  mapped_count: number;
  evaluated_question_count: number;
  has_validated_marks?: boolean;
  validated_total_awarded?: number | null;
  validated_total_max_marks?: number;
  paper_total_marks?: number;
  workflow_mode: "evaluated" | "ocr_completed_awaiting_eval" | "kaggle_running" | "awaiting_kaggle_ocr" | "opencv_only";
  paper_confirmed: boolean;
  confirmed_question_count: number;
  rubric_ready_question_count: number;
  groq_configured: boolean;
  pipeline_status?: {
    question_paper: StageStatus;
    kaggle_ocr: StageStatus;
    ai_marks: StageStatus;
  };
  ocr_job: OcrJobBrief | null;
  pages: ScanPageData[];
}

export interface QuestionRow {
  id?: string;
  number: string;
  text: string;
  max_marks: number;
  sub_parts: string[];
  has_diagram: boolean;
  has_active_rubric?: boolean;
}

export interface ExtractedSubquestion {
  question_id: string;
  question_number: string;
  question_text: string;
  maximum_marks: number;
  question_type: string;
  has_diagram: boolean;
}

export interface ExtractedQuestionNode {
  question_id: string;
  question_number: string;
  question_text: string;
  maximum_marks: number;
  question_type: string;
  has_diagram: boolean;
  subquestions: ExtractedSubquestion[];
}

export interface QuestionPaperResponse {
  id: string;
  exam_id: string;
  source_filename: string;
  page_count: number | null;
  status: string;
  is_confirmed: boolean;
  confirmed_by: string | null;
  confirmed_at: string | null;
  total_marks: number;
  extraction_status: string;
  extraction_model: string | null;
  subject: string;
  topics: string[];
  instructions: string[];
  stated_total_marks: number;
  extracted_hierarchy: ExtractedQuestionNode[];
  warnings: string[];
  questions: QuestionRow[];
}

export interface QuestionEvaluationSummaryRow {
  question_id: string;
  question_number: string;
  question_text: string;
  max_marks: number;
  awarded: number;
  status: string;
  needs_review: boolean;
  review_flags: string[];
  line_ids: string[];
  criteria: EvaluationCriterionDetail[];
}

export interface SheetEvaluationSummary {
  sheet_id: string;
  exam_id: string;
  student_ref: string;
  sheet_status: string;
  is_locked: boolean;
  approved_by: string | null;
  paper_confirmed: boolean;
  total_awarded: number;
  total_max_marks: number;
  question_count: number;
  unanswered_questions: string[];
  review_required_questions: string[];
  completion_status: string;
  question_results: QuestionEvaluationSummaryRow[];
}

export interface PlacedAnnotationRecord {
  question_id: string;
  question_number: string;
  group_key: string;
  page_id: string;
  page_number: number;
  ai_proposed_awarded: number;
  awarded: number;
  max_marks: number;
  normalized_anchor: [number, number];
  normalized_answer_bbox: [number, number, number, number];
  placement_side: string;
  placement_reason: string;
  is_teacher_edited: boolean;
  needs_review: boolean;
  validation_status: string;
  model_id: string | null;
  model_revision: string | null;
  evaluation_timestamp: string | null;
  teacher_comment: string | null;
  approved_by: string | null;
  approved_at: string | null;
  line_ids: string[];
}

export interface AnnotationVersionData {
  id: string;
  sheet_id: string;
  version: number;
  trigger: string;
  created_by: string;
  total_awarded: number;
  total_max_marks: number;
  pdf_sha256: string | null;
  pdf_download_url: string;
  page_image_urls: Record<string, string>;
  annotations: PlacedAnnotationRecord[];
  created_at: string | null;
}

export interface MarkingAuditHistory {
  sheet_id: string;
  student_ref: string;
  is_locked: boolean;
  approved_by: string | null;
  approved_at: string | null;
  version_count: number;
  versions: {
    version: number;
    trigger: string;
    created_by: string;
    total_awarded: number;
    total_max_marks: number;
    pdf_sha256: string | null;
    pdf_download_url: string;
    created_at: string | null;
  }[];
  question_history: Record<
    string,
    {
      version: number;
      trigger: string;
      created_at: string | null;
      question_id: string;
      page_id: string;
      page_number: number;
      ai_proposed_awarded: number;
      awarded: number;
      max_marks: number;
      normalized_anchor: [number, number];
      placement_side: string;
      model_id: string | null;
      model_revision: string | null;
      evaluation_timestamp: string | null;
      is_teacher_edited: boolean;
      teacher_comment: string | null;
      approved_by: string | null;
      approved_at: string | null;
      line_ids: string[];
    }[]
  >;
  audit_events: AuditEntry[];
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    const raw = await resp.text();
    let message = raw || `HTTP ${resp.status}`;
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed.detail === "string") {
        message = parsed.detail;
      }
    } catch {
      // keep raw text
    }
    throw new Error(message);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthStatus>("/health"),

  listExams: () => requestJson<Exam[]>(`${API_BASE}/exams`),

  createExam: (payload: { name: string; subject: string; language: string }) =>
    requestJson<Exam>(`${API_BASE}/exams`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getQuestionPaper: (examId: string) =>
    requestJson<QuestionPaperResponse | null>(`${API_BASE}/exams/${examId}/question-paper`),

  uploadQuestionPaper: (examId: string, file: File, autoExtract = true) => {
    const form = new FormData();
    form.append("file", file);
    form.append("auto_extract", String(autoExtract));
    return requestJson<QuestionPaperResponse>(
      `${API_BASE}/exams/${examId}/question-paper`,
      { method: "POST", body: form }
    );
  },

  extractQuestionPaper: (paperId: string) =>
    requestJson<QuestionPaperResponse>(`${API_BASE}/question-papers/${paperId}/extract`, {
      method: "POST",
    }),

  upsertQuestions: (paperId: string, questions: QuestionRow[], user = "teacher", replaceMissing = true) =>
    requestJson<{ paper_id: string; is_confirmed: boolean; total_marks: number; questions: QuestionRow[] }>(
      `${API_BASE}/question-papers/${paperId}/questions`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ questions, user, replace_missing: replaceMissing }),
      }
    ),

  confirmPaper: (paperId: string, user: string) =>
    requestJson<{ id: string; is_confirmed: boolean; confirmed_by: string; status: string }>(
      `${API_BASE}/question-papers/${paperId}/confirm`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user }),
      }
    ),

  uploadSheet: (examId: string, studentRef: string, language: string, file: File) => {
    const form = new FormData();
    form.append("student_ref", studentRef);
    form.append("language", language);
    form.append("file", file);
    return requestJson<{
      sheet_id: string;
      status: string;
      page_count: number;
      total_lines: number;
      ocr_note: string;
    }>(`${API_BASE}/exams/${examId}/sheets`, { method: "POST", body: form });
  },

  listAllSheets: () => requestJson<SheetSummary[]>(`${API_BASE}/sheets`),

  listSheets: (examId: string) => requestJson<SheetSummary[]>(`${API_BASE}/exams/${examId}/sheets`),

  getSheetPages: (sheetId: string) => requestJson<SheetPagesResponse>(`${API_BASE}/sheets/${sheetId}/pages`),

  getPageDiagnostics: (pageId: string) => requestJson<PageDiagnostics>(`${API_BASE}/pages/${pageId}/diagnostics`),

  getSheetScanData: (sheetId: string) => requestJson<SheetScanSnapshot>(`${API_BASE}/sheets/${sheetId}/scan-data`),

  sheetEventsUrl: (sheetId: string, startPage = 1) =>
    `${API_BASE}/sheets/${sheetId}/events?start_page=${startPage}`,

  startEvaluation: (sheetId: string) =>
    requestJson<{
      sheet_id: string;
      started: boolean;
      stage: string;
      workflow_mode?: string;
      ocr_job?: OcrJobBrief | null;
      message: string;
    }>(`${API_BASE}/sheets/${sheetId}/start-evaluation`, { method: "POST" }),

  getSheetEvaluationSummary: (sheetId: string) =>
    requestJson<SheetEvaluationSummary>(`${API_BASE}/sheets/${sheetId}/evaluation-summary`),

  editMark: (markId: string, awarded: number, comment?: string, user = "teacher") =>
    requestJson<{ id: string; awarded: number; status: string; is_teacher_edited: boolean }>(
      `${API_BASE}/marks/${markId}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ awarded, user, comment: comment || null }),
      }
    ),

  approveSheet: (sheetId: string, user = "teacher", comment?: string) =>
    requestJson<{ id: string; status: string; is_locked: boolean; approved_by: string }>(
      `${API_BASE}/sheets/${sheetId}/approve`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user, comment: comment || null }),
      }
    ),

  unlockSheet: (sheetId: string, reason: string, user = "teacher") =>
    requestJson<{ id: string; status: string; is_locked: boolean }>(
      `${API_BASE}/sheets/${sheetId}/unlock`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user, reason }),
      }
    ),

  generateAnnotations: (
    sheetId: string,
    user = "teacher",
    styleMode: "combined" | "cbse_red_ink" | "stepwise_boxes" = "combined"
  ) =>
    requestJson<AnnotationVersionData>(
      `${API_BASE}/sheets/${sheetId}/annotations/generate?user=${encodeURIComponent(user)}&style_mode=${encodeURIComponent(styleMode)}`,
      { method: "POST" }
    ),

  getLatestAnnotations: (sheetId: string) =>
    requestJson<AnnotationVersionData | null>(`${API_BASE}/sheets/${sheetId}/annotations/latest`),

  listAnnotationVersions: (sheetId: string) =>
    requestJson<AnnotationVersionData[]>(`${API_BASE}/sheets/${sheetId}/annotations/versions`),

  getMarkingAudit: (sheetId: string) =>
    requestJson<MarkingAuditHistory>(`${API_BASE}/sheets/${sheetId}/annotations/audit`),

  exportOcrJob: (examId: string, operatorToken?: string) =>
    requestJson<{ job_id: string; status: string; package_sha256: string; line_count: number; download_url: string }>(
      `${API_BASE}/exams/${examId}/ocr-jobs/export`,
      {
        method: "POST",
        headers: operatorToken ? { "X-Operator-Token": operatorToken } : undefined,
      }
    ),

  importOcrResults: (jobId: string, file: File, operatorToken?: string) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<{ job_id: string; status: string; succeeded: number; failed: number; missing_line_ids: string[] }>(
      `${API_BASE}/ocr-jobs/${jobId}/import`,
      {
        method: "POST",
        headers: operatorToken ? { "X-Operator-Token": operatorToken } : undefined,
        body: form,
      }
    );
  },

  listAudit: () => requestJson<AuditEntry[]>(`${API_BASE}/audit`),

  getExamAnomalies: (examId: string) =>
    requestJson<{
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
    }>(`${API_BASE}/exams/${examId}/anomalies`),

  excelExportUrl: (examId: string) => `${API_BASE}/exams/${examId}/export/excel`,
  csvExportUrl: (examId: string) => `${API_BASE}/exams/${examId}/export/csv`,
};
