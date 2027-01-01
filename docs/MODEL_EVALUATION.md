# Model Evaluation Record

**Date checked:** 2026-12-29  
**Note:** No local large model weights are downloaded to developer laptops. Benchmark columns remain marked *Not yet measured* until evaluated on EvalAI's labelled sample set.

| Logical Capability | Exact Model ID | Revision | Provider / Execution | Licence | Languages / Tasks | Known Limitations | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English Handwriting OCR | `microsoft/trocr-base-handwritten` | Pin exact SHA on first Kaggle run | Kaggle GPU batch (Transformers) | MIT | Single-line English handwritten text (IAM fine-tune) | Not a page-layout detector; requires external line cropping; generation path does not emit calibrated confidence (`confidence: null` in batch contract). | **Adopt (Phase 1)** |
| Hindi Handwriting OCR | `indic-ocr-candidate-tbd` (evaluate `bodhan-ai/indic-ocr` or compatible checkpoints) | Unpinned | Kaggle GPU batch / benchmark fallback | Verify model card (Indic Open Model License / Apache-2.0 depending on checkpoint) | Devanagari / Hindi OCR | Script/handwriting accuracy unverified on our test set; must benchmark on consented/IIIT-INDIC-HW-WORDS samples before adoption. | **Defer pending benchmark** |
| Grading / Reasoning LLM | `openai/gpt-oss-120b` | Provider-managed on GroqCloud | GroqCloud API (`https://api.groq.com/openai/v1`) | Apache-2.0 (open weights) | Dynamic rubric-aware grading, partial-credit reasoning, structured JSON (`json_schema`, `strict: true`) | Verify account quota, rate limits, latency, and privacy terms before production. Self-reported confidence is uncalibrated. Never send identifiable student data without consent. | **Adopt (Phase 1 primary)** |
| Text Embeddings (RAG) | `BAAI/bge-m3` | Pin exact SHA at index build | Local CPU (if memory/latency pass) or Kaggle | MIT | Multilingual dense/sparse/multi-vector embeddings (1024-dim, up to 8192 tokens) | Large checkpoint (~2.2 GB); keep disabled in laptop dev mode until textbook corpus is ready. | **Adopt (Phase 2)** |

## Benchmark Plan (To Execute)
- **English OCR:** CER/WER on IAM subset and synthetic skewed pages via `scripts/evaluate_ocr.py`.
- **Hindi OCR:** CER/WER reported separately from English on IIIT-INDIC-HW-WORDS (CC-BY-4.0 community mirror) or typed Hindi fallback (clearly labelled).
- **Grading (`openai/gpt-oss-120b`):** MAE vs teacher marks, per-criterion agreement, off-topic detection rate, invalid-output rate, latency, and API token usage via `scripts/evaluate_grading.py`.
