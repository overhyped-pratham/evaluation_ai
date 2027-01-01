"""Optional Kaggle CLI batch auto-trigger adapter.

Uses the OFFICIAL `kaggle` CLI (subprocess with argument list, never shell=True)
to push an OCR batch dataset, trigger the notebook kernel, poll completion,
download `ocr_results.json`, and import it idempotently into EvalAI.

Caveats:
- Asynchronous batch job (typical cold-start + inference takes 1–5+ minutes).
- Requires `kaggle` package installed and valid KAGGLE_USERNAME + KAGGLE_KEY
  (or ~/.kaggle/kaggle.json), plus KAGGLE_DATASET_REF and KAGGLE_KERNEL_REF.
- Never silently pretends to succeed if credentials/CLI are missing.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from app.db.models import OcrJob
from app.services.ocr_service import import_kaggle_ocr_results


class KaggleRunnerError(RuntimeError):
    """Raised when Kaggle CLI auto-triggering is unconfigured or fails."""


@dataclass
class KaggleConfig:
    dataset_ref: str  # e.g. "myuser/evalai-ocr-batch"
    kernel_ref: str   # e.g. "myuser/evalai-trocr-batch"
    poll_interval_seconds: int = 20
    timeout_seconds: int = 900

    @classmethod
    def from_env(cls) -> "KaggleConfig":
        from app.core.config import get_settings

        settings = get_settings()
        dataset_ref = (os.getenv("KAGGLE_DATASET_REF") or settings.kaggle_dataset_ref or "").strip()
        kernel_ref = (os.getenv("KAGGLE_KERNEL_REF") or settings.kaggle_kernel_ref or "").strip()
        if not dataset_ref or not kernel_ref:
            raise KaggleRunnerError(
                "Set KAGGLE_DATASET_REF and KAGGLE_KERNEL_REF in .env to enable "
                "automatic Kaggle notebook triggering."
            )
        return cls(
            dataset_ref=dataset_ref,
            kernel_ref=kernel_ref,
            poll_interval_seconds=int(
                os.getenv("KAGGLE_POLL_INTERVAL_SECONDS") or settings.kaggle_poll_interval_seconds
            ),
            timeout_seconds=int(
                os.getenv("KAGGLE_TIMEOUT_SECONDS") or settings.kaggle_timeout_seconds
            ),
        )


def _run_kaggle_cli(args: list[str], cwd: Path | None = None) -> str:
    if shutil.which("kaggle") is None:
        raise KaggleRunnerError(
            "The official `kaggle` CLI is not installed. Run `pip install kaggle` "
            "and place your API token at ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME/KAGGLE_KEY)."
        )
    from app.core.config import get_settings

    env = os.environ.copy()
    token = (os.getenv("KAGGLE_API_TOKEN") or get_settings().kaggle_api_token or "").strip()
    if token:
        env["KAGGLE_API_TOKEN"] = token
    proc = subprocess.run(
        ["kaggle", *args],
        cwd=str(cwd) if cwd else None,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        raise KaggleRunnerError(
            f"Kaggle CLI failed ({' '.join(args)}): {(proc.stderr or proc.stdout).strip()[:400]}"
        )
    out = (proc.stdout or "").strip()
    lowered = out.lower()
    if any(
        marker in lowered
        for marker in (
            "dataset creation error:",
            "dataset version creation error:",
            "upload unsuccessful:",
            "kernel push error",
        )
    ):
        raise KaggleRunnerError(f"Kaggle CLI reported failure ({' '.join(args)}): {out[:400]}")
    return out


def _dataset_exists(dataset_ref: str) -> bool:
    slug = dataset_ref.split("/")[-1]
    try:
        out = _run_kaggle_cli(["datasets", "list", "--mine", "--search", slug])
    except KaggleRunnerError:
        return False
    return any(line.strip().split()[0] == dataset_ref for line in out.splitlines() if line.strip())


def run_kaggle_ocr_job_end_to_end(
    db: Session,
    job_id: str,
    notebook_path: Path,
    config: KaggleConfig | None = None,
) -> dict:
    """Push OCR batch ZIP to Kaggle Dataset, trigger notebook, wait, download & import results."""
    cfg = config or KaggleConfig.from_env()
    job = db.get(OcrJob, job_id)
    if job is None or not job.package_path or not Path(job.package_path).exists():
        raise KaggleRunnerError(f"OCR job '{job_id}' package not found.")

    tmp_root = Path(tempfile.mkdtemp(prefix=f"kaggle_{job_id}_"))
    dataset_dir = tmp_root / "dataset"
    kernel_dir = tmp_root / "kernel"
    output_dir = tmp_root / "output"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Extract batch ZIP into dataset staging folder
        with zipfile.ZipFile(job.package_path, "r") as zf:
            zf.extractall(dataset_dir)

        dataset_meta = {
            "title": cfg.dataset_ref.split("/")[-1],
            "id": cfg.dataset_ref,
            "licenses": [{"name": "other"}],
        }
        (dataset_dir / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

        # Update existing private dataset or create it if missing
        job.status = "uploading"
        job.error_message = None
        db.commit()
        if _dataset_exists(cfg.dataset_ref):
            _run_kaggle_cli(
                ["datasets", "version", "-p", str(dataset_dir), "-m", f"OCR job {job_id}", "--dir-mode", "zip"]
            )
        else:
            _run_kaggle_cli(["datasets", "create", "-p", str(dataset_dir), "--dir-mode", "zip"])

        # Wait briefly for Kaggle to finish indexing the uploaded dataset before pushing kernel
        ds_deadline = time.monotonic() + 30
        while time.monotonic() < ds_deadline:
            try:
                ds_status = _run_kaggle_cli(["datasets", "status", cfg.dataset_ref]).lower()
                if "ready" in ds_status:
                    break
            except KaggleRunnerError as exc:
                if "403" in str(exc) or "forbidden" in str(exc).lower():
                    time.sleep(5)
                    break
            time.sleep(3)

        # 2. Push kernel metadata + notebook to trigger a GPU run
        shutil.copy2(notebook_path, kernel_dir / notebook_path.name)
        kernel_meta = {
            "id": cfg.kernel_ref,
            "title": cfg.kernel_ref.split("/")[-1],
            "code_file": notebook_path.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [cfg.dataset_ref],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kernel_dir / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")
        _run_kaggle_cli(["kernels", "push", "-p", str(kernel_dir)])
        job.status = "queued"
        db.commit()

        # 3. Poll kernel status until complete/error/timeout
        deadline = time.monotonic() + cfg.timeout_seconds
        last_status = "unknown"
        while time.monotonic() < deadline:
            out = _run_kaggle_cli(["kernels", "status", cfg.kernel_ref])
            last_status = out.lower()
            if "complete" in last_status:
                break
            if "running" in last_status and job.status != "running":
                job.status = "running"
                db.commit()
            elif "queued" in last_status and job.status != "queued":
                job.status = "queued"
                db.commit()
            if "error" in last_status or "cancel" in last_status:
                job.status = "failed"
                job.error_message = out
                db.commit()
                raise KaggleRunnerError(f"Kaggle kernel ended unsuccessfully: {out}")
            time.sleep(cfg.poll_interval_seconds)
        else:
            job.status = "failed"
            job.error_message = f"Timed out waiting for Kaggle kernel ({cfg.timeout_seconds}s). Last status: {last_status}"
            db.commit()
            raise KaggleRunnerError(job.error_message)

        # 4. Download outputs and import ocr_results.json idempotently
        job.status = "processing_result"
        db.commit()
        _run_kaggle_cli(["kernels", "output", cfg.kernel_ref, "-p", str(output_dir)])
        result_path = output_dir / "ocr_results.json"
        if not result_path.exists():
            result_path = next(output_dir.rglob("ocr_results.json"), result_path)
        if not result_path.exists():
            raise KaggleRunnerError("Kaggle kernel finished but did not produce ocr_results.json.")

        return import_kaggle_ocr_results(db, job_id=job.id, raw_json_bytes=result_path.read_bytes())
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
