"""In-process background job manager for local admin operations."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERROR_LOG_PATH = ROOT / ".local-data" / "error_log.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_error_log(
    source: str,
    message: str,
    *,
    details: dict | None = None,
    path: str | Path | None = None,
) -> dict:
    target = Path(path) if path else ERROR_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": _utc_now(),
        "source": source,
        "message": str(message)[:1000],
        "details": details or {},
    }
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_error_log(
    limit: int = 100, path: str | Path | None = None
) -> list[dict]:
    target = Path(path) if path else ERROR_LOG_PATH
    if not target.is_file():
        return []
    entries: list[dict] = []
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            entries.append(item)
    return entries[-limit:]


class JobManager:
    """Run long local operations in daemon threads and expose their status."""

    def __init__(self, max_output_lines: int = 400):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._max_output_lines = max_output_lines

    def _append_output(self, job: dict, line: str) -> None:
        text = str(line).rstrip("\r\n")
        if not text:
            return
        with self._lock:
            output = job["output"]
            output.append(text)
            if len(output) > self._max_output_lines:
                del output[: len(output) - self._max_output_lines]

    def start(self, name: str, func, *, description: str = "") -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "name": name,
            "description": description,
            "status": "queued",
            "created_at": _utc_now(),
            "started_at": "",
            "finished_at": "",
            "output": [],
            "error": "",
            "result": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def worker() -> None:
            with self._lock:
                job["status"] = "running"
                job["started_at"] = _utc_now()

            def log(line: str) -> None:
                self._append_output(job, line)

            try:
                result = func(log)
            except Exception as exc:  # noqa: BLE001 - job boundary must capture errors
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = str(exc)
                    job["finished_at"] = _utc_now()
                self._append_output(job, f"Ошибка: {exc}")
            else:
                with self._lock:
                    job["status"] = "succeeded"
                    job["result"] = result
                    job["finished_at"] = _utc_now()

        thread = threading.Thread(target=worker, name=f"job-{job_id}", daemon=True)
        thread.start()
        return self.get(job_id)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {**job, "output": list(job["output"])}

    def list(self, limit: int = 30) -> list[dict]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(),
                key=lambda item: item.get("created_at", ""),
                reverse=True,
            )[:limit]
            return [
                {
                    **job,
                    "output": list(job["output"][-20:]),
                }
                for job in jobs
            ]


def subprocess_job(command: list[str], *, cwd: str | Path | None = None):
    """Build a JobManager callable that streams a local subprocess output."""

    def run(log) -> dict:
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUTF8", "1")
        process = subprocess.Popen(
            command,
            cwd=str(cwd or ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log(line)
            returncode = process.wait()
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if returncode != 0:
            raise RuntimeError(f"Команда завершилась с кодом {returncode}.")
        return {"returncode": returncode}

    return run
