"""Application-facing wrapper around the RAG auditor.

``llm_auditor.py`` is deliberately a CLI-first module: it resolves paths,
builds an index and constructs the tools.  The web service needs the same
objects kept alive across requests, with clear status reporting and a lock so
two browser tabs cannot hammer the embedder at the same time.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# The repository keeps model weights in .hf-cache so the demo works offline.
# Set this before sentence-transformers is imported.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))

from llm_auditor import (  # noqa: E402
    DEMO_QUESTIONS,
    Auditor,
    AuditorTools,
    load_index,
)
from augle.coco_utils import load_json  # noqa: E402


class AuditorService:
    """Load the persisted index once and answer questions on demand."""

    def __init__(
        self,
        index_dir: str | Path = ROOT / "artifacts" / "auditor_index",
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        top_k: int = 6,
    ) -> None:
        self.index_dir = Path(index_dir)
        self._lock = threading.Lock()
        self.available = False
        self.error: str | None = None
        self.provider = provider or os.getenv("AUGLE_AUDITOR_PROVIDER", "offline")
        self.model = model or os.getenv("AUGLE_LLM_MODEL")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.top_k = int(top_k)
        self.auditor: Auditor | None = None
        self.documents = 0
        self.embedder_name = "unknown"

        try:
            self._load()
        except Exception as exc:  # keep the detector app usable if RAG fails
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False

    def _load(self) -> None:
        if not (self.index_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"Auditor index not found at {self.index_dir}. "
                "Run `python llm_auditor.py build` first."
            )
        store, embedder = load_index(self.index_dir, embedder_name="auto")
        meta = store.meta
        annotations_path = Path(meta["annotations"])
        if not annotations_path.is_absolute():
            annotations_path = ROOT / annotations_path
        annotations = load_json(annotations_path)

        metrics: list[dict[str, Any]] = []
        metrics_path = meta.get("metrics")
        if metrics_path:
            resolved = Path(metrics_path)
            if not resolved.is_absolute():
                resolved = ROOT / resolved
            if resolved.exists():
                with resolved.open("r", encoding="utf-8") as handle:
                    metrics = [json.loads(line) for line in handle if line.strip()]

        summary = None
        summary_path = meta.get("summary")
        if summary_path:
            resolved = Path(summary_path)
            if not resolved.is_absolute():
                resolved = ROOT / resolved
            if resolved.exists():
                summary = load_json(resolved)

        validation_path = annotations_path.parent / "validation_report.json"
        validation = load_json(validation_path) if validation_path.exists() else None

        tools = AuditorTools(annotations, metrics, summary, validation)
        self.auditor = Auditor(
            store,
            embedder,
            tools,
            provider=self.provider,
            model=self.model,
            base_url=self.base_url,
            top_k=self.top_k,
        )
        self.documents = len(store.documents)
        self.embedder_name = str(meta.get("embedder", "unknown"))
        self.provider = self.auditor.provider
        self.model = self.auditor.model
        self.available = True

    def status(self) -> dict[str, Any]:
        try:
            index_display = str(self.index_dir.resolve().relative_to(ROOT))
        except ValueError:
            index_display = str(self.index_dir)
        return {
            "available": self.available,
            "provider": self.provider,
            "model": self.model,
            "documents": self.documents,
            "embedder": self.embedder_name,
            "index": index_display,
            "error": self.error,
        }

    def examples(self) -> list[str]:
        return list(DEMO_QUESTIONS)

    def ask(self, question: str) -> dict[str, Any]:
        if not self.available or self.auditor is None:
            raise RuntimeError(self.error or "Auditor is not available")
        with self._lock:
            answer = self.auditor.ask(question)
        payload = answer.to_dict()
        payload["documents"] = self.documents
        return payload
