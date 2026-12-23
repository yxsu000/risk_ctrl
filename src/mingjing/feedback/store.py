"""HITL 人工纠偏记录持久化存储（对齐设计文档 §8.3）。"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mingjing.config import resolve_project_path
from mingjing.schemas import FeedbackRecord


class FeedbackStore:
    """将合规专员的确认违规 / 误报 / 漏报反馈追加落盘至 JSONL 并支持聚合导出。"""

    def __init__(self, path: str | Path = "data/feedback/feedback.jsonl") -> None:
        self.path = resolve_project_path(path)

    def load_all(self) -> list[FeedbackRecord]:
        if not self.path.exists():
            return []
        records: list[FeedbackRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                records.append(FeedbackRecord.model_validate(json.loads(line)))
        return records

    def _next_id(self, existing_count: int) -> str:
        return f"FB-{existing_count + 1:04d}"

    def append(self, record: FeedbackRecord) -> FeedbackRecord:
        existing = self.load_all()
        fid = record.feedback_id.strip() or self._next_id(len(existing))
        ts = record.ts.strip() or datetime.now(timezone.utc).isoformat()
        stored = record.model_copy(update={"feedback_id": fid, "ts": ts})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(stored.model_dump(), ensure_ascii=False) + "\n")
        return stored

    def aggregate_by_category(self) -> dict[str, dict[str, int]]:
        buckets: dict[str, Counter[str]] = {}
        for rec in self.load_all():
            cat = rec.system_category or "UNKNOWN"
            counter = buckets.setdefault(cat, Counter())
            counter[rec.human_action] += 1
            counter["total"] += 1
        return {
            cat: {
                "confirm_violation": c["confirm_violation"],
                "false_positive": c["false_positive"],
                "false_negative": c["false_negative"],
                "total": c["total"],
            }
            for cat, c in sorted(buckets.items())
        }

    def export_jsonl(self) -> str:
        records = self.load_all()
        return "\n".join(
            json.dumps(r.model_dump(), ensure_ascii=False) for r in records
        )

    def to_summary_rows(self) -> list[dict[str, Any]]:
        return [r.model_dump() for r in self.load_all()]
