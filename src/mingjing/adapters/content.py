"""纯文本与 Markdown 文件输入适配器（为后续格式扩展预留统一入口）。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from mingjing.schemas import AuditRequest


def _generate_request_id() -> str:
    date_part = datetime.now().strftime("%Y%m%d")
    return f"req_{date_part}_{uuid4().hex[:8]}"


class ContentAdapter:
    """将粘贴文本或本地 txt/md 文件转换为统一的 AuditRequest。"""

    def load_text(
        self,
        text: str,
        request_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> AuditRequest:
        return AuditRequest(
            request_id=request_id or _generate_request_id(),
            text=text,
            source="text",
            meta=dict(meta or {}),
        )

    def load_file(
        self,
        path: str | Path,
        request_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> AuditRequest:
        file_path = Path(path)
        content = file_path.read_text(encoding="utf-8")
        merged_meta = dict(meta or {})
        merged_meta.setdefault("file_path", str(file_path))
        merged_meta.setdefault("file_name", file_path.name)
        return AuditRequest(
            request_id=request_id or _generate_request_id(),
            text=content,
            source="file",
            meta=merged_meta,
        )
