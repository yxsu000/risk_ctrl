#!/usr/bin/env python3
"""明镜 / Mingjing P1 升级版纯 HTML 定向补采脚本（标准库 + httpx）。

用途：
- 按清单抓取 D2 行政复议 / D3 行政处罚 / D5 官方违法广告通报 / D6 合规产品页及指南示例。
- 原始 HTML 与提取的纯文本按 --kind 存入：
    - mvp:       data/corpus/_raw_html/mvp/      （已被 .gitignore 排除）
    - compliant: data/corpus/_raw_html/compliant/（已被 .gitignore 排除）
- 元数据追加/写入指定 JSONL，供后续人工复核、span 标注与子串防造假校验。
- 严守约束：不做 OCR/ASR、不绕过反爬/验证码、 polite delay >= 0.8s。
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW_BASE = ROOT / "data" / "corpus" / "_raw_html"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


class CleanHTMLParser(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "iframe"}
    BLOCK = {
        "p", "div", "br", "li", "tr", "td", "th",
        "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP:
            self._skip += 1
        elif self._skip == 0:
            if t == "title":
                self._in_title = True
            if t in self.BLOCK:
                self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP and self._skip > 0:
            self._skip -= 1
        elif self._skip == 0:
            if t == "title":
                self._in_title = False
            if t in self.BLOCK:
                self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            if self._in_title:
                self.title_parts.append(data)
            self.text_parts.append(data)

    def get_title(self) -> str:
        return " ".join("".join(self.title_parts).split())

    def get_text(self) -> str:
        raw = html.unescape("".join(self.text_parts))
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def decode_body(content: bytes, content_type: str) -> str:
    m = re.search(r"charset=([\w\-]+)", content_type, re.I)
    enc = m.group(1).lower() if m else ""
    if not enc:
        m2 = re.search(rb'charset=["\']?([\w\-]+)', content[:2048], re.I)
        enc = m2.group(1).decode("ascii", errors="ignore").lower() if m2 else "utf-8"
    if enc in {"gb2312", "gbk"}:
        enc = "gb18030"
    try:
        return content.decode(enc, errors="replace")
    except LookupError:
        return content.decode("utf-8", errors="replace")


def safe_stem(url: str) -> str:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    host = re.sub(r"[^a-zA-Z0-9._-]", "_", urlparse(url).netloc)
    return f"{host}_{digest}"


def main() -> None:
    parser = argparse.ArgumentParser(description="明镜 P1 纯 HTML 定向补采")
    parser.add_argument("--input", type=Path, required=True, help="JSON 清单 [{channel, url, note?}]")
    parser.add_argument("--output", type=Path, required=True, help="元数据输出 JSONL")
    parser.add_argument("--kind", choices=("mvp", "compliant"), default="mvp")
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()

    if args.delay < 0.8:
        args.delay = 0.8

    out_dir = RAW_BASE / args.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = json.loads(args.input.read_text(encoding="utf-8"))
    existing: set[str] = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    existing.add(json.loads(line).get("url", ""))
                except json.JSONDecodeError:
                    pass

    with httpx.Client(headers=HEADERS, timeout=25.0, follow_redirects=True) as client:
        with args.output.open("a", encoding="utf-8") as fout:
            for idx, item in enumerate(items):
                url = item["url"].strip()
                channel = item.get("channel", "UNKNOWN").strip()
                note = item.get("note", "")
                if url in existing and not item.get("force"):
                    print(f"[SKIP] {channel} {url}")
                    continue

                rec: dict[str, Any] = {
                    "ts": datetime.now().astimezone().isoformat(),
                    "channel": channel,
                    "url": url,
                    "note": note,
                }
                try:
                    resp = client.get(url)
                    ctype = resp.headers.get("content-type", "")
                    final_url = str(resp.url)
                    rec["status_code"] = resp.status_code
                    rec["final_url"] = final_url
                    rec["content_type"] = ctype
                    rec["byte_len"] = len(resp.content)

                    if resp.content.startswith(b"%PDF-") or "application/pdf" in ctype.lower():
                        rec["doc_format"] = "pdf_skipped"
                        rec["error"] = "pure HTML pipeline skips PDF"
                    else:
                        html_text = decode_body(resp.content, ctype)
                        hp = CleanHTMLParser()
                        hp.feed(html_text)
                        title = hp.get_title()
                        text = hp.get_text()
                        stem = safe_stem(final_url)
                        raw_html_p = out_dir / f"{stem}.html"
                        raw_txt_p = out_dir / f"{stem}.txt"
                        raw_html_p.write_bytes(resp.content)
                        raw_txt_p.write_text(text, encoding="utf-8")
                        rec.update(
                            {
                                "doc_format": "html",
                                "title": title[:160],
                                "char_len": len(text),
                                "raw_html_file": str(raw_html_p.relative_to(ROOT)),
                                "raw_text_file": str(raw_txt_p.relative_to(ROOT)),
                                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                            }
                        )
                except Exception as exc:
                    rec.update(
                        {
                            "status_code": None,
                            "doc_format": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    f"[{channel}] {rec.get('status_code')} {rec.get('doc_format'):<11} "
                    f"chars={rec.get('char_len', 0):>6}  {url}"
                )
                if idx < len(items) - 1:
                    time.sleep(args.delay)


if __name__ == "__main__":
    main()
