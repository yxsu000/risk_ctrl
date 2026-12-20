#!/usr/bin/env python3
"""明镜 / Mingjing P1 取数探针脚本（仅使用 Python 标准库 + httpx）。

功能：
1. probe-endpoints: 实测 D1-D5 公开监管渠道检索/栏目入口的 HTTP 可达性、
   反爬信号（403/412/521/验证码/JS 挑战/空壳 SPA）与可提取链接数。
2. fetch-docs: 抓取指定清单中的官方文书 URL，原始字节落盘至
   data/corpus/_raw_html/probe/（已被 .gitignore 排除），并分类：
   - 文档格式：html / pdf_text / pdf_scanned / docx / doc / other
   - 原文丰富度：level_a_verbatim / level_b_specific_fact / level_c_qualitative_only
   记录追加至 data/corpus/penalty_docs/probe_log.jsonl。
3. extract-text: 将已落盘的原始 HTML/DOCX 转为纯文本便于人工核验与原文子串校验。
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
import zlib
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "corpus" / "_raw_html" / "probe"
LOG_PATH = ROOT / "data" / "corpus" / "penalty_docs" / "probe_log.jsonl"
ENDPOINT_LOG_PATH = ROOT / "data" / "corpus" / "penalty_docs" / "probe_endpoints.jsonl"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

PROBE_ENDPOINTS: list[dict[str, str]] = [
    {
        "channel": "D1",
        "name": "CSRC 站内检索（私募基金 承诺收益）",
        "url": (
            "https://www.csrc.gov.cn/guestweb4/s?column=%E5%85%A8%E9%83%A8"
            "&searchWord=%E7%A7%81%E5%8B%9F%E5%9F%BA%E9%87%91+%E6%89%BF%E8%AF%BA%E6%94%B6%E7%9B%8A"
            "&siteCode=bm56000001"
        ),
    },
    {
        "channel": "D1",
        "name": "CSRC 站内检索（宣传推介）",
        "url": (
            "https://www.csrc.gov.cn/guestweb4/s?column=%E5%85%A8%E9%83%A8"
            "&searchWord=%E5%AE%A3%E4%BC%A0%E6%8E%A8%E4%BB%8B"
            "&siteCode=bm56000001"
        ),
    },
    {
        "channel": "D1",
        "name": "CSRC 站内检索（保本）",
        "url": (
            "https://www.csrc.gov.cn/guestweb4/s?column=%E5%85%A8%E9%83%A8"
            "&searchWord=%E4%BF%9D%E6%9C%AC"
            "&siteCode=bm56000001"
        ),
    },
    {
        "channel": "D2",
        "name": "CSRC 站内检索（行政复议决定书 宣传推介）",
        "url": (
            "https://www.csrc.gov.cn/guestweb4/s?column=%E5%85%A8%E9%83%A8"
            "&searchWord=%E8%A1%8C%E6%94%BF%E5%A4%8D%E8%AE%AE%E5%86%B3%E5%AE%9A%E4%B9%A6+%E5%AE%A3%E4%BC%A0%E6%8E%A8%E4%BB%8B"
            "&siteCode=bm56000001"
        ),
    },
    {
        "channel": "D2",
        "name": "CSRC 站内检索（预期年化）",
        "url": (
            "https://www.csrc.gov.cn/guestweb4/s?column=%E5%85%A8%E9%83%A8"
            "&searchWord=%E9%A2%84%E6%9C%9F%E5%B9%B4%E5%8C%96"
            "&siteCode=bm56000001"
        ),
    },
    {
        "channel": "D1",
        "name": "CSRC 官网首页",
        "url": "https://www.csrc.gov.cn/",
    },
    {
        "channel": "D1",
        "name": "CSRC 行政处罚栏目（参考 c101971）",
        "url": "https://www.csrc.gov.cn/csrc/c101971/zfxxgk_zdgk.shtml",
    },
    {
        "channel": "D3",
        "name": "山东证监局首页",
        "url": "https://www.csrc.gov.cn/shandong/",
    },
    {
        "channel": "D3",
        "name": "深圳证监局首页",
        "url": "https://www.csrc.gov.cn/shenzhen/",
    },
    {
        "channel": "D3",
        "name": "北京证监局首页",
        "url": "https://www.csrc.gov.cn/beijing/",
    },
    {
        "channel": "D3",
        "name": "上海证监局首页",
        "url": "https://www.csrc.gov.cn/shanghai/",
    },
    {
        "channel": "D4",
        "name": "中基协官网首页",
        "url": "https://www.amac.org.cn/",
    },
    {
        "channel": "D4",
        "name": "中基协纪律处分栏目（旧版/常见路径探测）",
        "url": "https://www.amac.org.cn/businessservices_2025/ywfw_jjf/",
    },
    {
        "channel": "D5",
        "name": "市场监管总局首页",
        "url": "https://www.samr.gov.cn/",
    },
    {
        "channel": "D5",
        "name": "市场监管总局新闻发布栏目",
        "url": "https://www.samr.gov.cn/xw/zj/",
    },
]

# 仅作格式检测与关键词分类正则
DOC_NO_PATTERNS = [
    r"中国证监会行政处罚决定书[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"行政处罚决定书[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"行政复议决定书[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"中基协处分[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"中基协复核[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"[\u4e00-\u9fa5]{1,10}市监处罚[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"[\u4e00-\u9fa5]{1,10}监处罚[〔\[（(]\s*\d{4}\s*[〕\]）)]\s*\d+\s*号",
    r"[〔\[]\s*20\d{2}\s*[〕\]]\s*\d+\s*号",
]

MARKETING_TERMS = [
    "保本", "保收益", "无风险", "零风险", "稳赚", "本金无忧", "本金不受损失",
    "预期年化", "预期收益", "目标收益", "基准收益", "业绩比较基准", "年预期复合收益",
    "固定收益", "最低收益", "保底", "刚性兑付", "最高级", "最佳", "国家级", "第一",
    "唯一", "顶级", "首选", "绝对化", "高收益", "夸大", "片面", "误导", "虚假宣传",
    "大字", "小字", "免责", "涨停", "翻倍", "推荐", "收益有保障", "稳健", "保值增值",
]


class TextAndLinkParser(HTMLParser):
    """使用标准库抽取 HTML 可见正文、标题与超链接。"""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4",
        "h5", "h6", "section", "article", "header", "footer", "blockquote",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []
        self._cur_href: str | None = None
        self._cur_link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        if t in self.BLOCK_TAGS:
            self.text_parts.append("\n")
        if t == "a":
            attr_map = dict(attrs)
            href = attr_map.get("href")
            if href:
                self._cur_href = href.strip()
                self._cur_link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        if t in self.BLOCK_TAGS:
            self.text_parts.append("\n")
        if t == "a" and self._cur_href is not None:
            txt = " ".join("".join(self._cur_link_text).split())
            self.links.append((self._cur_href, txt))
            self._cur_href = None
            self._cur_link_text = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)
        if self._cur_href is not None:
            self._cur_link_text.append(data)

    def get_title(self) -> str:
        return " ".join("".join(self.title_parts).split())

    def get_text(self) -> str:
        raw = "".join(self.text_parts)
        raw = html.unescape(raw)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def detect_encoding(content: bytes, content_type: str) -> str:
    m = re.search(r"charset=([\w\-]+)", content_type, re.I)
    if m:
        return m.group(1)
    head = content[:2048].decode("ascii", errors="ignore")
    m2 = re.search(r'charset=["\']?([\w\-]+)', head, re.I)
    if m2:
        return m2.group(1)
    return "utf-8"


def decode_bytes(content: bytes, content_type: str) -> str:
    enc = detect_encoding(content, content_type).lower()
    if enc in {"gb2312", "gbk"}:
        enc = "gb18030"
    try:
        return content.decode(enc, errors="replace")
    except LookupError:
        return content.decode("utf-8", errors="replace")


def detect_anti_scraping(status_code: int, text: str, content_type: str) -> list[str]:
    signals: list[str] = []
    if status_code in {403, 412, 418, 429, 451, 503, 521}:
        signals.append(f"http_{status_code}")
    elif status_code >= 400:
        signals.append(f"http_{status_code}")

    if "html" not in content_type.lower() and not text.lstrip().startswith("<"):
        return signals

    lower = text.lower()
    checks = [
        ("js_cookie_waf", ["_jsl_clearance", "__jsl_clearance", "document.cookie=", "challenge-platform", "ray id"]),
        ("captcha", ["验证码", "滑动验证", "geetest", "captcha", "人机验证", "安全验证"]),
        ("waf_block", ["access denied", "blocked by", "请求被拦截", "访问被拒绝", "safedog", "waf"]),
        ("ruishu_or_obfuscated_js", ["$_ts", "window['$_ts']", "content=\"2;url="]),
    ]
    for label, keywords in checks:
        if any(k in lower for k in keywords):
            # 区分页面底部常规搜索/登录验证码提示与真正拦截页
            if label == "captcha" and len(text) > 15000 and status_code == 200:
                continue
            signals.append(label)

    # 检测空壳 SPA 或 JS 重定向
    parser = TextAndLinkParser()
    parser.feed(text)
    visible = parser.get_text()
    if status_code in {200, 412, 521} and len(visible) < 200 and "<script" in lower:
        signals.append("empty_js_shell")
    return signals


def safe_filename(url: str, ext: str) -> str:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    parsed = urllib.parse.urlparse(url)
    host = re.sub(r"[^a-zA-Z0-9._-]", "_", parsed.netloc)
    return f"{host}_{digest}{ext}"


def inspect_pdf_bytes(data: bytes) -> dict[str, Any]:
    """仅用标准库粗判 PDF 是否为文本型或扫描件（不装 pdfplumber/OCR）。"""
    font_count = len(re.findall(rb"/Type\s*/Font\b", data))
    tounicode_count = len(re.findall(rb"/ToUnicode\b", data))
    image_count = len(re.findall(rb"/Subtype\s*/Image\b", data))
    page_count = len(re.findall(rb"/Type\s*/Page\b(?!s)", data))

    bt_hits = 0
    tj_hits = 0
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        raw_stream = m.group(1)
        try:
            decomp = zlib.decompress(raw_stream)
        except Exception:
            decomp = raw_stream
        if b"BT" in decomp and b"ET" in decomp:
            bt_hits += decomp.count(b"BT")
            tj_hits += len(re.findall(rb"\b(Tj|TJ)\b", decomp))

    if font_count > 0 and (tj_hits >= 5 or tounicode_count > 0):
        pdf_kind = "pdf_text"
    elif image_count > 0 and font_count == 0 and tj_hits < 5:
        pdf_kind = "pdf_scanned"
    elif image_count >= page_count and tounicode_count == 0 and tj_hits < 5:
        pdf_kind = "pdf_scanned"
    else:
        pdf_kind = "pdf_uncertain"

    return {
        "doc_format": pdf_kind,
        "pdf_stats": {
            "pages_est": page_count,
            "font_objs": font_count,
            "tounicode_objs": tounicode_count,
            "image_objs": image_count,
            "bt_hits": bt_hits,
            "tj_hits": tj_hits,
        },
    }


def extract_docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras: list[str] = []
        for p in root.findall(".//w:p", ns):
            texts = [t.text or "" for t in p.findall(".//w:t", ns)]
            line = "".join(texts).strip()
            if line:
                paras.append(line)
        return "\n".join(paras)
    except Exception as exc:
        return f"[docx_extract_error: {exc}]"


def find_doc_nos(text: str) -> list[str]:
    hits: list[str] = []
    for pat in DOC_NO_PATTERNS:
        for m in re.findall(pat, text):
            cleaned = re.sub(r"\s+", "", m)
            if cleaned not in hits:
                hits.append(cleaned)
    return hits[:5]


def classify_quote_level(text: str) -> tuple[str, list[str]]:
    """启发式初筛原文引用丰富度（报告前会逐条人工复核）。"""
    # 提取引号内且含营销相关词的片段
    quoted_spans = re.findall(r"[“「『\"]([^”」』\"]{4,180})[”」』\"]", text)
    marketing_quotes: list[str] = []
    for q in quoted_spans:
        if any(term in q for term in MARKETING_TERMS):
            marketing_quotes.append(q.strip())

    long_marketing_quotes = [q for q in marketing_quotes if len(q) >= 12]
    if long_marketing_quotes:
        return "level_a_verbatim", long_marketing_quotes[:5]
    if marketing_quotes:
        return "level_b_specific_fact", marketing_quotes[:5]

    # 检测正文是否出现具体数字收益率表述
    num_yield = re.findall(r".{0,10}(?:年化|预期|固定|最低|比较基准).{0,12}\d+(?:\.\d+)?%.{0,10}", text)
    if num_yield:
        return "level_b_specific_fact", [s.strip() for s in num_yield[:5]]

    return "level_c_qualitative_only", []


def probe_endpoints(delay: float = 1.5) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ENDPOINT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with httpx.Client(headers=DEFAULT_HEADERS, timeout=20.0, follow_redirects=True) as client:
        for idx, ep in enumerate(PROBE_ENDPOINTS):
            url = ep["url"]
            t0 = time.monotonic()
            record: dict[str, Any] = {
                "ts": datetime.now().astimezone().isoformat(),
                "channel": ep["channel"],
                "name": ep["name"],
                "url": url,
            }
            try:
                resp = client.get(url)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                ctype = resp.headers.get("content-type", "")
                raw = resp.content
                text = decode_bytes(raw, ctype)
                signals = detect_anti_scraping(resp.status_code, text, ctype)

                parser = TextAndLinkParser()
                if "html" in ctype.lower() or text.lstrip().startswith("<"):
                    parser.feed(text)
                title = parser.get_title()
                visible = parser.get_text()

                # 过滤出疑似正文或栏目链接
                doc_links = []
                for href, ltxt in parser.links:
                    full = urllib.parse.urljoin(str(resp.url), href)
                    if full.startswith(("http://", "https://")) and any(
                        k in full.lower()
                        for k in ["content", "shtml", "html", "pdf", "zfxxgk", "jlcf", "cf", "xzcf", "xzfy", "detail", "article"]
                    ):
                        doc_links.append((full, ltxt))

                out_file = RAW_DIR / safe_filename(f"ep_{idx}_{url}", ".html")
                out_file.write_bytes(raw)

                record.update(
                    {
                        "final_url": str(resp.url),
                        "status_code": resp.status_code,
                        "content_type": ctype,
                        "byte_len": len(raw),
                        "visible_char_len": len(visible),
                        "elapsed_ms": elapsed_ms,
                        "title": title[:120],
                        "anti_scraping_signals": signals,
                        "total_link_count": len(parser.links),
                        "candidate_doc_link_count": len(doc_links),
                        "sample_links": doc_links[:5],
                        "raw_file": str(out_file.relative_to(ROOT)),
                    }
                )
            except Exception as exc:
                record.update(
                    {
                        "status_code": None,
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        "error": f"{type(exc).__name__}: {exc}",
                        "anti_scraping_signals": ["network_error"],
                    }
                )

            results.append(record)
            print(
                f"[{ep['channel']}] {resp.status_code if record.get('status_code') is not None else 'ERR'} "
                f"{record.get('byte_len', 0):>7}B  {record.get('elapsed_ms', 0):>5}ms  "
                f"signals={record.get('anti_scraping_signals')}  "
                f"links={record.get('candidate_doc_link_count', 0)}  {ep['name']}"
            )
            if idx < len(PROBE_ENDPOINTS) - 1:
                time.sleep(delay)

    with ENDPOINT_LOG_PATH.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(results)} endpoint records -> {ENDPOINT_LOG_PATH.relative_to(ROOT)}")


def fetch_docs(input_file: Path, delay: float = 1.2) -> None:
    """读取 JSON 数组清单 [{channel, url, note?}] 并逐一抓取落盘与分类。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    items = json.loads(input_file.read_text(encoding="utf-8"))

    # 加载已有 URL 去重
    existing_urls: set[str] = set()
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    existing_urls.add(json.loads(line).get("url", ""))
                except json.JSONDecodeError:
                    pass

    with httpx.Client(headers=DEFAULT_HEADERS, timeout=25.0, follow_redirects=True) as client:
        with LOG_PATH.open("a", encoding="utf-8") as log_f:
            for idx, item in enumerate(items):
                url = item["url"].strip()
                channel = item["channel"].strip()
                note = item.get("note", "")
                if url in existing_urls and not item.get("force"):
                    print(f"[SKIP] {channel} already logged: {url}")
                    continue

                t0 = time.monotonic()
                rec: dict[str, Any] = {
                    "ts": datetime.now().astimezone().isoformat(),
                    "channel": channel,
                    "url": url,
                    "note": note,
                }
                try:
                    resp = client.get(url)
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    ctype = resp.headers.get("content-type", "")
                    raw = resp.content
                    final_url = str(resp.url)
                    lower_url = final_url.lower().split("?")[0]

                    rec.update(
                        {
                            "final_url": final_url,
                            "status_code": resp.status_code,
                            "content_type": ctype,
                            "byte_len": len(raw),
                            "elapsed_ms": elapsed_ms,
                        }
                    )

                    if raw.startswith(b"%PDF-") or "application/pdf" in ctype.lower() or lower_url.endswith(".pdf"):
                        out_file = RAW_DIR / safe_filename(final_url, ".pdf")
                        out_file.write_bytes(raw)
                        pdf_info = inspect_pdf_bytes(raw)
                        rec.update(pdf_info)
                        rec["anti_scraping_signals"] = [] if resp.status_code == 200 else [f"http_{resp.status_code}"]
                        rec["raw_file"] = str(out_file.relative_to(ROOT))
                        rec["title"] = note or Path(lower_url).name
                        rec["quote_level_auto"] = "unknown_pdf"
                    elif lower_url.endswith(".docx") or "wordprocessingml" in ctype.lower():
                        out_file = RAW_DIR / safe_filename(final_url, ".docx")
                        out_file.write_bytes(raw)
                        txt = extract_docx_text(out_file)
                        txt_file = out_file.with_suffix(".txt")
                        txt_file.write_text(txt, encoding="utf-8")
                        qlevel, qhits = classify_quote_level(txt)
                        rec.update(
                            {
                                "doc_format": "docx",
                                "anti_scraping_signals": [] if resp.status_code == 200 else [f"http_{resp.status_code}"],
                                "raw_file": str(out_file.relative_to(ROOT)),
                                "text_file": str(txt_file.relative_to(ROOT)),
                                "visible_char_len": len(txt),
                                "doc_nos_found": find_doc_nos(txt),
                                "quote_level_auto": qlevel,
                                "quote_hits_preview": qhits,
                            }
                        )
                    elif lower_url.endswith(".doc") or "application/msword" in ctype.lower():
                        out_file = RAW_DIR / safe_filename(final_url, ".doc")
                        out_file.write_bytes(raw)
                        rec.update(
                            {
                                "doc_format": "doc_legacy",
                                "anti_scraping_signals": [] if resp.status_code == 200 else [f"http_{resp.status_code}"],
                                "raw_file": str(out_file.relative_to(ROOT)),
                                "quote_level_auto": "unknown_doc",
                            }
                        )
                    else:
                        text_html = decode_bytes(raw, ctype)
                        signals = detect_anti_scraping(resp.status_code, text_html, ctype)
                        parser = TextAndLinkParser()
                        parser.feed(text_html)
                        title = parser.get_title()
                        visible = parser.get_text()
                        out_file = RAW_DIR / safe_filename(final_url, ".html")
                        out_file.write_bytes(raw)
                        txt_file = out_file.with_suffix(".txt")
                        txt_file.write_text(visible, encoding="utf-8")

                        attachments = []
                        for href, ltxt in parser.links:
                            full = urllib.parse.urljoin(final_url, href)
                            if re.search(r"\.(pdf|docx?|wps|xlsx?)(\?|$)", full, re.I):
                                attachments.append({"url": full, "text": ltxt})

                        qlevel, qhits = classify_quote_level(visible)
                        rec.update(
                            {
                                "doc_format": "html",
                                "title": title[:150],
                                "anti_scraping_signals": signals,
                                "raw_file": str(out_file.relative_to(ROOT)),
                                "text_file": str(txt_file.relative_to(ROOT)),
                                "visible_char_len": len(visible),
                                "attachments": attachments[:10],
                                "doc_nos_found": find_doc_nos(visible),
                                "quote_level_auto": qlevel,
                                "quote_hits_preview": qhits,
                            }
                        )
                except Exception as exc:
                    rec.update(
                        {
                            "status_code": None,
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                            "doc_format": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "anti_scraping_signals": ["network_error"],
                        }
                    )

                log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log_f.flush()
                print(
                    f"[{channel}] {rec.get('status_code')} {rec.get('doc_format'):<12} "
                    f"chars={rec.get('visible_char_len', 0):>6}  q={rec.get('quote_level_auto', '-'):<24} "
                    f"att={len(rec.get('attachments', []))}  sig={rec.get('anti_scraping_signals')}  "
                    f"doc_no={rec.get('doc_nos_found', [])[:1]}  {url}"
                )
                if idx < len(items) - 1:
                    time.sleep(delay)


def resolve_redirects(input_file: Path, output_file: Path) -> None:
    """将 search_web 返回的跳转链接解析到真实官方域名 URL。"""
    items = json.loads(input_file.read_text(encoding="utf-8"))
    resolved = []
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=15.0, follow_redirects=False) as client:
        for item in items:
            url = item["url"]
            target = url
            status = None
            try:
                cur = url
                for _ in range(5):
                    r = client.get(cur)
                    status = r.status_code
                    if r.status_code in {301, 302, 303, 307, 308} and "location" in r.headers:
                        nxt = urllib.parse.urljoin(cur, r.headers["location"])
                        cur = nxt
                        target = nxt
                    else:
                        target = str(r.url)
                        break
            except Exception as exc:
                target = f"ERROR:{type(exc).__name__}:{exc}"
            out = {**item, "resolved_url": target, "last_status": status}
            resolved.append(out)
            print(f"[{item.get('channel','?')}] {status} -> {target}")
            time.sleep(0.3)
    output_file.write_text(json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="明镜 P1 数据源取数探针")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ep = sub.add_parser("probe-endpoints", help="探测 D1-D5 列表/检索入口")
    p_ep.add_argument("--delay", type=float, default=1.2)

    p_fd = sub.add_parser("fetch-docs", help="抓取指定 URL 清单并分类")
    p_fd.add_argument("--input", type=Path, required=True)
    p_fd.add_argument("--delay", type=float, default=1.0)

    p_rr = sub.add_parser("resolve-redirects", help="解析重定向 URL")
    p_rr.add_argument("--input", type=Path, required=True)
    p_rr.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "probe-endpoints":
        probe_endpoints(delay=args.delay)
    elif args.cmd == "fetch-docs":
        fetch_docs(args.input, delay=args.delay)
    elif args.cmd == "resolve-redirects":
        resolve_redirects(args.input, args.output)


if __name__ == "__main__":
    main()
