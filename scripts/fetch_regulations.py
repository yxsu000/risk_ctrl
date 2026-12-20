#!/usr/bin/env python3
"""明镜 / Mingjing 官方法规原文抓取与存档脚本（仅使用标准库 + httpx）。

仅抓取官方来源域名（gov.cn / pbc.gov.cn / safe.gov.cn / csrc.gov.cn /
samr.gov.cn / amac.org.cn / npc.gov.cn），抽取纯文本落盘至
data/regulations/raw/<reg_id>_<slug>.txt，并输出 manifest.json。
"""

from __future__ import annotations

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
OUT_DIR = ROOT / "data" / "regulations" / "raw"
MANIFEST_PATH = OUT_DIR / "manifest.json"

ALLOWED_SUFFIXES = (
    ".gov.cn",
    ".amac.org.cn",
    ".cfachina.org",
    ".china.com.cn",
    ".cifst.org.cn",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

REGULATIONS: list[dict[str, str]] = [
    {
        "reg_id": "R1",
        "slug": "adlaw_2021",
        "title": "中华人民共和国广告法",
        "source_no": "主席令第22号（2021年修正）",
        "url": "https://scjgj.sh.gov.cn/903/20250924/7e43b9954ca24b349488e5b464e83ac8.html",
        "must_contain": "国家级",
    },
    {
        "reg_id": "R2",
        "slug": "ad_absolute_guide_2023",
        "title": "广告绝对化用语执法指南",
        "source_no": "市场监管总局公告2023年第6号",
        "url": "http://zw.china.com.cn/2023-03/21/content_85180789.html",
        "fallback_url": "https://www.cifst.org.cn/a/news/fagui/20230328/2718.html",
        "must_contain": "服务态度或者经营理念",
    },
    {
        "reg_id": "R3",
        "slug": "yf_2019_316",
        "title": "关于进一步规范金融营销宣传行为的通知",
        "source_no": "银发〔2019〕316号",
        "url": "http://www.pbc.gov.cn/zhengwugongkai/4081330/4406346/4693545/4708520/index.html",
        "fallback_url": "http://m.safe.gov.cn/hunan/2020/0108/1264.html",
        "must_contain": "不得以欺诈或引人误解的方式",
    },
    {
        "reg_id": "R4",
        "slug": "private_fund_ordinance_762",
        "title": "私募投资基金监督管理条例",
        "source_no": "国务院令第762号",
        "url": "https://www.mee.gov.cn/zcwj/gwywj/202307/t20230710_1035724.shtml",
        "must_contain": "承诺投资本金不受损失",
    },
    {
        "reg_id": "R5",
        "slug": "private_fund_reg_2020_71",
        "title": "关于加强私募投资基金监管的若干规定",
        "source_no": "证监会公告〔2020〕71号",
        "url": "http://www.cfachina.org/governmentrules/departmentregulations/202101/t20210121_15077.html",
        "must_contain": "安全、保本、零风险",
    },
    {
        "reg_id": "R6a",
        "slug": "private_fund_temp_105",
        "title": "私募投资基金监督管理暂行办法",
        "source_no": "证监会令第105号",
        "url": "https://www.csrc.gov.cn/csrc/c106256/c1653981/content.shtml",
        "must_contain": "不得向投资者承诺投资本金不受损失",
    },
    {
        "reg_id": "R6b",
        "slug": "amac_raise_2016",
        "title": "私募投资基金募集行为管理办法",
        "source_no": "中基协发〔2016〕7号",
        "url": "https://www.amac.org.cn/fwdt/wyb/jgdjhcpbeian/zcglcpba/xgzc/201912/t20191222_19878.html",
        "must_contain": "欲购从速",
    },
    {
        "reg_id": "R8",
        "slug": "internet_ad_2023_72",
        "title": "互联网广告管理办法",
        "source_no": "市场监管总局令第72号",
        "url": "https://www.moj.gov.cn/pub/sfbgw/flfggz/flfggzbmgz/202306/t20230620_481045.html",
        "must_contain": "应当具有可识别性",
    },
]


class CleanHTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "iframe"}
    BLOCK = {
        "p", "div", "br", "li", "tr", "td", "th",
        "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP:
            self._skip += 1
        elif self._skip == 0 and t in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP and self._skip > 0:
            self._skip -= 1
        elif self._skip == 0 and t in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            self.parts.append(data)

    def get_text(self) -> str:
        raw = html.unescape("".join(self.parts))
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


def fetch_one(client: httpx.Client, url: str) -> tuple[int, str, str, str]:
    host = urlparse(url).netloc.lower()
    if not any(host.endswith(suf) for suf in ALLOWED_SUFFIXES):
        raise ValueError(f"Disallowed non-official host: {host}")
    resp = client.get(url)
    ctype = resp.headers.get("content-type", "")
    html_text = decode_body(resp.content, ctype)
    parser = CleanHTMLText()
    parser.feed(html_text)
    return resp.status_code, str(resp.url), parser.get_text(), ctype


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    manifest: list[dict[str, Any]] = []

    with httpx.Client(headers=HEADERS, timeout=25.0, follow_redirects=True) as client:
        for reg in REGULATIONS:
            urls = [reg["url"]]
            if reg.get("fallback_url"):
                urls.append(reg["fallback_url"])

            saved = False
            for u in urls:
                try:
                    code, final_url, text, ctype = fetch_one(client, u)
                    has_kw = reg["must_contain"] in re.sub(r"\s+", "", text)
                    print(
                        f"[{reg['reg_id']}] {code} chars={len(text):>6} "
                        f"must_contain={has_kw} url={final_url}"
                    )
                    if code == 200 and len(text) >= 500 and has_kw:
                        fname = f"{reg['reg_id']}_{reg['slug']}.txt"
                        out_p = OUT_DIR / fname
                        out_p.write_text(text, encoding="utf-8")
                        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                        manifest.append(
                            {
                                "reg_id": reg["reg_id"],
                                "title": reg["title"],
                                "source_no": reg["source_no"],
                                "official_url": final_url,
                                "fetched_at": today,
                                "raw_file": str(out_p.relative_to(ROOT)),
                                "sha256": sha,
                                "char_len": len(text),
                            }
                        )
                        saved = True
                        break
                except Exception as exc:
                    print(f"[{reg['reg_id']}] ERR {u}: {type(exc).__name__}: {exc}")
                time.sleep(0.8)

            if not saved:
                print(f"[{reg['reg_id']}] FAILED — needs alternate official URL")

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved {len(manifest)}/{len(REGULATIONS)} regulations -> {MANIFEST_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
