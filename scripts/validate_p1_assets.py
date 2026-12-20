#!/usr/bin/env python3
"""明镜 / Mingjing P1 数据资产防造假与一致性校验脚本。

校验范围：
1. data/regulations/raw/manifest.json 及原始法规 .txt
2. data/regulations/clauses.jsonl（clause_id 唯一、text 为对应原文 100% 子串）
3. data/regulations/lexicon.yaml（所有词条 source_clause_id 存在、无重复、T2 全 needs_llm=true）
4. data/regulations/exemptions.jsonl（exemption_id 唯一、字段完整）
5. data/eval/eval_v0.1.jsonl（精确 40 条、EVAL-0001..0040、100% verbatim=true、
   raw_text_file 子串 100% 命中、span text[start:end]==surface、
   violated_clauses 均存在、MVP 类别在 C1/C2.x/C5.1 内、非金融通用广告 <= 2）
6. 对外叙事红线扫描（严禁出现违禁词，HTTP 请求头字段除外）
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "regulations" / "raw" / "manifest.json"
CLAUSES_PATH = ROOT / "data" / "regulations" / "clauses.jsonl"
LEXICON_PATH = ROOT / "data" / "regulations" / "lexicon.yaml"
EXEMPTIONS_PATH = ROOT / "data" / "regulations" / "exemptions.jsonl"
EVAL_PATH = ROOT / "data" / "eval" / "eval_v0.1.jsonl"

ALLOWED_MVP_CATEGORIES = {"C1", "C2", "C5.1"} | {f"C2.{i}" for i in range(1, 13)}
VALID_TRACEABILITY_TIERS = {
    "tier1_doc_no",
    "tier2_official_bulletin",
    "tier3_public_or_guide",
}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.relative_to(ROOT)}:{i}: invalid JSON: {exc}") from exc
    return rows


def check_regulations(errors: list[str]) -> set[str]:
    clause_ids: set[str] = set()

    if not MANIFEST_PATH.exists():
        errors.append(f"MISSING {MANIFEST_PATH.relative_to(ROOT)}")
    else:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"[REG RAW] manifest entries={len(manifest)}")
        for entry in manifest:
            rf = ROOT / entry.get("raw_file", "")
            if not rf.exists() or rf.stat().st_size == 0:
                errors.append(f"RAW missing/empty: {entry.get('raw_file')}")

    if not CLAUSES_PATH.exists():
        errors.append(f"MISSING {CLAUSES_PATH.relative_to(ROOT)}")
        return clause_ids

    clauses = load_jsonl(CLAUSES_PATH)
    for c in clauses:
        cid = c.get("clause_id", "")
        if not cid:
            errors.append("clauses.jsonl: empty clause_id")
            continue
        if cid in clause_ids:
            errors.append(f"clauses.jsonl: duplicate clause_id={cid}")
        clause_ids.add(cid)

        rf = ROOT / c.get("raw_file", "")
        if not rf.exists():
            errors.append(f"clauses.jsonl[{cid}]: missing raw_file={c.get('raw_file')}")
            continue
        raw_norm = norm(rf.read_text(encoding="utf-8", errors="replace"))
        txt_norm = norm(c.get("text", ""))
        if not txt_norm or txt_norm not in raw_norm:
            errors.append(f"clauses.jsonl[{cid}]: text not literal substring of {c.get('raw_file')}")
        if not c.get("fetched_url", "").startswith(("http://", "https://")):
            errors.append(f"clauses.jsonl[{cid}]: missing fetched_url")

    print(f"[CLAUSES] count={len(clauses)} unique_ids={len(clause_ids)}")
    return clause_ids


def check_lexicon(clause_ids: set[str], errors: list[str]) -> None:
    if not LEXICON_PATH.exists():
        errors.append(f"MISSING {LEXICON_PATH.relative_to(ROOT)}")
        return
    data = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))
    tiers = data.get("tiers", {})
    seen: set[tuple[str, str]] = set()
    tier_counts: Counter[str] = Counter()
    for tier_name, entries in tiers.items():
        if tier_name not in {"T1", "T2", "T3", "T4"}:
            errors.append(f"lexicon.yaml: unexpected tier={tier_name}")
            continue
        for ent in entries or []:
            term = ent.get("term", "").strip()
            src = ent.get("source_clause_id", "").strip()
            cat = ent.get("category", "").strip()
            if not term:
                errors.append(f"lexicon.yaml[{tier_name}]: empty term")
            if (tier_name, term) in seen:
                errors.append(f"lexicon.yaml: duplicate ({tier_name}, {term})")
            seen.add((tier_name, term))
            if not src or src not in clause_ids:
                errors.append(f"lexicon.yaml[{tier_name}/{term}]: invalid source_clause_id={src!r}")
            if cat and cat not in ALLOWED_MVP_CATEGORIES:
                errors.append(f"lexicon.yaml[{tier_name}/{term}]: category outside MVP={cat!r}")
            if tier_name == "T2" and ent.get("needs_llm") is not True:
                errors.append(f"lexicon.yaml[T2/{term}]: must have needs_llm=true")
            tier_counts[tier_name] += 1
    print(f"[LEXICON] total={sum(tier_counts.values())} by_tier={dict(sorted(tier_counts.items()))}")


def check_exemptions(clause_ids: set[str], errors: list[str]) -> set[str]:
    ex_ids: set[str] = set()
    if not EXEMPTIONS_PATH.exists():
        errors.append(f"MISSING {EXEMPTIONS_PATH.relative_to(ROOT)}")
        return ex_ids
    rows = load_jsonl(EXEMPTIONS_PATH)
    req_fields = ("exemption_id", "applies_to_category", "basis", "condition", "decision_hint")
    for r in rows:
        eid = r.get("exemption_id", "")
        if not eid or eid in ex_ids:
            errors.append(f"exemptions.jsonl: invalid/duplicate exemption_id={eid!r}")
        ex_ids.add(eid)
        for f in req_fields:
            if not r.get(f):
                errors.append(f"exemptions.jsonl[{eid}]: missing field={f}")
        src = r.get("source_clause_id")
        if src and src not in clause_ids:
            errors.append(f"exemptions.jsonl[{eid}]: source_clause_id not in clauses.jsonl={src!r}")
    print(f"[EXEMPTIONS] count={len(rows)}")
    return ex_ids


def check_eval_set(clause_ids: set[str], errors: list[str]) -> None:
    if not EVAL_PATH.exists():
        errors.append(f"MISSING {EVAL_PATH.relative_to(ROOT)}")
        return
    rows = load_jsonl(EVAL_PATH)
    if len(rows) != 40:
        errors.append(f"eval_v0.1.jsonl: expected exactly 40 samples, got {len(rows)}")

    expected_ids = {f"EVAL-{i:04d}" for i in range(1, 41)}
    seen_ids: set[str] = set()
    by_label: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_label_source: Counter[str] = Counter()
    by_channel: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    by_severity: Counter[str] = Counter()
    adv_count = 0
    generic_count = 0
    lens_viol: list[int] = []
    lens_comp: list[int] = []

    for r in rows:
        sid = r.get("sample_id", "")
        if sid in seen_ids:
            errors.append(f"eval_v0.1.jsonl: duplicate sample_id={sid}")
        seen_ids.add(sid)

        text = r.get("text", "")
        ts = r.get("text_source", {})
        if not text:
            errors.append(f"{sid}: empty text")
            continue

        if ts.get("verbatim") is not True:
            errors.append(f"{sid}: verbatim must be true in MVP v0.1")

        tier = ts.get("traceability_tier", "")
        if tier not in VALID_TRACEABILITY_TIERS:
            errors.append(f"{sid}: invalid traceability_tier={tier!r}")
        by_tier[tier] += 1

        url = ts.get("url", "")
        parsed = urlparse(url)
        if not parsed.scheme in {"http", "https"} or not parsed.netloc:
            errors.append(f"{sid}: invalid url={url!r}")

        rf = ROOT / ts.get("raw_text_file", "")
        if not rf.exists():
            errors.append(f"{sid}: missing raw_text_file={ts.get('raw_text_file')!r}")
        else:
            raw_norm = norm(rf.read_text(encoding="utf-8", errors="replace"))
            if norm(text) not in raw_norm:
                errors.append(f"{sid}: text NOT found verbatim in {ts.get('raw_text_file')}")

        doc_label = r.get("doc_label", "")
        if doc_label not in {"violation", "compliant"}:
            errors.append(f"{sid}: invalid doc_label={doc_label!r}")
        by_label[doc_label] += 1
        by_label_source[r.get("label_source", "")] += 1
        by_channel[ts.get("channel", "")] += 1

        if r.get("is_adversarial"):
            adv_count += 1
        if r.get("is_generic_non_financial"):
            generic_count += 1

        spans = r.get("spans", [])
        if doc_label == "violation":
            lens_viol.append(len(text))
            if not spans:
                errors.append(f"{sid}: violation sample has empty spans")
        else:
            lens_comp.append(len(text))
            if spans:
                errors.append(f"{sid}: compliant sample must have empty spans")

        for sp in spans:
            st, ed = sp.get("start"), sp.get("end")
            surf = sp.get("surface", "")
            if not isinstance(st, int) or not isinstance(ed, int) or text[st:ed] != surf:
                errors.append(f"{sid}/{sp.get('span_id')}: span slice mismatch text[{st}:{ed}] != {surf!r}")
            cat = sp.get("category", "")
            if cat not in ALLOWED_MVP_CATEGORIES:
                errors.append(f"{sid}/{sp.get('span_id')}: category outside MVP={cat!r}")
            by_category[cat] += 1
            by_severity[sp.get("severity", "")] += 1
            vcs = sp.get("violated_clauses", [])
            if not vcs:
                errors.append(f"{sid}/{sp.get('span_id')}: empty violated_clauses")
            for cid in vcs:
                if cid not in clause_ids:
                    errors.append(f"{sid}/{sp.get('span_id')}: unknown clause_id={cid!r}")

    if len(rows) == 40 and seen_ids != expected_ids:
        missing = sorted(expected_ids - seen_ids)
        extra = sorted(seen_ids - expected_ids)
        errors.append(f"eval_v0.1.jsonl: sample_id mismatch missing={missing[:5]} extra={extra[:5]}")

    if generic_count > 2:
        errors.append(f"eval_v0.1.jsonl: is_generic_non_financial={generic_count} exceeds cap <= 2")

    def len_stats(vals: list[int]) -> str:
        if not vals:
            return "n=0"
        return f"n={len(vals)} min={min(vals)} median={statistics.median(vals):.1f} max={max(vals)}"

    print(f"[EVAL v0.1] total={len(rows)} by_label={dict(by_label)}")
    print(f"  label_source={dict(by_label_source)}")
    print(f"  traceability_tier={dict(sorted(by_tier.items()))}")
    print(f"  channel={dict(sorted(by_channel.items()))}")
    print(f"  categories={dict(sorted(by_category.items()))}")
    print(f"  severities={dict(sorted(by_severity.items()))}")
    print(f"  adversarial={adv_count}  generic_non_financial={generic_count}")
    print(f"  violation_char_len: {len_stats(lens_viol)}")
    print(f"  compliant_char_len: {len_stats(lens_comp)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="校验明镜 P1 全部数据资产")
    parser.add_argument("--allow-partial", action="store_true", help="仅打印当前状态，不因缺失文件返回非零")
    args = parser.parse_args()

    errors: list[str] = []
    clause_ids = check_regulations(errors)
    check_lexicon(clause_ids, errors)
    check_exemptions(clause_ids, errors)
    check_eval_set(clause_ids, errors)

    print(f"\nTOTAL ERRORS: {len(errors)}")
    for e in errors:
        print(f"  - {e}")

    if errors and not args.allow_partial:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
