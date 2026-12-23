#!/usr/bin/env python3
"""生成 12 月 27 日（满 7 天窗口）盲标自重标抽样文件（隐藏原始标签）。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_blind_subset(
    dataset_path: Path,
    out_path: Path,
    seed: int = 20261227,
) -> int:
    rows = _load_jsonl(dataset_path)
    rng = random.Random(seed)

    adv_viol = [r for r in rows if r["doc_label"] == "violation" and r.get("is_adversarial")]
    reg_viol = [r for r in rows if r["doc_label"] == "violation" and not r.get("is_adversarial")]
    adv_comp = [r for r in rows if r["doc_label"] == "compliant" and r.get("is_adversarial")]
    reg_comp = [r for r in rows if r["doc_label"] == "compliant" and not r.get("is_adversarial")]

    rng.shuffle(reg_viol)
    rng.shuffle(reg_comp)

    selected = adv_viol + reg_viol[:10] + adv_comp[:4] + reg_comp[:4]
    rng.shuffle(selected)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(selected, start=1):
            blind_row = {
                "recheck_id": f"RC-{idx:02d}",
                "sample_id": item["sample_id"],
                "text": item["text"],
                "channel": item["text_source"]["channel"],
                "recheck_doc_label": "",
                "recheck_spans": [],
                "recheck_notes": "",
            }
            fh.write(json.dumps(blind_row, ensure_ascii=False) + "\n")
    return len(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description="准备盲标自重标抽样文件（20 条分层抽样）")
    parser.add_argument("--dataset", type=str, default="data/eval/eval_v0.1.jsonl")
    parser.add_argument(
        "--out",
        type=str,
        default="data/eval/recheck/blind_v0.1_subset.jsonl",
    )
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()
    count = build_blind_subset(ROOT / args.dataset, ROOT / args.out, seed=args.seed)
    print(f"已生成盲标抽样文件: {args.out}（共 {count} 条，原始标签已剥离）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
