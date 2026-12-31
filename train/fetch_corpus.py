#!/usr/bin/env python3
"""Step 0: Fetch permissive-licensed (MIT / Apache-2.0 / CC-BY-4.0) real human Chinese corpora and local dicts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable, List, Optional, Set

import pyarrow.parquet as pq

from prepare_corpus import collapse_cjk_spaces

HF_BASE = "https://huggingface.co/datasets"
MS_BASE = "https://www.modelscope.cn/datasets"

APPROVED_WANXIANG_DICTS = [
    "zi.dict.yaml",
    "jichu.dict.yaml",
    "duoyin.dict.yaml",
    "diming.dict.yaml",
    "mingren.dict.yaml",
]

APPROVED_OPENCC_FILES = [
    "STCharacters.txt",
    "TSCharacters.txt",
    "STPhrases.txt",
]

CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)


def count_cjk(text: str) -> int:
    n = 0
    for ch in text:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF):
            n += 1
    return n


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def download_file(
    url: str,
    dst: Path,
    max_bytes: Optional[int] = None,
    retries: int = 5,
    timeout: int = 300,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        if max_bytes is None or dst.stat().st_size >= int(max_bytes * 0.95):
            print(f"[fetch] cached: {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
            return dst

    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink()
        cmd = [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "20",
            "--max-time",
            str(max(timeout, 600)),
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-A",
            "Mozilla/5.0 (rime-lm-trainer/2.0)",
        ]
        if max_bytes is not None:
            cmd.extend(["-r", f"0-{max_bytes - 1}"])
            if tmp.exists():
                tmp.unlink()
        elif tmp.exists() and tmp.stat().st_size > 0:
            cmd.extend(["-C", "-"])
        cmd.extend(["-o", str(tmp), url])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            if max_bytes is not None and tmp.stat().st_size > max_bytes:
                with tmp.open("r+b") as f:
                    f.truncate(max_bytes)
            tmp.replace(dst)
            print(f"[fetch] downloaded: {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
            return dst
        if tmp.exists():
            tmp.unlink()
        err_msg = (proc.stderr or "").strip().splitlines()[-1:] or [f"rc={proc.returncode}"]
        print(f"[fetch] attempt {attempt}/{retries} failed for {dst.name}: {err_msg[0]}")
        if attempt == retries:
            raise RuntimeError(f"Failed to download {url}: {proc.stderr}")
        time.sleep(min(15, 2 * attempt))
    return dst


def iter_dialogue_jsonl(path: Path, dedup_utterances: bool = False) -> Iterable[str]:
    """Read TingchenFu/ChineseDialogue JSONL (each line is a JSON list of utterance strings)."""
    seen: Optional[Set[bytes]] = set() if dedup_utterances else None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("["):
                continue
            try:
                turns = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(turns, list):
                continue
            for utt in turns:
                if not isinstance(utt, str):
                    continue
                s = collapse_cjk_spaces(utt).strip()
                if len(s) < 3 or count_cjk(s) < 3:
                    continue
                if seen is not None:
                    h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
                    if h in seen:
                        continue
                    seen.add(h)
                yield s


def iter_mnbvc_zhihu_gz(paths: List[Path]) -> Iterable[str]:
    """Read liwu/MNBVC Zhihu QA .jsonl.gz files (MIT license)."""
    for gp in paths:
        with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                for key in ("问", "答"):
                    val = obj.get(key)
                    if not isinstance(val, str) or not val.strip():
                        continue
                    cleaned = CODE_FENCE_RE.sub("\n", val)
                    for subline in cleaned.splitlines():
                        subline = subline.strip()
                        if len(subline) >= 4 and count_cjk(subline) >= 4:
                            yield subline


def iter_parquet_texts(parquet_path: Path, preferred_cols: List[str]) -> Iterable[str]:
    pf = pq.ParquetFile(parquet_path)
    cols = pf.schema_arrow.names
    selected = [c for c in preferred_cols if c in cols] or cols
    for batch in pf.iter_batches(batch_size=2048, columns=selected):
        for col in selected:
            for val in batch.column(col).to_pylist():
                if not isinstance(val, str) or not val.strip():
                    continue
                cleaned = CODE_FENCE_RE.sub("\n", val)
                for line in cleaned.splitlines():
                    line = line.strip()
                    if len(line) >= 6 and count_cjk(line) >= 6:
                        yield line


def write_capped_lines(lines: Iterable[str], out_path: Path, max_mb: float) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_mb * 1024 * 1024)
    written_lines = 0
    written_bytes = 0
    tmp = out_path.with_suffix(".txt.part")
    with tmp.open("w", encoding="utf-8") as f:
        for line in lines:
            s = line.replace("\r", " ").replace("\n", " ").strip()
            if not s:
                continue
            b = len(s.encode("utf-8")) + 1
            f.write(s + "\n")
            written_lines += 1
            written_bytes += b
            if written_bytes >= max_bytes:
                break
    tmp.replace(out_path)
    print(f"[fetch] wrote {out_path.name}: {written_lines} lines ({written_bytes / (1024 * 1024):.2f} MB)")
    return written_lines, written_bytes


def clear_stale_txt(directory: Path) -> None:
    if not directory.exists():
        return
    for p in directory.glob("*.txt"):
        p.unlink()


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Fetch real human Chinese corpora (MIT/Apache-2.0) and local dicts")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "data/raw")
    parser.add_argument(
        "--wanxiang-dicts-dir",
        type=Path,
        default=repo_root.parent / "wanxiang-mini/dicts",
    )
    parser.add_argument(
        "--opencc-dir",
        type=Path,
        default=repo_root.parent / "librime/deps/opencc/data/dictionary",
    )
    parser.add_argument(
        "--corpus-scale",
        type=float,
        default=1.0,
        help="Multiplier for per-source extracted MB caps (e.g. 2.0 for ~1.3 GB raw text)",
    )
    args = parser.parse_args()
    scale = max(0.25, float(args.corpus_scale))

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "_cache"
    spoken_dir = out_dir / "spoken"
    written_dir = out_dir / "written"
    formal_dir = out_dir / "formal"
    rime_dir = out_dir / "rime_dicts"
    opencc_dir = out_dir / "opencc"
    for d in (cache_dir, spoken_dir, written_dir, formal_dir, rime_dir, opencc_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Clear legacy extracted .txt files (e.g. old AI-generated smoltalk / scripted crosswoz)
    # so prepare_corpus.py never ingests stale corpora.
    for d in (spoken_dir, written_dir, formal_dir):
        clear_stale_txt(d)

    # 1. Local CC-BY-4.0 wanxiang Chinese dictionaries (5 approved core files only).
    for fname in APPROVED_WANXIANG_DICTS:
        src = args.wanxiang_dicts_dir / fname
        if not src.exists():
            raise SystemExit(f"Missing required wanxiang dict: {src}")
        link_or_copy(src, rime_dir / fname)
    print(f"[fetch] linked {len(APPROVED_WANXIANG_DICTS)} wanxiang dicts -> {rime_dir}")

    # 2. Local Apache-2.0 OpenCC plain-text tables.
    for fname in APPROVED_OPENCC_FILES:
        src = args.opencc_dir / fname
        if not src.exists():
            raise SystemExit(f"Missing required OpenCC file: {src}")
        link_or_copy(src, opencc_dir / fname)
    print(f"[fetch] linked {len(APPROVED_OPENCC_FILES)} OpenCC tables -> {opencc_dir}")

    # 3. Real human spoken Chinese dialogue (Apache-2.0 / MIT via TingchenFu/ChineseDialogue).
    #    - LCCC (Tsinghua cleaned daily chat)
    #    - Douban (multi-turn everyday topic chat)
    #    - Weibo (deduped short social chat)
    #    - NaturalConv + DuConv + KdConv (clean multi-turn daily conversations)
    dialogue_specs = [
        ("lccc.jsonl", "01_lccc.txt", 450 * 1024 * 1024, 240.0 * scale, False),
        ("douban.jsonl", "02_douban.txt", 240 * 1024 * 1024, 110.0 * scale, True),
        ("weibo.jsonl", "03_weibo.txt", 240 * 1024 * 1024, 80.0 * scale, True),
        ("naturalconv.jsonl", "04_naturalconv.txt", None, 30.0 * scale, False),
        ("duconv.jsonl", "05_duconv.txt", None, 15.0 * scale, False),
        ("kdconv.jsonl", "06_kdconv.txt", None, 10.0 * scale, False),
    ]
    for remote_name, out_name, dl_cap, txt_mb, dedup_flag in dialogue_specs:
        local_jsonl = download_file(
            f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/{remote_name}",
            cache_dir / f"chinesedialogue_{remote_name}",
            max_bytes=dl_cap,
        )
        write_capped_lines(
            iter_dialogue_jsonl(local_jsonl, dedup_utterances=dedup_flag),
            spoken_dir / out_name,
            max_mb=txt_mb,
        )

    # 4. Modern human life / work / tech written Q&A (MIT via liwu/MNBVC Zhihu).
    zhihu_gz_files = [
        download_file(
            f"{HF_BASE}/liwu/MNBVC/resolve/main/qa/20230196/zhihu/{idx}.jsonl.gz",
            cache_dir / f"mnbvc_zhihu_{idx}.jsonl.gz",
        )
        for idx in (0,)
    ]
    write_capped_lines(
        iter_mnbvc_zhihu_gz(zhihu_gz_files),
        written_dir / "01_mnbvc_zhihu.txt",
        max_mb=240.0 * scale,
    )

    # 5. Clean formal knowledge supplement (Apache-2.0 Fineweb-Edu-Chinese-V2.1, cached locally).
    fineweb_files: List[Path] = []
    for idx in range(10):
        shard = f"00000{idx}.parquet"
        p = download_file(
            f"{MS_BASE}/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/master/4_5/{shard}",
            cache_dir / f"fineweb_4_5_{shard}",
        )
        fineweb_files.append(p)

    def iter_all_fineweb() -> Iterable[str]:
        for fp in fineweb_files:
            yield from iter_parquet_texts(fp, ["text", "content"])

    write_capped_lines(iter_all_fineweb(), formal_dir / "01_fineweb_edu_zh.txt", max_mb=70.0 * scale)
    print(f"[fetch] ALL real human corpus sources ready under {out_dir}")


if __name__ == "__main__":
    main()
