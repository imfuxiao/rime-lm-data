#!/usr/bin/env python3
"""Step 1 (RIMELM03-Large): Fetch, clean, anti-leak filter, deduplicate, and domain-balance
a ~7.2 GB (~1.3B Viterbi tokens) multi-domain human Chinese corpus on local Apple Silicon.

Domains (~7.2 GB cleaned UTF-8 total):
  1. spoken   (~2.30 GB): Full ChineseDialogue (LCCC-large 1.43GB, PersonalizedDialogue 738MB,
                          Weibo 525MB, Douban 334MB, NaturalConv, DuConv, KdConv)
  2. written  (~2.20 GB): All 5 MNBVC Zhihu shards (0..4.jsonl.gz) + curated classical/literary poetry
  3. news_web (~1.55 GB): SkyPile-150B modern contemporary Chinese prose (2020-40_zh_head_0000..0002)
  4. edu_wiki (~1.35 GB): Fineweb-Edu-Chinese-V2.1 (score 4_5 shards 00..49 + 3_4 shards 00..03)
                          + Wikipedia-CN filtered (500MB)

Uses 14-core parallel cleaning + 64-way blake2b hash-bucket spill deduplication & shuffling
so peak Python memory stays under ~1.5 GB across 100M+ sentences.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq

TRAIN_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAIN_DIR.parent
sys.path.insert(0, str(TRAIN_DIR))

from prepare_corpus import (  # noqa: E402
    CODE_FENCE_RE,
    DEFAULT_BLACKLIST,
    SENT_SPLIT_RE,
    clean_sentence,
    collapse_cjk_spaces,
    has_pii_or_unsafe,
    normalize_text,
)
from prepare_v3_data import build_eval_blocklist, extract_cjk_clauses  # noqa: E402

HF_BASE = "https://huggingface.co/datasets"
MS_BASE = "https://www.modelscope.cn/datasets"
NUM_BUCKETS = 64


def download_file_resumable(
    urls: Sequence[str],
    dst: Path,
    min_expected_bytes: int = 1024,
    retries: int = 5,
    timeout: int = 1800,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= min_expected_bytes:
        print(
            f"[fetch] cached: {dst.name} ({dst.stat().st_size / (1024 * 1024):.1f} MB)",
            flush=True,
        )
        return dst

    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err = ""
    for url in urls:
        for attempt in range(1, retries + 1):
            cmd = [
                "curl",
                "-fL",
                "-sS",
                "--connect-timeout",
                "20",
                "--max-time",
                str(timeout),
                "--retry",
                "3",
                "--retry-delay",
                "3",
                "-A",
                "Mozilla/5.0 (rime-lm-trainer/3.0)",
            ]
            if tmp.exists() and tmp.stat().st_size > 0:
                cmd.extend(["-C", "-"])
            cmd.extend(["-o", str(tmp), url])
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size >= min_expected_bytes:
                tmp.replace(dst)
                mb = dst.stat().st_size / (1024 * 1024)
                dt = max(0.1, time.time() - t0)
                print(
                    f"[fetch] downloaded: {dst.name} ({mb:.1f} MB in {dt:.1f}s, {mb/dt:.1f} MB/s)",
                    flush=True,
                )
                return dst
            # HTTP 416 means range already satisfied
            if "416" in (proc.stderr or "") and tmp.exists() and tmp.stat().st_size >= min_expected_bytes:
                tmp.replace(dst)
                return dst
            last_err = (proc.stderr or f"rc={proc.returncode}").strip()
            print(
                f"[fetch] retry {attempt}/{retries} for {dst.name} from {url.split('/')[2]}: {last_err[:160]}",
                flush=True,
            )
            if "416" in last_err and tmp.exists():
                tmp.unlink()
            time.sleep(min(12, 2 * attempt))
    raise RuntimeError(f"Failed to download {dst.name}: {last_err}")


# ---------------------------------------------------------------------------
# Worker Globals for 14-Core Cleaning + Anti-Leakage Filtering
# ---------------------------------------------------------------------------
_W_BLACKLIST: Set[str] = set()
_W_BLOCK_EXACT: Set[str] = set()
_W_SUB7_MAP: Dict[str, List[str]] = {}


def _init_clean_worker(
    blacklist: Set[str],
    block_exact: Set[str],
    long_subs: Sequence[str],
) -> None:
    global _W_BLACKLIST, _W_BLOCK_EXACT, _W_SUB7_MAP
    _W_BLACKLIST = blacklist
    _W_BLOCK_EXACT = block_exact
    m: Dict[str, List[str]] = collections.defaultdict(list)
    for sub in long_subs:
        if len(sub) >= 7:
            m[sub[:7]].append(sub)
    _W_SUB7_MAP = dict(m)


def _is_eval_leaked(cleaned: str) -> bool:
    full_cjk, clauses = extract_cjk_clauses(cleaned)
    if not full_cjk:
        return False
    if full_cjk in _W_BLOCK_EXACT:
        return True
    for c in clauses:
        if len(c) >= 4 and c in _W_BLOCK_EXACT:
            return True
    if _W_SUB7_MAP and len(full_cjk) >= 7:
        lim = len(full_cjk) - 6
        for i in range(lim):
            k7 = full_cjk[i : i + 7]
            cand_list = _W_SUB7_MAP.get(k7)
            if cand_list:
                for sub in cand_list:
                    if full_cjk.startswith(sub, i):
                        return True
    return False


def _clean_text_batch(raw_texts: List[str]) -> Tuple[List[List[str]], int, int]:
    """Clean a batch of raw paragraphs/utterances into 64 hash buckets of spotless sentences."""
    buckets: List[List[str]] = [[] for _ in range(NUM_BUCKETS)]
    out_bytes = 0
    leaked = 0
    bl = _W_BLACKLIST

    for raw in raw_texts:
        if not raw or len(raw) < 3:
            continue
        if has_pii_or_unsafe(raw, bl):
            continue
        norm = normalize_text(raw)
        for seg in SENT_SPLIT_RE.split(norm):
            seg = seg.strip()
            if len(seg) < 3 or has_pii_or_unsafe(seg, bl):
                continue
            cleaned = clean_sentence(seg)
            if not cleaned or has_pii_or_unsafe(cleaned, bl):
                continue
            if _is_eval_leaked(cleaned):
                leaked += 1
                continue
            b_utf8 = cleaned.encode("utf-8")
            h64 = int.from_bytes(hashlib.blake2b(b_utf8, digest_size=8).digest(), "little")
            buckets[h64 & (NUM_BUCKETS - 1)].append(cleaned)
            out_bytes += len(b_utf8) + 1
    return buckets, out_bytes, leaked


# ---------------------------------------------------------------------------
# Raw Format Readers
# ---------------------------------------------------------------------------
def iter_dialogue_file(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if not s or not s.startswith("["):
                continue
            try:
                arr = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(arr, list):
                for u in arr:
                    if isinstance(u, str) and len(u) >= 3:
                        yield collapse_cjk_spaces(u)


def iter_zhihu_gz(path: Path) -> Iterator[str]:
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                for k in ("问", "答"):
                    v = obj.get(k)
                    if isinstance(v, str) and len(v) >= 4:
                        yield CODE_FENCE_RE.sub("\n", v)


def iter_skypile_jsonl(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                v = obj.get("text")
                if isinstance(v, str) and len(v) >= 8:
                    yield CODE_FENCE_RE.sub("\n", v)


def iter_parquet_file(path: Path) -> Iterator[str]:
    pf = pq.ParquetFile(path)
    cols = [c for c in ("text", "content") if c in pf.schema_arrow.names] or pf.schema_arrow.names[:1]
    for batch in pf.iter_batches(batch_size=2048, columns=cols):
        for col in cols:
            for val in batch.column(col).to_pylist():
                if isinstance(val, str) and len(val) >= 8:
                    yield CODE_FENCE_RE.sub("\n", val)


def iter_wikipedia_json(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                v = item.get("completion") or item.get("text")
                if isinstance(v, str) and len(v) >= 12:
                    yield v


def iter_plain_txt(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if len(s) >= 4:
                yield s


def chunked_iter(it: Iterable[str], chunk_size: int = 4000) -> Iterator[List[str]]:
    buf: List[str] = []
    for x in it:
        buf.append(x)
        if len(buf) >= chunk_size:
            yield buf
            buf = []
    if buf:
        yield buf


def link_if_exists(src: Path, dst: Path, min_bytes: int = 1024) -> bool:
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return True
    if src.exists() and src.stat().st_size >= min_bytes:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "work_large",
    )
    parser.add_argument(
        "--old-cache-dir",
        type=Path,
        default=REPO_ROOT / "data/raw/_cache",
    )
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--target-gb", type=float, default=7.4)
    args = parser.parse_args()

    t_start = time.time()
    work_dir: Path = args.work_dir
    cache_dir = work_dir / "raw_cache"
    bucket_dir = work_dir / "buckets"
    corpus_dir = work_dir / "corpus"
    for d in (cache_dir, bucket_dir, corpus_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_out = corpus_dir / "train.txt"
    vocab_sample_out = corpus_dir / "vocab_sample.txt"
    meta_out = corpus_dir / "corpus_meta.json"
    if train_out.exists() and meta_out.exists() and train_out.stat().st_size > 5_000_000_000:
        print(f"[corpus_large] already built: {train_out} ({train_out.stat().st_size / 1e9:.2f} GB)", flush=True)
        return

    # 1. Reuse existing non-truncated local cache artifacts first
    old_cache = args.old_cache_dir
    for fn in ("chinesedialogue_naturalconv.jsonl", "chinesedialogue_duconv.jsonl", "chinesedialogue_kdconv.jsonl", "mnbvc_zhihu_0.jsonl.gz"):
        link_if_exists(old_cache / fn, cache_dir / fn)
    for i in range(10):
        fn = f"fineweb_4_5_00000{i}.parquet"
        link_if_exists(old_cache / fn, cache_dir / fn)

    # 2. Build download manifest for ~1.3B-token 4-domain balance
    dl_tasks: List[Tuple[List[str], Path, int]] = [
        # Full Conversational ChineseDialogue (no range truncation!)
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/lccc.jsonl"], cache_dir / "full_lccc.jsonl", 1_300_000_000),
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/personalized_dialogue.jsonl"], cache_dir / "full_personalized.jsonl", 650_000_000),
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/weibo.jsonl"], cache_dir / "full_weibo.jsonl", 480_000_000),
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/douban.jsonl"], cache_dir / "full_douban.jsonl", 300_000_000),
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/naturalconv.jsonl"], cache_dir / "chinesedialogue_naturalconv.jsonl", 20_000_000),
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/duconv.jsonl"], cache_dir / "chinesedialogue_duconv.jsonl", 8_000_000),
        ([f"{HF_BASE}/TingchenFu/ChineseDialogue/resolve/main/kdconv.jsonl"], cache_dir / "chinesedialogue_kdconv.jsonl", 3_000_000),
    ]
    # All 5 MNBVC Zhihu shards
    for idx in range(5):
        min_b = 100_000_000 if idx == 4 else 190_000_000
        dl_tasks.append(
            ([f"{HF_BASE}/liwu/MNBVC/resolve/main/qa/20230196/zhihu/{idx}.jsonl.gz"], cache_dir / f"mnbvc_zhihu_{idx}.jsonl.gz", min_b)
        )
    # 3 SkyPile-150B modern contemporary Chinese prose shards
    for idx in range(3):
        dl_tasks.append(
            ([f"{HF_BASE}/Skywork/SkyPile-150B/resolve/main/data/2020-40_zh_head_000{idx}.jsonl"], cache_dir / f"skypile_head_000{idx}.jsonl", 1_000_000_000)
        )
    # Wikipedia-CN filtered (500 MB)
    dl_tasks.append(
        ([f"{HF_BASE}/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json"], cache_dir / "wikipedia_cn_filtered.json", 450_000_000)
    )
    # Fineweb-Edu-Chinese-V2.1: 50 shards of 4_5 + 4 shards of 3_4 (HuggingFace primary, ModelScope fallback)
    for idx in range(50):
        sh = f"{idx:06d}.parquet"
        dl_tasks.append(
            (
                [
                    f"{HF_BASE}/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/{sh}",
                    f"{MS_BASE}/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/master/4_5/{sh}",
                ],
                cache_dir / f"fineweb_4_5_{sh}",
                5_000_000,
            )
        )
    for idx in range(4):
        sh = f"{idx:06d}.parquet"
        dl_tasks.append(
            (
                [
                    f"{HF_BASE}/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/3_4/{sh}",
                    f"{MS_BASE}/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/master/3_4/{sh}",
                ],
                cache_dir / f"fineweb_3_4_{sh}",
                90_000_000,
            )
        )

    print(f"[fetch] starting parallel download verification across {len(dl_tasks)} shards...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_file_resumable, urls, dst, min_b) for urls, dst, min_b in dl_tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[fetch] ALL raw multi-domain shards ready in {(time.time()-t_start)/60:.1f}m!", flush=True)

    # 3. Build strict anti-leakage blocklist from all validation/test/benchmark suites
    eval_dir = REPO_ROOT / "eval"
    eval_txts = [
        eval_dir / "val.txt",
        eval_dir / "test_spoken.txt",
    ]
    ab_tsvs = [
        eval_dir / "ab_bench_cases.tsv",
        eval_dir / "ab_not9_cases.tsv",
        eval_dir / "probe_jiandui.tsv",
    ]
    block_exact, long_subs = build_eval_blocklist(eval_txts, ab_tsvs)

    # Copy canonical val.txt & test_spoken.txt into work_large/corpus for consistent PPL comparison
    shutil.copy2(eval_dir / "val.txt", corpus_dir / "val.txt")
    shutil.copy2(eval_dir / "test_spoken.txt", corpus_dir / "test_spoken.txt")

    # 4. Clean & stream into 64 hash spill buckets with per-domain byte caps
    for old_b in bucket_dir.glob("bucket_*.txt"):
        old_b.unlink()
    bucket_fps = [(bucket_dir / f"bucket_{b:02d}.txt").open("w", encoding="utf-8") for b in range(NUM_BUCKETS)]

    total_budget = int(args.target_gb * 1.12 * (1024 ** 3))  # 12% headroom for cross-file dedup
    domain_caps = {
        "spoken": int(total_budget * 0.31),
        "written": int(total_budget * 0.30),
        "news_web": int(total_budget * 0.21),
        "edu_wiki": int(total_budget * 0.18),
    }

    poetry_dir = REPO_ROOT / "data/raw/poetry"
    poetry_files = sorted(poetry_dir.glob("poetry_tier*.txt")) if poetry_dir.exists() else []

    domain_sources: Dict[str, List[Tuple[Path, str]]] = {
        "spoken": [
            (cache_dir / "full_lccc.jsonl", "dialogue"),
            (cache_dir / "full_personalized.jsonl", "dialogue"),
            (cache_dir / "full_douban.jsonl", "dialogue"),
            (cache_dir / "full_weibo.jsonl", "dialogue"),
            (cache_dir / "chinesedialogue_naturalconv.jsonl", "dialogue"),
            (cache_dir / "chinesedialogue_duconv.jsonl", "dialogue"),
            (cache_dir / "chinesedialogue_kdconv.jsonl", "dialogue"),
        ],
        "written": [(cache_dir / f"mnbvc_zhihu_{i}.jsonl.gz", "zhihu") for i in range(5)]
        + [(pf, "txt") for pf in poetry_files],
        "news_web": [(cache_dir / f"skypile_head_000{i}.jsonl", "skypile") for i in range(3)],
        "edu_wiki": [(cache_dir / "wikipedia_cn_filtered.json", "wiki")]
        + [(cache_dir / f"fineweb_4_5_{i:06d}.parquet", "parquet") for i in range(50)]
        + [(cache_dir / f"fineweb_3_4_{i:06d}.parquet", "parquet") for i in range(4)],
    }

    def open_reader(path: Path, kind: str) -> Iterator[str]:
        if kind == "dialogue":
            return iter_dialogue_file(path)
        if kind == "zhihu":
            return iter_zhihu_gz(path)
        if kind == "skypile":
            return iter_skypile_jsonl(path)
        if kind == "parquet":
            return iter_parquet_file(path)
        if kind == "wiki":
            return iter_wikipedia_json(path)
        return iter_plain_txt(path)

    domain_written_bytes: Dict[str, int] = {}
    total_leaked = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_clean_worker,
        initargs=(set(DEFAULT_BLACKLIST), block_exact, long_subs),
    ) as ex:
        for dom, src_list in domain_sources.items():
            cap_b = domain_caps[dom]
            acc_b = 0
            t_dom = time.time()
            for spath, skind in src_list:
                if not spath.exists() or acc_b >= cap_b:
                    continue
                # Submit bounded in-flight chunks so RAM stays flat (< 1.5 GB)
                chunk_it = chunked_iter(open_reader(spath, skind), chunk_size=3500)
                inflight: Deque[concurrent.futures.Future] = collections.deque()
                max_inflight = args.workers * 2
                exhausted = False
                while not exhausted or inflight:
                    while not exhausted and len(inflight) < max_inflight and acc_b < cap_b:
                        try:
                            ch = next(chunk_it)
                            inflight.append(ex.submit(_clean_text_batch, ch))
                        except StopIteration:
                            exhausted = True
                            break
                    if not inflight:
                        break
                    b_lists, nb, nleak = inflight.popleft().result()
                    total_leaked += nleak
                    if acc_b < cap_b:
                        for b_idx, sents in enumerate(b_lists):
                            if sents:
                                bucket_fps[b_idx].write("\n".join(sents) + "\n")
                        acc_b += nb
                    if acc_b >= cap_b:
                        # Drain remaining in-flight futures cleanly
                        while inflight:
                            inflight.popleft().result()
                        break
                print(
                    f"  [clean:{dom}] after {spath.name}: {acc_b / (1024**3):.2f} / {cap_b / (1024**3):.2f} GB "
                    f"(leaked_filtered={total_leaked:,}, {(time.time()-t_dom):.1f}s)",
                    flush=True,
                )
            domain_written_bytes[dom] = acc_b

    for fp in bucket_fps:
        fp.close()

    # 5. Global exact deduplication & shuffling per hash bucket -> train.txt + 20% vocab_sample.txt
    print("[dedup] running 64-bucket global deduplication & shuffle...", flush=True)
    t_ded = time.time()
    final_lines = 0
    final_bytes = 0
    final_chars = 0
    dup_dropped = 0

    with train_out.open("w", encoding="utf-8") as f_train, vocab_sample_out.open("w", encoding="utf-8") as f_samp:
        for b_idx in range(NUM_BUCKETS):
            bp = bucket_dir / f"bucket_{b_idx:02d}.txt"
            if not bp.exists():
                continue
            seen_h: Set[int] = set()
            uniq_sents: List[str] = []
            with bp.open("r", encoding="utf-8") as fb:
                for ln in fb:
                    s = ln.rstrip("\n")
                    if not s:
                        continue
                    b_utf8 = s.encode("utf-8")
                    h64 = int.from_bytes(hashlib.blake2b(b_utf8, digest_size=8).digest(), "little")
                    if h64 in seen_h:
                        dup_dropped += 1
                        continue
                    seen_h.add(h64)
                    uniq_sents.append(s)
            bp.unlink()  # Reclaim temporary bucket space immediately!

            rng = random.Random(20261228 + b_idx)
            rng.shuffle(uniq_sents)
            f_train.write("\n".join(uniq_sents) + "\n")

            samp_k = max(1, len(uniq_sents) // 5)
            f_samp.write("\n".join(uniq_sents[:samp_k]) + "\n")

            final_lines += len(uniq_sents)
            for s in uniq_sents:
                final_chars += len(s)
                final_bytes += len(s.encode("utf-8")) + 1

    shutil.rmtree(bucket_dir, ignore_errors=True)
    meta = {
        "train_lines": final_lines,
        "train_bytes": final_bytes,
        "train_gb": round(final_bytes / (1024 ** 3), 3),
        "train_cjk_chars": final_chars,
        "avg_chars_per_line": round(final_chars / max(1, final_lines), 2),
        "duplicates_removed": dup_dropped,
        "eval_overlaps_filtered": total_leaked,
        "domain_pre_dedup_bytes": domain_written_bytes,
    }
    meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[corpus_large] DONE in {(time.time()-t_start)/60:.1f}m: "
        f"lines={final_lines:,}, size={final_bytes/(1024**3):.2f} GB, "
        f"chars={final_chars/1e8:.2f} 亿 (avg {final_chars/max(1,final_lines):.1f} chars/sent), "
        f"dups_removed={dup_dropped:,}, eval_filtered={total_leaked:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
