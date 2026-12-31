#!/usr/bin/env python3
"""Step 2 (RIMELM03-Large):
1. Build 163,840-word Marisa Vocabulary (incorporating ~59K 3..4-char compounds, idioms, proper nouns,
   conversational phrases, S2T/T2S tables, and dedicated association utility head) from vocab_sample.txt.
2. Build Symmetric Multi-Schema Confusable Matrix [163840, 16] covering:
   - Slots 0..7: Stratified & Symmetric Exact Pinyin Homophones (up to 3 higher-freq + up to 5
     mid/lower-freq competitors so high-freq 1-char words like '时' explicitly contrast against
     '式'/'史'/'市'/'实', eliminating one-way 1-char homophone gradient bias!)
   - Slots 8..10: Double-Pinyin (Flypy 小鹤双拼 / ZRM 自然码) & QWERTY 1-edit touch-neighbor typos
   - Slots 11..13: T9 9-key numeric collisions
   - Slots 14..15: Flypy YinXing shape-code homographs & multi-syllable Pinyin initial abbreviations
3. Stream-tokenize 100% of train.txt (~100M+ sentences, ~1.3B+ tokens) across 14 CPU workers directly
   into memmapped uint32 train_tokens.bin + uint64 train_offsets.bin with < 1 GB peak RAM.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Deque, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import marisa_trie
import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAIN_DIR.parent
sys.path.insert(0, str(TRAIN_DIR))

from confusable_builder import build_or_load_confusable_table  # noqa: E402
from prepare_v3_data import (  # noqa: E402
    SPLIT_PENALTY,
    T9_TRANS,
    _init_worker,
    _tokenize_chunk,
    load_pinyin_and_shape_maps,
    viterbi_segment_ids,
)


def build_symmetric_multi_schema_confusables(
    vocab_dir: Path,
    out_path: Path,
    rime_dict_dirs: Sequence[Path],
    flypy_shape_dict: Optional[Path],
    k_neg: int = 16,
) -> np.ndarray:
    """Build [V, 16] symmetric multi-schema confusable matrix."""
    t0 = time.time()
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    V = int(vocab_meta["vocab_size"])
    pad_id = int(vocab_meta["special_ids"]["pad"])
    special_set = set(int(v) for v in vocab_meta["special_ids"].values())
    ulogp = np.load(vocab_dir / "unigram_logp.npy").astype(np.float32)

    # 1. Build 8-way QWERTY touch + Double-Pinyin confusables aligned to this new V vocabulary
    base_k8 = build_or_load_confusable_table(vocab_dir, rime_dict_dirs, k_neg=8)

    # 2. Extract exact Pinyin, T9, Initial-Abbrev, and YinXing shape buckets
    word_pinyins, word_shapes = load_pinyin_and_shape_maps(vocab_meta, rime_dict_dirs, flypy_shape_dict)

    py_buckets: Dict[str, List[int]] = collections.defaultdict(list)
    t9_buckets: Dict[str, List[int]] = collections.defaultdict(list)
    abbrev_buckets: Dict[str, List[int]] = collections.defaultdict(list)
    shape_buckets: Dict[str, List[int]] = collections.defaultdict(list)

    for tid, py_set in word_pinyins.items():
        for py_spaced in py_set:
            syls = py_spaced.split()
            joined = "".join(syls)
            py_buckets[py_spaced].append(tid)
            t9_code = joined.translate(T9_TRANS)
            if len(t9_code) >= 2:
                t9_buckets[t9_code].append(tid)
            if len(syls) >= 2:
                abbrev = "".join(s[0] for s in syls)
                abbrev_buckets[abbrev].append(tid)

    for tid, sh_set in word_shapes.items():
        for sc in sh_set:
            shape_buckets[sc].append(tid)

    # Keep up to 48 candidates per Pinyin bucket so mid-frequency homophones ('式', '史', '市') are retained!
    for py_k, arr in py_buckets.items():
        uniq = sorted(set(arr), key=lambda i: float(ulogp[i]), reverse=True)
        py_buckets[py_k] = uniq[:48]
    for bmap in (t9_buckets, abbrev_buckets, shape_buckets):
        for k, arr in bmap.items():
            uniq = sorted(set(arr), key=lambda i: float(ulogp[i]), reverse=True)
            bmap[k] = uniq[:24]

    out = np.full((V, k_neg), pad_id, dtype=np.int32)
    for tid in range(V):
        if tid in special_set:
            continue
        cands: List[int] = []
        seen: Set[int] = {tid, pad_id}
        my_u = float(ulogp[tid])

        # (A) Up to 8 Stratified & Symmetric Exact Pinyin Homophones:
        #     - Up to 3 higher-unigram homophones (most frequent distractors)
        #     - Up to 5 next-ranked lower/mid-unigram homophones (so high-freq 1-char words like
        #       '时' explicitly push against '实', '市', '世', '式', '识', '史'!)
        higher_py: List[int] = []
        lower_py: List[int] = []
        for py in word_pinyins.get(tid, ()):
            for c in py_buckets.get(py, ()):
                if c in seen:
                    continue
                if float(ulogp[c]) > my_u:
                    if c not in higher_py:
                        higher_py.append(c)
                else:
                    if c not in lower_py:
                        lower_py.append(c)

        higher_py.sort(key=lambda i: float(ulogp[i]), reverse=True)
        lower_py.sort(key=lambda i: float(ulogp[i]), reverse=True)

        take_hi = higher_py[:3]
        rem_py_budget = 8 - len(take_hi)
        take_lo = lower_py[:rem_py_budget]
        if len(take_hi) + len(take_lo) < 8 and len(higher_py) > len(take_hi):
            extra_hi = higher_py[len(take_hi) : 8 - len(take_lo)]
            take_hi.extend(extra_hi)

        for c in take_hi + take_lo:
            if c not in seen:
                seen.add(c)
                cands.append(c)

        # (B) Double-Pinyin & QWERTY Touch-Neighbor Typos (up to slot 11)
        for c in base_k8[tid].tolist():
            c = int(c)
            if c not in seen and c not in special_set:
                seen.add(c)
                cands.append(c)
                if len(cands) >= 11:
                    break

        # (C) T9 9-Key Numeric Collisions (up to slot 14)
        for py in word_pinyins.get(tid, ()):
            t9_code = py.replace(" ", "").translate(T9_TRANS)
            for c in t9_buckets.get(t9_code, ()):
                if c not in seen:
                    seen.add(c)
                    cands.append(c)
                    if len(cands) >= 14:
                        break

        # (D) Flypy YinXing Shape Homographs & Pinyin Initial Abbreviations (up to k_neg=16)
        for sc in word_shapes.get(tid, ()):
            for c in shape_buckets.get(sc, ()):
                if c not in seen:
                    seen.add(c)
                    cands.append(c)
                    if len(cands) >= k_neg:
                        break

        if len(cands) < k_neg:
            for py in word_pinyins.get(tid, ()):
                syls = py.split()
                if len(syls) >= 2:
                    ab = "".join(s[0] for s in syls)
                    for c in abbrev_buckets.get(ab, ()):
                        if c not in seen:
                            seen.add(c)
                            cands.append(c)
                            if len(cands) >= k_neg:
                                break

        # Ensure cands[0] is always the highest-unigram distractor for whole-sentence flip corruption
        if len(cands) >= 2:
            best_j = max(range(len(cands[:k_neg])), key=lambda j: float(ulogp[cands[j]]))
            if best_j != 0:
                cands[0], cands[best_j] = cands[best_j], cands[0]

        for j, c in enumerate(cands[:k_neg]):
            out[tid, j] = c

    np.save(out_path, out)
    covered = int(np.sum(np.any(out != pad_id, axis=-1)))
    print(
        f"[confusables_v3_k{k_neg}] saved {out.shape} to {out_path} in {time.time()-t0:.1f}s, "
        f"active_words={covered:,}/{V:,}",
        flush=True,
    )

    # Log sanity check on 时/式/史 and 影像/影响
    id_to_tok = vocab_meta["id_to_token"]
    tok_to_id = {t: i for i, t in enumerate(id_to_tok)}
    for w in ("时", "式", "史", "影像", "影响"):
        if w in tok_to_id:
            tid = tok_to_id[w]
            negs = [id_to_tok[int(x)] for x in out[tid] if int(x) != pad_id]
            print(f"  [conf_probe] {w} (id={tid}) -> {negs}", flush=True)
    return out


def iter_file_line_chunks(path: Path, chunk_size: int = 32000) -> Iterator[List[str]]:
    buf: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            buf.append(ln)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def stream_build_viterbi_shards(
    train_file: Path,
    val_file: Path,
    vocab_dir: Path,
    out_shard_dir: Path,
    num_workers: int = 14,
) -> None:
    """Stream-tokenize 100M+ lines directly to memmapped binary files with < 1 GB peak RAM."""
    out_shard_dir.mkdir(parents=True, exist_ok=True)
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    unk_id = int(vocab_meta["special_ids"]["unk"])
    marisa_path = str(vocab_dir / "vocab.marisa")
    logp_path = str(vocab_dir / "unigram_logp.npy")

    trie = marisa_trie.Trie()
    trie.load(marisa_path)
    ulogp = np.load(logp_path).astype(np.float32)
    id_to_tok = vocab_meta["id_to_token"]
    for probe in [
        "你好意思吗",
        "你好像瘦了",
        "我们讨论下一步计划",
        "原来是联合舰队毁灭时的影像",
        "以为再也看不见明日的阳光",
        "需要从长计议",
    ]:
        seg = [id_to_tok[i] for i in viterbi_segment_ids(probe, trie, ulogp, unk_id)]
        print(f"  [viterbi_probe] {probe} -> {' | '.join(seg)}", flush=True)

    tok_tmp = out_shard_dir / "train_tokens.bin.part"
    off_tmp = out_shard_dir / "train_offsets.bin.part"
    tok_dst = out_shard_dir / "train_tokens.bin"
    off_dst = out_shard_dir / "train_offsets.bin"

    t0 = time.time()
    total_sents = 0
    total_tokens = 0
    cur_offset = np.uint64(0)

    with tok_tmp.open("wb") as f_tok, off_tmp.open("wb") as f_off:
        f_off.write(np.array([0], dtype=np.uint64).tobytes())
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(marisa_path, logp_path, unk_id),
        ) as ex:
            chunk_it = iter_file_line_chunks(train_file, chunk_size=30000)
            inflight: Deque[concurrent.futures.Future] = collections.deque()
            max_inflight = num_workers * 2
            exhausted = False
            chunks_done = 0

            while not exhausted or inflight:
                while not exhausted and len(inflight) < max_inflight:
                    try:
                        ch = next(chunk_it)
                        inflight.append(ex.submit(_tokenize_chunk, ch))
                    except StopIteration:
                        exhausted = True
                        break
                if not inflight:
                    break
                tids, lens = inflight.popleft().result()
                chunks_done += 1
                if len(lens) > 0:
                    f_tok.write(tids.tobytes())
                    csum = np.cumsum(lens.astype(np.uint64)) + cur_offset
                    cur_offset = csum[-1]
                    f_off.write(csum.tobytes())
                    total_sents += int(len(lens))
                    total_tokens += int(len(tids))
                if chunks_done % 150 == 0:
                    dt = max(0.1, time.time() - t0)
                    print(
                        f"  [shards] sents={total_sents:,} tokens={total_tokens/1e8:.2f} 亿 "
                        f"({total_tokens/dt/1e6:.2f}M tok/s, {dt:.1f}s)",
                        flush=True,
                    )

    tok_tmp.replace(tok_dst)
    off_tmp.replace(off_dst)
    print(
        f"[shards_large] wrote train shards: {total_sents:,} sents, "
        f"{total_tokens:,} tokens ({total_tokens/1e8:.3f} 亿) in {time.time()-t0:.1f}s",
        flush=True,
    )

    with val_file.open("r", encoding="utf-8", errors="ignore") as f:
        val_lines = [ln for ln in f if len(ln.strip()) >= 2]
    _init_worker(marisa_path, logp_path, unk_id)
    val_tokens, val_lens = _tokenize_chunk(val_lines)
    val_offsets = np.zeros((len(val_lens) + 1,), dtype=np.uint64)
    np.cumsum(val_lens.astype(np.uint64), out=val_offsets[1:])
    val_tokens.tofile(out_shard_dir / "val_tokens.bin")
    val_offsets.tofile(out_shard_dir / "val_offsets.bin")

    with (out_shard_dir / "shard_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "id_dtype": "uint32",
                "vocab_size": int(vocab_meta["vocab_size"]),
                "tokenizer": "viterbi_unigram",
                "split_penalty": SPLIT_PENALTY,
                "train_sents": total_sents,
                "train_tokens": total_tokens,
                "val_sents": int(len(val_lens)),
                "val_tokens": int(len(val_tokens)),
            },
            f,
            indent=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work_large")
    parser.add_argument("--vocab-size", type=int, default=163840)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    work_dir: Path = args.work_dir
    corpus_dir = work_dir / "corpus"
    vocab_dir = work_dir / "vocab"
    shard_dir = work_dir / "shards_viterbi"

    rime_dicts = [
        p
        for p in [
            REPO_ROOT / "data/raw/rime_dicts",
            REPO_ROOT.parent / "wanxiang-mini/dicts",
            REPO_ROOT.parent / "rime-ice/cn_dicts",
        ]
        if p.exists()
    ]
    opencc_dir = REPO_ROOT / "data/raw/opencc"
    flypy_dict = REPO_ROOT.parent / "flypy/flypy.dict.yaml"

    # 1. Build 163,840 Marisa vocabulary if not already built
    if not (vocab_dir / "vocab.marisa").exists() or not (vocab_dir / "vocab_meta.json").exists():
        sample_txt = corpus_dir / "vocab_sample.txt"
        if not sample_txt.exists():
            sample_txt = corpus_dir / "train.txt"
        cmd = [
            sys.executable,
            str(TRAIN_DIR / "build_vocab.py"),
            "--train-txt",
            str(sample_txt),
            "--vocab-size",
            str(args.vocab_size),
            "--single-char-budget",
            "8600",
            "--two-char-budget",
            "96000",
            "--min-corpus-count-2",
            "4",
            "--min-corpus-count-34",
            "5",
            "--s2t-max-phrases",
            "4096",
            "--opencc-dir",
            str(opencc_dir),
            "--workers",
            str(args.workers),
            "--out-dir",
            str(vocab_dir),
        ]
        for rd in rime_dicts:
            cmd.extend(["--rime-dict-dir", str(rd)])
        print(f"[step2] building {args.vocab_size:,}-word Marisa vocabulary...", flush=True)
        subprocess.run(cmd, check=True)

    # 2. Build symmetric [163840, 16] multi-schema confusable matrix
    conf_path = work_dir / "confusables_v3_k16.npy"
    if not conf_path.exists():
        build_symmetric_multi_schema_confusables(
            vocab_dir,
            conf_path,
            rime_dicts,
            flypy_dict if flypy_dict.exists() else None,
            k_neg=16,
        )

    # 3. Stream-tokenize full multi-domain train.txt -> memmapped Viterbi shards
    if not (shard_dir / "shard_meta.json").exists():
        stream_build_viterbi_shards(
            corpus_dir / "train.txt",
            corpus_dir / "val.txt",
            vocab_dir,
            shard_dir,
            num_workers=args.workers,
        )


if __name__ == "__main__":
    main()
