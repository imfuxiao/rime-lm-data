#!/usr/bin/env python3
"""Step 1 (RIMELM03):
1. Viterbi Max-Likelihood Boundary-Clean Tokenization (fixing all greedy FMM boundary bugs
   such as '你好|意思', '你好|像', '讨论下|一步') over the 131,072 Marisa vocabulary.
2. Multi-Schema Confusable Table [131072, 12] covering:
   - 26-key Full Pinyin exact homophones & untoned collisions
   - Double Pinyin (Flypy 小鹤双拼 & ZRM 自然码) + QWERTY 1-edit touch-neighbor typos
   - T9 9-key numeric collisions (22233344455566677778889999)
   - Flypy YinXing (小鹤音形) & Shape-code homograph collisions
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import marisa_trie
import numpy as np

T9_TRANS = str.maketrans("abcdefghijklmnopqrstuvwxyz", "22233344455566677778889999")
SPLIT_PENALTY = 0.35  # Gentle per-token penalty preserving valid multi-char words while fixing equal-count boundaries
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def extract_cjk_clauses(text: str) -> Tuple[str, List[str]]:
    """Return (full_joined_cjk, list_of_cjk_clauses) for strict zero-leakage filtering."""
    clauses = _CJK_RE.findall(text)
    if not clauses:
        return "", []
    return "".join(clauses), clauses


def build_eval_blocklist(
    eval_txt_files: Sequence[Path],
    ab_bench_tsv_files: Sequence[Path],
) -> Tuple[Set[str], List[str]]:
    """Build strict anti-leakage CJK blocklist from val.txt, test_spoken.txt, and ab_bench_cases.tsv."""
    exact_block: Set[str] = set()
    long_substrings: Set[str] = set()

    for p in eval_txt_files:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                full_cjk, clauses = extract_cjk_clauses(ln)
                if len(full_cjk) >= 2:
                    exact_block.add(full_cjk)
                for c in clauses:
                    if len(c) >= 4:
                        exact_block.add(c)

    for tsv in ab_bench_tsv_files:
        if not tsv.exists():
            continue
        with tsv.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                parts = ln.rstrip("\r\n").split("\t")
                # ab_bench_cases.tsv columns: kind[0], suite[1], schema[2], context[3], input[4], expected[5], extra[6]
                ctx_str = parts[3].strip() if len(parts) > 3 else ""
                exp_str = parts[5].strip() if len(parts) > 5 else ""
                ext_str = parts[6].strip() if len(parts) > 6 else ""
                for cand in (exp_str, ctx_str, ctx_str + exp_str, ext_str):
                    full_cjk, clauses = extract_cjk_clauses(cand)
                    if len(full_cjk) >= 2:
                        exact_block.add(full_cjk)
                    if len(full_cjk) >= 7:
                        long_substrings.add(full_cjk)
                    for c in clauses:
                        if len(c) >= 4:
                            exact_block.add(c)
                        if len(c) >= 7:
                            long_substrings.add(c)

    sorted_subs = sorted(long_substrings, key=len, reverse=True)
    print(
        f"[anti_leakage] loaded {len(exact_block):,} exact CJK eval strings & "
        f"{len(sorted_subs):,} >=7-char eval substrings into strict training blocklist"
    )
    return exact_block, sorted_subs

_G_TRIE: Optional[marisa_trie.Trie] = None
_G_LOGP: Optional[np.ndarray] = None
_G_UNK_ID: int = 13


def _init_worker(marisa_path: str, logp_path: str, unk_id: int) -> None:
    global _G_TRIE, _G_LOGP, _G_UNK_ID
    t = marisa_trie.Trie()
    t.load(marisa_path)
    _G_TRIE = t
    _G_LOGP = np.load(logp_path).astype(np.float32)
    _G_UNK_ID = unk_id


def viterbi_segment_ids(text: str, trie: marisa_trie.Trie, ulogp: np.ndarray, unk_id: int) -> List[int]:
    """Exact O(N) Viterbi Unigram DP segmentation over marisa::Trie prefixes."""
    n = len(text)
    if n == 0:
        return []
    dp_score = [-1e18] * (n + 1)
    dp_prev = [0] * (n + 1)
    dp_tid = [unk_id] * (n + 1)
    dp_score[0] = 0.0

    for i in range(n):
        base = dp_score[i]
        if base <= -1e17:
            continue
        sub = text[i : min(n, i + 12)]
        prefixes = trie.prefixes(sub)
        if prefixes:
            for p in prefixes:
                L = len(p)
                tid = trie[p]
                sc = base + float(ulogp[tid]) - SPLIT_PENALTY
                if sc > dp_score[i + L]:
                    dp_score[i + L] = sc
                    dp_prev[i + L] = i
                    dp_tid[i + L] = tid
        else:
            # Single-char OOV fallback (skip ASCII whitespace, keep CJK as unk_id)
            ch = text[i]
            sc = base - 16.0 - SPLIT_PENALTY
            if sc > dp_score[i + 1]:
                dp_score[i + 1] = sc
                dp_prev[i + 1] = i
                dp_tid[i + 1] = -1 if ch.isspace() else unk_id

    out: List[int] = []
    cur = n
    while cur > 0:
        tid = dp_tid[cur]
        if tid >= 0:
            out.append(tid)
        cur = dp_prev[cur]
    out.reverse()
    return out


def _tokenize_chunk(lines: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    assert _G_TRIE is not None and _G_LOGP is not None
    trie = _G_TRIE
    ulogp = _G_LOGP
    unk_id = _G_UNK_ID
    all_ids: List[int] = []
    lengths: List[int] = []
    for raw in lines:
        s = raw.strip()
        if len(s) < 2:
            continue
        ids = viterbi_segment_ids(s, trie, ulogp, unk_id)
        if 2 <= len(ids) <= 96:
            all_ids.extend(ids)
            lengths.append(len(ids))
    return np.asarray(all_ids, dtype=np.uint32), np.asarray(lengths, dtype=np.uint32)


def load_pinyin_and_shape_maps(
    vocab_meta: dict,
    rime_dict_dirs: Sequence[Path],
    flypy_shape_dict: Optional[Path],
) -> Tuple[Dict[int, Set[str]], Dict[int, Set[str]]]:
    """Extract untoned syllable strings and shape codes for vocabulary words."""
    id_to_token: List[str] = vocab_meta["id_to_token"]
    tok_to_id = {tok: i for i, tok in enumerate(id_to_token)}
    special_set = set(vocab_meta["special_ids"].values())

    word_pinyins: Dict[int, Set[str]] = collections.defaultdict(set)
    char_pinyins: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    syl_clean = re.compile(r"[^a-z]")

    dict_files: List[Path] = []
    for d in rime_dict_dirs:
        if d.is_file():
            dict_files.append(d)
        elif d.is_dir():
            dict_files.extend(sorted(d.glob("*.dict.yaml")))

    for df in dict_files:
        in_body = False
        try:
            with df.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not in_body:
                        if s == "...":
                            in_body = True
                        continue
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split("\t")
                    if len(parts) < 2:
                        continue
                    word = parts[0].strip()
                    code_raw = parts[1].strip().lower()
                    wt = 1
                    if len(parts) >= 3:
                        try:
                            wt = int(float(parts[2].strip().rstrip("%")))
                        except ValueError:
                            wt = 1
                    syls = [syl_clean.sub("", x) for x in code_raw.split() if x]
                    syls = [x for x in syls if x]
                    if not syls:
                        continue
                    if len(word) == 1 and len(syls) == 1:
                        char_pinyins[word].append((syls[0], wt))
                    tid = tok_to_id.get(word)
                    if tid is not None and tid not in special_set and len(syls) == len(word):
                        word_pinyins[tid].add(" ".join(syls))
        except OSError:
            continue

    best_char_py: Dict[str, str] = {}
    for ch, items in char_pinyins.items():
        items.sort(key=lambda x: x[1], reverse=True)
        best_char_py[ch] = items[0][0]

    for tid, tok in enumerate(id_to_token):
        if tid in special_set or tid in word_pinyins:
            continue
        if all(c in best_char_py for c in tok):
            word_pinyins[tid].add(" ".join(best_char_py[c] for c in tok))

    word_shapes: Dict[int, Set[str]] = collections.defaultdict(set)
    if flypy_shape_dict and flypy_shape_dict.exists():
        in_body = False
        with flypy_shape_dict.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not in_body:
                    if s == "...":
                        in_body = True
                    continue
                if not s or s.startswith("#"):
                    continue
                parts = s.split("\t")
                if len(parts) >= 2:
                    tid = tok_to_id.get(parts[0].strip())
                    code = parts[1].strip().lower()
                    if tid is not None and tid not in special_set and 1 <= len(code) <= 4:
                        word_shapes[tid].add(code)

    return word_pinyins, word_shapes


def build_multi_schema_confusables(
    vocab_dir: Path,
    out_path: Path,
    rime_dict_dirs: Sequence[Path],
    flypy_shape_dict: Optional[Path],
    k_neg: int = 12,
) -> np.ndarray:
    """Build [V, 12] confusable matrix combining existing k8 (26-key/Flypy/ZRM/touch) + T9 + YinXing."""
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    V = int(vocab_meta["vocab_size"])
    pad_id = int(vocab_meta["special_ids"]["pad"])
    special_set = set(vocab_meta["special_ids"].values())
    ulogp = np.load(vocab_dir / "unigram_logp.npy")

    base_k8_path = vocab_dir / "confusables_k8.npy"
    base_k8 = np.load(base_k8_path) if base_k8_path.exists() else None

    word_pinyins, word_shapes = load_pinyin_and_shape_maps(vocab_meta, rime_dict_dirs, flypy_shape_dict)

    t9_buckets: Dict[str, List[int]] = collections.defaultdict(list)
    py_buckets: Dict[str, List[int]] = collections.defaultdict(list)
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

    # Sort each bucket by descending unigram frequency so hardest/most frequent distractors come first
    for bmap in (py_buckets, t9_buckets, abbrev_buckets, shape_buckets):
        for k, arr in bmap.items():
            uniq = sorted(set(arr), key=lambda i: float(ulogp[i]), reverse=True)
            bmap[k] = uniq[:24]

    out = np.full((V, k_neg), pad_id, dtype=np.int32)
    for tid in range(V):
        if tid in special_set:
            continue
        cands: List[int] = []
        seen: Set[int] = {tid, pad_id}

        # 1. Exact homophones (highest priority)
        for py in word_pinyins.get(tid, ()):
            for c in py_buckets.get(py, ()):
                if c not in seen:
                    seen.add(c)
                    cands.append(c)
                    if len(cands) >= 4:
                        break

        # 2. Existing QWERTY touch / Double-Pinyin confusables
        if base_k8 is not None:
            for c in base_k8[tid].tolist():
                c = int(c)
                if c not in seen and c not in special_set:
                    seen.add(c)
                    cands.append(c)
                    if len(cands) >= 7:
                        break

        # 3. T9 9-key numeric collisions
        for py in word_pinyins.get(tid, ()):
            t9_code = py.replace(" ", "").translate(T9_TRANS)
            for c in t9_buckets.get(t9_code, ()):
                if c not in seen:
                    seen.add(c)
                    cands.append(c)
                    if len(cands) >= 10:
                        break

        # 4. Shape / YinXing homographs & Pinyin Initial Abbreviations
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

        for j, c in enumerate(cands[:k_neg]):
            out[tid, j] = c

    np.save(out_path, out)
    covered = int(np.sum(np.any(out != pad_id, axis=-1)))
    print(f"[confusables_v3] saved {out.shape} to {out_path}, active_words={covered}/{V}")
    return out


def build_viterbi_shards(
    corpus_files: Sequence[Tuple[Path, int]],
    val_file: Path,
    vocab_dir: Path,
    out_shard_dir: Path,
    eval_block_set: Optional[Set[str]] = None,
    eval_long_subs: Optional[Sequence[str]] = None,
    num_workers: int = 12,
) -> None:
    out_shard_dir.mkdir(parents=True, exist_ok=True)
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    unk_id = int(vocab_meta["special_ids"]["unk"])
    marisa_path = str(vocab_dir / "vocab.marisa")
    logp_path = str(vocab_dir / "unigram_logp.npy")

    # Sanity-check boundary repairs before tokenizing millions of lines
    trie = marisa_trie.Trie()
    trie.load(marisa_path)
    ulogp = np.load(logp_path).astype(np.float32)
    id_to_tok = vocab_meta["id_to_token"]
    for probe in ["你好意思吗", "你好像瘦了", "我们讨论下一步计划", "他们今天去医院看病"]:
        seg = [id_to_tok[i] for i in viterbi_segment_ids(probe, trie, ulogp, unk_id)]
        print(f"  [viterbi_probe] {probe} -> {' | '.join(seg)}")

    block_set = eval_block_set or set()
    # Fast 7-char prefix index for O(L) substring leak detection across 18M lines!
    sub7_map: Dict[str, List[str]] = collections.defaultdict(list)
    for sub in (eval_long_subs or ()):
        if len(sub) >= 7:
            sub7_map[sub[:7]].append(sub)
    has_sub7 = len(sub7_map) > 0

    def _is_leaked(line_str: str) -> bool:
        full_cjk, clauses = extract_cjk_clauses(line_str)
        if not full_cjk:
            return False
        if full_cjk in block_set:
            return True
        for c in clauses:
            if len(c) >= 4 and c in block_set:
                return True
        if has_sub7 and len(full_cjk) >= 7:
            limit = len(full_cjk) - 6
            for i in range(limit):
                k7 = full_cjk[i : i + 7]
                if k7 in sub7_map:
                    for cand_sub in sub7_map[k7]:
                        if full_cjk.startswith(cand_sub, i):
                            return True
        return False

    # Sample balanced high-quality lines across spoken & general multi-domain corpora with zero leakage!
    rng = np.random.default_rng(2026)
    selected_lines: List[str] = []
    blocked_count = 0
    for path, max_lines in corpus_files:
        if not path.exists():
            continue
        t0 = time.time()
        lines: List[str] = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if len(s) < 3:
                    continue
                if _is_leaked(s):
                    blocked_count += 1
                    continue
                lines.append(s)
        if max_lines > 0 and len(lines) > max_lines:
            idx = rng.choice(len(lines), size=max_lines, replace=False)
            idx.sort()
            lines = [lines[int(i)] for i in idx]
        selected_lines.extend(lines)
        print(
            f"[shards_v3] loaded {len(lines):,} clean lines from {path} "
            f"(filtered_eval_overlap={blocked_count:,}, {time.time()-t0:.1f}s)",
            flush=True,
        )

    rng.shuffle(selected_lines)
    print(f"[shards_v3] tokenizing {len(selected_lines):,} training lines across {num_workers} workers...", flush=True)

    t0 = time.time()
    chunk_size = 25000
    chunks = [selected_lines[i : i + chunk_size] for i in range(0, len(selected_lines), chunk_size)]

    tok_parts: List[np.ndarray] = []
    len_parts: List[np.ndarray] = []
    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(marisa_path, logp_path, unk_id),
    ) as ex:
        for tids, lens in ex.map(_tokenize_chunk, chunks):
            if len(lens) > 0:
                tok_parts.append(tids)
                len_parts.append(lens)

    train_tokens = np.concatenate(tok_parts)
    train_lens = np.concatenate(len_parts).astype(np.uint64)
    train_offsets = np.zeros((len(train_lens) + 1,), dtype=np.uint64)
    np.cumsum(train_lens, out=train_offsets[1:])

    train_tokens.tofile(out_shard_dir / "train_tokens.bin")
    train_offsets.tofile(out_shard_dir / "train_offsets.bin")
    print(
        f"[shards_v3] wrote train shards: {len(train_lens):,} sents, "
        f"{len(train_tokens):,} tokens in {time.time()-t0:.1f}s"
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
                "tokenizer": "viterbi_unigram",
                "split_penalty": SPLIT_PENALTY,
                "train_sents": int(len(train_lens)),
                "train_tokens": int(len(train_tokens)),
                "val_sents": int(len(val_lens)),
                "val_tokens": int(len(val_tokens)),
            },
            f,
            indent=2,
        )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vocab-dir",
        type=Path,
        default=repo_root / "work_large/vocab",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "work_large",
    )
    parser.add_argument("--max-general-lines", type=int, default=17500000)
    parser.add_argument("--max-spoken-lines", type=int, default=1350000)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--skip-confusables", action="store_true")
    parser.add_argument(
        "--ab-bench-tsv",
        type=Path,
        default=repo_root / "eval/ab_bench_cases.tsv",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rime_dicts = [
        p
        for p in [
            repo_root / "data/raw/rime_dicts",
            repo_root.parent / "wanxiang-mini/dicts",
            repo_root.parent / "rime-ice/cn_dicts",
        ]
        if p.exists()
    ]
    flypy_dict = repo_root.parent / "flypy/flypy.dict.yaml"

    if not args.skip_confusables or not (args.out_dir / "confusables_v3_k12.npy").exists():
        build_multi_schema_confusables(
            args.vocab_dir,
            args.out_dir / "confusables_v3_k12.npy",
            rime_dicts,
            flypy_dict,
            k_neg=12,
        )

    val_file = repo_root / "eval/val.txt"
    eval_txts = [
        val_file,
        repo_root / "eval/test_spoken.txt",
    ]
    ab_tsvs = [args.ab_bench_tsv]
    block_set, long_subs = build_eval_blocklist(eval_txts, ab_tsvs)

    corpus_sources = [
        (repo_root / "work_large/corpus/train.txt", args.max_general_lines),
    ]
    build_viterbi_shards(
        corpus_sources,
        val_file,
        args.vocab_dir,
        args.out_dir / "shards_viterbi",
        eval_block_set=block_set,
        eval_long_subs=long_subs,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
