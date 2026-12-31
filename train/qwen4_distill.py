#!/usr/bin/env python3
"""Offline Qwen4-35B-A3B (MLX 4-bit) cross-tokenizer word-level distillation.

Two capabilities:
1. --mode probe:
   Sanity-check Qwen4-35B-A3B's raw continuation probabilities mapped onto our 32,768 Marisa
   Chinese lexical vocabulary on daily IME probe contexts (verifies zero chat/thinking bias
   and prints exact single-token vocab coverage).
2. --mode distill:
   Runs batched single-pass prefill of Qwen4-35B-A3B over curated high-value Chinese sentences
   from train.txt, aligns every IME Marisa token boundary to Qwen4's BPE token boundary,
   extracts exact Qwen4 conditional probabilities over all single-token IME words PLUS exact
   multi-token conditional probability for the ground-truth next IME word y_t from the same
   prefill pass, and writes compact memmapped sparse Top-K teacher targets (uint16 idx + fp16
   prob + fp16 tail_prob) for fast multi-epoch MicroImeGRU v2 distillation.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import marisa_trie
import mlx.core as mx
import mlx_lm
import numpy as np

def resolve_shard_token_dtype(shard_dir: Path, vocab_size: int = 0):
    meta_p = shard_dir / "shard_meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("id_dtype") == "uint32" or int(meta.get("vocab_size", 0)) > 65535:
            return np.uint32
    return np.uint32 if vocab_size > 65535 else np.uint16


DAILY_PROBES = [
    "", "我", "你", "我们", "大家",
    "今天", "明天", "昨天", "现在", "晚上", "周末",
    "今天天气", "我想", "你吃", "下班", "回家", "手机",
    "不好意思", "谢谢", "没有", "好的", "时间", "工作",
    "我们一起", "分析", "北京", "怎么", "为什么",
]


def build_ime_to_qwen_map(
    id_to_token: List[str],
    special_ids: Dict[str, int],
    tokenizer,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]]]:
    """Map every IME Marisa word ID to its Qwen4 BPE token IDs (identifying exact 1-token matches)."""
    special_set = set(special_ids.values())
    single_ime: List[int] = []
    single_qwen: List[int] = []
    ime_to_qwen_seq: Dict[int, List[int]] = {}

    for ime_id, tok in enumerate(id_to_token):
        if ime_id in special_set:
            if ime_id == special_ids.get("comma"):
                qids = tokenizer.encode("，", add_special_tokens=False)
                if qids:
                    ime_to_qwen_seq[ime_id] = [int(x) for x in qids]
                    if len(qids) == 1:
                        single_ime.append(ime_id)
                        single_qwen.append(int(qids[0]))
            continue
        qids = tokenizer.encode(tok, add_special_tokens=False)
        if not qids:
            continue
        ime_to_qwen_seq[ime_id] = [int(x) for x in qids]
        if len(qids) == 1:
            single_ime.append(ime_id)
            single_qwen.append(int(qids[0]))

    return (
        np.asarray(single_ime, dtype=np.uint32),
        np.asarray(single_qwen, dtype=np.int32),
        ime_to_qwen_seq,
    )


def align_sentence_to_qwen(
    ime_ids: List[int],
    ime_to_qwen_seq: Dict[int, List[int]],
    prefix_qids: List[int],
) -> Tuple[List[int], List[Tuple[int, int, int]]]:
    """Build exact Qwen token sequence concatenated per IME word so boundaries align 100%.

    Returns:
      q_tokens: prefix_qids + concat(ime_to_qwen_seq[w] for w in ime_ids)
      spans:    list of (target_ime_id, q_start_idx, q_len) for each IME position t=0..len(ime_ids)-1.
                The logit predicting q_tokens[q_start_idx] lives at position q_start_idx - 1.
    """
    q_tokens = list(prefix_qids)
    spans: List[Tuple[int, int, int]] = []
    for tid in ime_ids:
        sub = ime_to_qwen_seq.get(tid)
        if not sub:
            return [], []
        start = len(q_tokens)
        q_tokens.extend(sub)
        spans.append((tid, start, len(sub)))
    return q_tokens, spans


def run_probe(model, tokenizer, vocab_meta: dict, marisa_path: Path, prefix_text: str) -> None:
    trie = marisa_trie.Trie()
    trie.load(str(marisa_path))
    id_to_token = vocab_meta["id_to_token"]
    special_ids = vocab_meta["special_ids"]

    single_ime, single_qwen, ime_to_qwen = build_ime_to_qwen_map(id_to_token, special_ids, tokenizer)
    non_special = len(id_to_token) - len(special_ids) + 1
    by_len = collections.Counter(len(id_to_token[int(i)]) for i in single_ime)
    print(
        f"[qwen4_probe] single-token IME coverage: {len(single_ime)}/{non_special} "
        f"({100.0 * len(single_ime) / max(1, non_special):.1f}%) by_len={dict(sorted(by_len.items()))}"
    )

    q_gather = mx.array(single_qwen, dtype=mx.int32)
    comma_id = int(special_ids["comma"])
    prefix_qids = tokenizer.encode(prefix_text, add_special_tokens=False) if prefix_text else []
    if not prefix_qids:
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is not None:
            prefix_qids = [int(bos)]
        else:
            prefix_qids = tokenizer.encode("\n", add_special_tokens=False)
    print(f"[qwen4_probe] prefix_text={prefix_text!r} prefix_qids={prefix_qids}")

    t0 = time.time()
    for ctx in DAILY_PROBES:
        toks = fmm_segment(ctx, trie) if ctx else []
        ime_ids = [int(trie[t]) for t in toks]
        q_tokens = list(prefix_qids)
        for tid in ime_ids:
            q_tokens.extend(ime_to_qwen.get(tid, []))
        inp = mx.array([q_tokens], dtype=mx.int32)
        logits = model(inp)[0, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        ime_lp = np.asarray(logp[q_gather].tolist(), dtype=np.float32)
        # Hide comma for readability
        mask = single_ime != comma_id
        masked_lp = np.where(mask, ime_lp, -1e9)
        top8 = np.argpartition(-masked_lp, 8)[:8]
        top8 = top8[np.argsort(-masked_lp[top8])]
        items = [f"{id_to_token[int(single_ime[i])]}({masked_lp[i]:.2f})" for i in top8]
        print(f"  {ctx!r:10s} -> {', '.join(items)}")
    print(f"[qwen4_probe] {len(DAILY_PROBES)} probes finished in {time.time() - t0:.2f}s")


def run_distill(
    model,
    tokenizer,
    vocab_meta: dict,
    shard_dir: Path,
    out_dir: Path,
    prefix_text: str,
    max_sents: int,
    batch_size: int,
    topk: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
    pack_max_q: int = 224,
    extra_txt: Optional[Path] = None,
    extra_sents: int = 0,
    marisa_path: Optional[Path] = None,
) -> None:
    id_to_token = vocab_meta["id_to_token"]
    special_ids = vocab_meta["special_ids"]
    single_ime, single_qwen, ime_to_qwen = build_ime_to_qwen_map(id_to_token, special_ids, tokenizer)
    V = len(id_to_token)
    print(f"[qwen4_distill] mapped {len(single_ime)}/{V} single-token IME words to Qwen4 vocab")

    prefix_qids = tokenizer.encode(prefix_text, add_special_tokens=False) if prefix_text else []
    sep_qids = tokenizer.encode("。\n", add_special_tokens=False)
    if not prefix_qids:
        prefix_qids = list(sep_qids)
    assert len(prefix_qids) >= 1 and len(sep_qids) >= 1, "prefix_qids/sep_qids must be non-empty"

    shard_dtype = resolve_shard_token_dtype(shard_dir, V)
    kd_id_dtype = np.uint32 if V > 65535 else np.uint16
    kd_id_dtype_name = "uint32" if kd_id_dtype == np.uint32 else "uint16"
    tokens_mm = np.memmap(shard_dir / "train_tokens.bin", dtype=shard_dtype, mode="r")
    offsets_mm = np.memmap(shard_dir / "train_offsets.bin", dtype=np.uint64, mode="r")
    total_sents = max(0, len(offsets_mm) - 1)
    lengths = np.diff(offsets_mm)

    eligible = np.flatnonzero((lengths >= min_tokens) & (lengths <= max_tokens))
    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)
    # Stratified diversity filter: avoid duplicate leading 2-token prefixes saturating KD budget
    prefix_seen: Dict[Tuple[int, int], int] = {}
    selected_list: List[int] = []
    for sid in eligible:
        s0 = int(offsets_mm[int(sid)])
        e0 = int(offsets_mm[int(sid) + 1])
        t0 = int(tokens_mm[s0])
        t1 = int(tokens_mm[s0 + 1]) if (e0 - s0) >= 2 else 0
        key = (t0, t1)
        cnt = prefix_seen.get(key, 0)
        if cnt >= 24:
            continue
        prefix_seen[key] = cnt + 1
        selected_list.append(int(sid))
        if len(selected_list) >= max_sents:
            break
    selected_indices = np.asarray(selected_list, dtype=np.int64)
    print(
        f"[qwen4_distill] selected {len(selected_indices)}/{total_sents} stratified sentences "
        f"(len {min_tokens}..{max_tokens}), batch_rows={batch_size}, pack_max_q={pack_max_q}, topk={topk}, id_dtype={kd_id_dtype_name}",
        flush=True,
    )

    q_gather = mx.array(single_qwen, dtype=mx.int32)
    single_ime_arr = single_ime.astype(kd_id_dtype)
    single_ime_to_pos = {int(tid): idx for idx, tid in enumerate(single_ime_arr)}
    pad_q_id = int(getattr(tokenizer, "pad_token_id", None) or sep_qids[0])

    # Pre-pack randomly shuffled sentences into dense rows of <= pack_max_q Qwen tokens
    # (amortizing the 35B MoE weight bandwidth & prefix tokens across ~12-16 sentences/row!).
    packed_rows: List[Tuple[List[int], List[Tuple[List[int], List[Tuple[int, int, int]]]]]] = []
    cur_q: List[int] = list(prefix_qids)
    cur_sents: List[Tuple[List[int], List[Tuple[int, int, int]]]] = []

    selected_seqs: List[List[int]] = []
    for sid in selected_indices:
        s = int(offsets_mm[int(sid)])
        e = int(offsets_mm[int(sid) + 1])
        selected_seqs.append(tokens_mm[s:e].tolist())

    if extra_txt is not None and extra_txt.exists() and extra_sents > 0 and marisa_path is not None:
        etrie = marisa_trie.Trie()
        etrie.load(str(marisa_path))
        unk_id = int(special_ids["unk"])
        raw_extra = [ln.strip() for ln in extra_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng_extra = np.random.default_rng(seed + 101)
        order_e = rng_extra.permutation(len(raw_extra))
        extra_added = 0
        for idx_e in order_e.tolist():
            toks = fmm_segment(raw_extra[idx_e], etrie)
            if len(toks) < min_tokens or len(toks) > max_tokens or "<UNK>" in toks:
                continue
            ids_e = [int(etrie[t]) for t in toks]
            if unk_id in ids_e:
                continue
            selected_seqs.append(ids_e)
            extra_added += 1
            if extra_added >= extra_sents:
                break
        rng.shuffle(selected_seqs)
        print(
            f"[qwen4_distill] blended {extra_added} extra domain sentences from {extra_txt.name} "
            f"(total={len(selected_seqs)})",
            flush=True,
        )

    for ime_seq in selected_seqs:
        sub_q, rel_spans = align_sentence_to_qwen(ime_seq, ime_to_qwen, [])
        if not sub_q or not rel_spans or len(prefix_qids) + len(sub_q) + len(sep_qids) > pack_max_q:
            continue
        if cur_sents and len(cur_q) + len(sub_q) + len(sep_qids) > pack_max_q:
            packed_rows.append((cur_q, cur_sents))
            cur_q = list(prefix_qids)
            cur_sents = []
        base_off = len(cur_q)
        shifted_spans = [(tid, base_off + st, ql) for (tid, st, ql) in rel_spans]
        cur_q.extend(sub_q)
        cur_q.extend(sep_qids)
        cur_sents.append((ime_seq, shifted_spans))
    if cur_sents:
        packed_rows.append((cur_q, cur_sents))

    total_packed_sents = sum(len(rs) for _, rs in packed_rows)
    print(
        f"[qwen4_distill] packed {total_packed_sents} sents into {len(packed_rows)} rows "
        f"(avg {total_packed_sents / max(1, len(packed_rows)):.1f} sents/row)",
        flush=True,
    )

    def write_kd_meta(num_sents: int, total_toks: int, total_pos: int) -> dict:
        meta_obj = {
            "teacher_model": "Qwen4-35B-A3B",
            "vocab_size": V,
            "id_dtype": kd_id_dtype_name,
            "topk": topk,
            "num_sents": num_sents,
            "total_tokens": total_toks,
            "total_positions": total_pos,
            "single_token_ime_coverage": len(single_ime),
            "prefix_text": prefix_text,
        }
        with (out_dir / "kd_meta.json").open("w", encoding="utf-8") as mf:
            json.dump(meta_obj, mf, ensure_ascii=False, indent=2)
        return meta_obj

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_cursor = 0
    pos_cursor = 0
    written_sents = 0
    total_q_tokens = 0
    t_start = time.time()
    chunk_size = 512

    with contextlib.ExitStack() as stack:
        f_tok = stack.enter_context((out_dir / "kd_tokens.bin").open("wb"))
        f_off = stack.enter_context((out_dir / "kd_offsets.bin").open("wb"))
        f_poff = stack.enter_context((out_dir / "kd_pos_offsets.bin").open("wb"))
        f_ids = stack.enter_context((out_dir / "kd_topk_ids.bin").open("wb"))
        f_probs = stack.enter_context((out_dir / "kd_topk_probs.bin").open("wb"))
        f_tail = stack.enter_context((out_dir / "kd_tail_prob.bin").open("wb"))
        f_valid = stack.enter_context((out_dir / "kd_has_kd.bin").open("wb"))
        np.asarray([0], dtype=np.uint64).tofile(f_off)
        np.asarray([0], dtype=np.uint64).tofile(f_poff)
        for b_start in range(0, len(packed_rows), batch_size):
            batch = packed_rows[b_start : b_start + batch_size]
            B = len(batch)
            max_q = max(len(r[0]) for r in batch)
            inp_np = np.full((B, max_q), pad_q_id, dtype=np.int32)
            for i, (q, _) in enumerate(batch):
                inp_np[i, : len(q)] = q

            inp_mx = mx.array(inp_np, dtype=mx.int32)
            logits_mx = model(inp_mx)  # [B, max_q, Q_V]

            b_idx_list: List[int] = []
            t_idx_list: List[int] = []
            flat_sents: List[Tuple[List[int], int]] = []
            multi_info: List[Tuple[int, int, List[Tuple[int, int]]]] = []

            flat_p = 0
            for bi, (q_row, row_sents) in enumerate(batch):
                for ime_seq, spans in row_sents:
                    flat_sents.append((ime_seq, len(spans)))
                    for target_ime_id, q_start, q_len in spans:
                        b_idx_list.append(bi)
                        t_idx_list.append(q_start - 1)
                        if q_len > 1 or target_ime_id not in single_ime_to_pos:
                            sub_pairs = [
                                (q_start - 1 + j, q_row[q_start + j])
                                for j in range(q_len)
                            ]
                            multi_info.append((flat_p, target_ime_id, sub_pairs))
                        flat_p += 1

            N_bound = len(b_idx_list)
            top_local_chunks = []
            top_probs_chunks = []
            for c0 in range(0, N_bound, chunk_size):
                c1 = min(N_bound, c0 + chunk_size)
                b_arr = mx.array(b_idx_list[c0:c1], dtype=mx.int32)
                t_arr = mx.array(t_idx_list[c0:c1], dtype=mx.int32)
                bound_logits = logits_mx[b_arr, t_arr, :].astype(mx.float32)
                bound_lse = mx.logsumexp(bound_logits, axis=-1, keepdims=True)
                ime_p_mx = mx.exp(bound_logits[:, q_gather] - bound_lse)
                tl_mx = mx.argpartition(-ime_p_mx, kth=topk, axis=-1)[:, :topk]
                tp_mx = mx.take_along_axis(ime_p_mx, tl_mx, axis=-1)
                mx.eval(tl_mx, tp_mx)
                top_local_chunks.append(np.asarray(tl_mx.tolist(), dtype=np.int32))
                top_probs_chunks.append(np.asarray(tp_mx.tolist(), dtype=np.float32))

            top_local_np = np.concatenate(top_local_chunks, axis=0)
            top_probs_np = np.concatenate(top_probs_chunks, axis=0)
            top_ime_ids_np = single_ime_arr[top_local_np]

            multi_target_probs: Dict[int, Tuple[int, float]] = {}
            if multi_info:
                mb_list: List[int] = []
                mt_list: List[int] = []
                mq_list: List[int] = []
                for fp, _tid, sub_pairs in multi_info:
                    bi_sent = b_idx_list[fp]
                    for qp, qtok in sub_pairs:
                        mb_list.append(bi_sent)
                        mt_list.append(qp)
                        mq_list.append(qtok)
                sub_lp_all = []
                for c0 in range(0, len(mq_list), chunk_size):
                    c1 = min(len(mq_list), c0 + chunk_size)
                    mb_mx = mx.array(mb_list[c0:c1], dtype=mx.int32)
                    mt_mx = mx.array(mt_list[c0:c1], dtype=mx.int32)
                    mq_mx = mx.array(mq_list[c0:c1], dtype=mx.int32)
                    sub_logits = logits_mx[mb_mx, mt_mx, :].astype(mx.float32)
                    sub_lse = mx.logsumexp(sub_logits, axis=-1)
                    sub_lp = sub_logits[mx.arange(c1 - c0), mq_mx] - sub_lse
                    mx.eval(sub_lp)
                    sub_lp_all.append(np.asarray(sub_lp.tolist(), dtype=np.float32))
                sub_lp_np = np.concatenate(sub_lp_all, axis=0)
                cur = 0
                for fp, tid, sub_pairs in multi_info:
                    k_sub = len(sub_pairs)
                    lp_sum = float(np.sum(sub_lp_np[cur : cur + k_sub]))
                    cur += k_sub
                    if math.isfinite(lp_sum):
                        multi_target_probs[fp] = (tid, float(math.exp(max(-20.0, min(0.0, lp_sum)))))

            for fp, (tid, prob_val) in multi_target_probs.items():
                if prob_val <= 1e-6:
                    continue
                row_ids = top_ime_ids_np[fp]
                row_ps = top_probs_np[fp]
                matches = np.where(row_ids == tid)[0]
                if len(matches) > 0:
                    row_ps[matches[0]] = max(row_ps[matches[0]], prob_val)
                else:
                    min_i = int(np.argmin(row_ps))
                    if prob_val > row_ps[min_i]:
                        row_ids[min_i] = tid
                        row_ps[min_i] = prob_val

            prob_sum = np.sum(top_probs_np, axis=-1)
            over = prob_sum > 0.999
            if np.any(over):
                top_probs_np[over] *= (0.999 / prob_sum[over])[:, None]
                prob_sum[over] = 0.999
            tail_np = np.clip(1.0 - prob_sum, 1e-5, 1.0).astype(np.float16)
            valid_np = (prob_sum >= 0.05).astype(np.uint8)

            p_off = 0
            for ime_seq, n_pos in flat_sents:
                n_tok = len(ime_seq)
                np.asarray(ime_seq, dtype=kd_id_dtype).tofile(f_tok)
                tok_cursor += n_tok
                np.asarray([tok_cursor], dtype=np.uint64).tofile(f_off)

                top_ime_ids_np[p_off : p_off + n_pos].astype(kd_id_dtype).tofile(f_ids)
                top_probs_np[p_off : p_off + n_pos].astype(np.float16).tofile(f_probs)
                tail_np[p_off : p_off + n_pos].tofile(f_tail)
                valid_np[p_off : p_off + n_pos].tofile(f_valid)
                np.zeros((1, topk), dtype=kd_id_dtype).tofile(f_ids)
                np.zeros((1, topk), dtype=np.float16).tofile(f_probs)
                np.ones((1,), dtype=np.float16).tofile(f_tail)
                np.zeros((1,), dtype=np.uint8).tofile(f_valid)

                pos_cursor += n_pos + 1
                np.asarray([pos_cursor], dtype=np.uint64).tofile(f_poff)
                p_off += n_pos
                written_sents += 1

            total_q_tokens += sum(len(r[0]) for r in batch)
            del logits_mx
            mx.clear_cache()

            batch_idx = b_start // batch_size + 1
            if batch_idx % 10 == 0 or (b_start + batch_size) >= len(packed_rows):
                for f in (f_tok, f_off, f_poff, f_ids, f_probs, f_tail, f_valid):
                    f.flush()
                write_kd_meta(written_sents, tok_cursor, pos_cursor)
                elapsed = max(1e-6, time.time() - t_start)
                sps = written_sents / elapsed
                tps = total_q_tokens / elapsed
                eta_min = max(0, total_packed_sents - written_sents) / max(1e-3, sps) / 60.0
                print(
                    f"[qwen4_distill] sents={written_sents}/{total_packed_sents} "
                    f"pos={pos_cursor} speed={sps:.1f} sent/s ({tps:.0f} qtok/s) eta={eta_min:.1f}m",
                    flush=True,
                )

    meta = write_kd_meta(written_sents, tok_cursor, pos_cursor)
    print(f"[qwen4_distill] DONE -> {out_dir} ({json.dumps(meta, ensure_ascii=False)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B MLX Teacher Cross-Tokenizer Distillation")
    parser.add_argument("--mode", choices=["probe", "distill"], required=True)
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(
            Path.home() / "Documents/huggingface/models/mlx-community/Qwen4-35B-A3B-4bit-text"
        ),
    )
    parser.add_argument("--vocab-dir", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--prefix-text", type=str, default="\n")
    parser.add_argument("--max-sents", type=int, default=400000)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--pack-max-q", type=int, default=288)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--min-tokens", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=42)
    parser.add_argument("--extra-txt", type=Path, default=None)
    parser.add_argument("--extra-sents", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[qwen4] loading MLX model from {args.model_dir} ...", flush=True)
    try:
        model, tokenizer = mlx_lm.load(args.model_dir)
    except ValueError:
        import sys as _sys
        import types as _types
        import mlx.nn as _nn
        from transformers import AutoTokenizer

        for _p in Path.home().joinpath(".cache/uv/archive-v0").glob("*/PIL"):
            _sys.path.insert(0, str(_p.parent))
            break
        for _vp in Path.home().joinpath(".cache/uv/archive-v0").glob("*/mlx_vlm"):
            _pkg = _types.ModuleType("mlx_vlm")
            _pkg.__path__ = [str(_vp)]
            _sys.modules["mlx_vlm"] = _pkg
            break
        from mlx_vlm.models.qwen4_moe.config import TextConfig as _Qwen4TextCfg
        from mlx_vlm.models.qwen4_moe_text.qwen4_moe_text import Model as _Qwen4MoeTextModel

        _mdir = Path(args.model_dir)
        _cfg_raw = json.loads((_mdir / "config.json").read_text(encoding="utf-8"))
        _tcfg = _Qwen4TextCfg.from_dict(_cfg_raw.get("text_config", _cfg_raw))
        _vlm_mod = _Qwen4MoeTextModel(_tcfg)
        _weights = {}
        for _sf in sorted(_mdir.glob("*.safetensors")):
            _weights.update(mx.load(str(_sf)))
        _weights = _vlm_mod.sanitize(_weights)
        _qcfg = _cfg_raw.get("quantization") or _cfg_raw.get("quantization_config")
        if _qcfg:
            _nn.quantize(
                _vlm_mod,
                group_size=_qcfg["group_size"],
                bits=_qcfg["bits"],
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and f"{p}.scales" in _weights,
            )
        _vlm_mod.load_weights(list(_weights.items()), strict=True)
        del _weights
        mx.eval(_vlm_mod.parameters())
        tokenizer = AutoTokenizer.from_pretrained(str(_mdir))

        class _TextLogitsWrapper:
            def __init__(self, lm_mod):
                self._lm = lm_mod

            def __call__(self, inp):
                out = self._lm(inp)
                return getattr(out, "logits", out)

        model = _TextLogitsWrapper(_vlm_mod.language_model)
    print(f"[qwen4] loaded in {time.time() - t0:.1f}s", flush=True)

    with (args.vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)

    if args.mode == "probe":
        run_probe(model, tokenizer, vocab_meta, args.vocab_dir / "vocab.marisa", args.prefix_text)
    elif args.mode == "distill":
        assert args.shard_dir is not None and args.out_dir is not None
        run_distill(
            model,
            tokenizer,
            vocab_meta,
            args.shard_dir,
            args.out_dir,
            prefix_text=args.prefix_text,
            max_sents=args.max_sents,
            batch_size=args.batch_size,
            topk=args.topk,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            seed=args.seed,
            pack_max_q=args.pack_max_q,
            extra_txt=args.extra_txt,
            extra_sents=args.extra_sents,
            marisa_path=args.vocab_dir / "vocab.marisa",
        )


if __name__ == "__main__":
    main()
