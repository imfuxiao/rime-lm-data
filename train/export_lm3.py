#!/usr/bin/env python3
"""Step 3 (Pure Neural RIMELM03 Export):
1. Pack 64B-aligned Hot-Prefix `lm.bin` (`RIMELM03`) matching C++ `lm3_format.h` (`Lm3ModelHeader`, 256B)
   with ZERO static N-gram residual or phrase-association tables (~92.8 MB pure neural model).
2. Run offline spoken evaluation + bidirectional lookahead probes, and write C++ golden vectors.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import marisa_trie
import mlx.core as mx
import numpy as np

from model_v3_mlx import UniversalMatFormerLm3, precompute_rope_cos_sin
from prepare_v3_data import SPLIT_PENALTY, viterbi_segment_ids

LM3_MAGIC = b"RIMELM03"
LM3_VERSION = 3
LM3_ENDIAN = 0x01020304

FLAG_SELF_NORMALIZED = 1 << 0
FLAG_HAS_S2T_TABLE = 1 << 1
FLAG_HAS_ASSOC_UTILITY = 1 << 2
FLAG_HAS_SPAN_LOOKAHEAD = 1 << 5
FLAG_HAS_MATFORMER_TIER1 = 1 << 6
FLAG_HAS_PLE_TABLE = 1 << 7

# Exact 256-byte Lm3ModelHeader format matching C++ lm3_format.h
HEADER_V3_FMT = "<8sIIII12I10I4f13Q24s"
assert struct.calcsize(HEADER_V3_FMT) == 256

RANKER_WEIGHTS_FMT = "<16f"
assert struct.calcsize(RANKER_WEIGHTS_FMT) == 64


def pad64(buf: bytearray) -> None:
    rem = len(buf) & 63
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def quantize_per_row_int8(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=-1)
    scale_fp16 = np.where(max_abs < 1e-12, 0.0, np.maximum(max_abs / 127.0, 1e-7)).astype(np.float16)
    scale_f32 = scale_fp16.astype(np.float32)[:, None]
    safe = np.where(scale_f32 > 0.0, scale_f32, 1.0)
    q = np.where(scale_f32 > 0.0, np.clip(np.rint(w / safe), -127, 127), 0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale_fp16)


def write_quant_matrix(buf: bytearray, w: np.ndarray) -> None:
    pad64(buf)
    q, sc = quantize_per_row_int8(w)
    buf.extend(q.tobytes())
    pad64(buf)
    buf.extend(sc.tobytes())
    pad64(buf)


def write_f32_array(buf: bytearray, arr: np.ndarray) -> None:
    pad64(buf)
    buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    pad64(buf)


def export_lm3_binary(
    model: UniversalMatFormerLm3,
    vocab_dir: Path,
    out_lm3_path: Path,
) -> None:
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    sp = vocab_meta["special_ids"]
    V = model.vocab_size
    E = model.embed_dim
    D_ple = model.ple_dim
    D = model.d_model
    L = model.num_layers
    L1 = model.tier1_layers

    trie_bytes = (vocab_dir / "vocab.marisa").read_bytes()
    ulogp = np.load(vocab_dir / "unigram_logp.npy").astype(np.float16)
    assoc_util_path = vocab_dir / "assoc_utility.npy"
    assoc_flags_path = vocab_dir / "assoc_flags.npy"
    has_assoc = assoc_util_path.exists() and assoc_flags_path.exists()
    assoc_util = np.load(assoc_util_path).astype(np.float16) if has_assoc else np.zeros((V,), dtype=np.float16)
    assoc_flags = np.load(assoc_flags_path).astype(np.uint8) if has_assoc else np.zeros((V,), dtype=np.uint8)

    s2t_path = vocab_dir / "s2t_tables.npz"
    has_s2t = s2t_path.exists()

    buf = bytearray(256)  # Reserve 256B header

    # 1. Embedded Marisa Trie
    pad64(buf)
    trie_offset = len(buf)
    trie_size = len(trie_bytes)
    buf.extend(trie_bytes)
    pad64(buf)

    def to_np(arr: mx.array) -> np.ndarray:
        mx.eval(arr)
        return np.array(arr.astype(mx.float32))

    def pack_layer(b: bytearray, lyr) -> None:
        write_f32_array(b, to_np(lyr.norm1.weight))
        write_quant_matrix(b, to_np(lyr.wq))
        write_quant_matrix(b, to_np(lyr.wk))
        write_quant_matrix(b, to_np(lyr.wv))
        write_quant_matrix(b, to_np(lyr.wo))
        write_f32_array(b, to_np(lyr.norm2.weight))
        write_quant_matrix(b, to_np(lyr.w_gate_shared))
        write_quant_matrix(b, to_np(lyr.w_up_shared))
        write_quant_matrix(b, to_np(lyr.w_down_shared))
        write_f32_array(b, to_np(lyr.router_w))
        ge_np = to_np(lyr.w_gate_exp)
        ue_np = to_np(lyr.w_up_exp)
        de_np = to_np(lyr.w_down_exp)
        for e in range(model.num_experts):
            write_quant_matrix(b, ge_np[e])
            write_quant_matrix(b, ue_np[e])
            write_quant_matrix(b, de_np[e])

    # 2. HOT BACKBONE PREFIX: W_in + Layers[0..L1-1] + Exit1 + BidirectionalSpanEncoder
    pad64(buf)
    hot_backbone_offset = len(buf)
    write_quant_matrix(buf, to_np(model.w_in))
    for i in range(L1):
        pack_layer(buf, model.layers[i])
    write_f32_array(buf, to_np(model.norm_exit1.weight))
    write_quant_matrix(buf, to_np(model.w_out1))
    write_f32_array(buf, to_np(model.u_norm1.weight))

    se = model.span_encoder
    write_quant_matrix(buf, to_np(se.w_span_in))
    for sl in se.layers:
        write_f32_array(buf, to_np(sl["norm1"].weight))
        write_quant_matrix(buf, to_np(sl["wq"]))
        write_quant_matrix(buf, to_np(sl["wk"]))
        write_quant_matrix(buf, to_np(sl["wv"]))
        write_quant_matrix(buf, to_np(sl["wo"]))
        write_f32_array(buf, to_np(sl["norm2"].weight))
        write_quant_matrix(buf, to_np(sl["w_gate"]))
        write_quant_matrix(buf, to_np(sl["w_up"]))
        write_quant_matrix(buf, to_np(sl["w_down"]))
    write_f32_array(buf, to_np(se.norm_out.weight))
    write_quant_matrix(buf, to_np(se.w_span_out))
    write_f32_array(buf, to_np(se.u_span_norm.weight))
    hot_backbone_bytes = len(buf) - hot_backbone_offset

    # 3. TIER-2 REFINEMENT BACKBONE: Layers[L1..L-1] + Exit2
    pad64(buf)
    tier2_backbone_offset = len(buf)
    for i in range(L1, L):
        pack_layer(buf, model.layers[i])
    write_f32_array(buf, to_np(model.norm_exit2.weight))
    write_quant_matrix(buf, to_np(model.w_out2))
    write_f32_array(buf, to_np(model.u_norm2.weight))

    # 4. Vocab Stats: bias_fp16[V] + unigram_fp16[V] + assoc_util_fp16[V] + assoc_flags[V]
    pad64(buf)
    vocab_stats_offset = len(buf)
    vb_fp16 = to_np(model.vocab_bias).astype("<f2")
    buf.extend(vb_fp16.tobytes())
    pad64(buf)
    buf.extend(ulogp.astype("<f2").tobytes())
    pad64(buf)
    buf.extend(assoc_util.astype("<f2").tobytes())
    pad64(buf)
    buf.extend(assoc_flags.tobytes())
    pad64(buf)

    # 5. Vocab Matrix Q_vocab(V, E)
    vocab_matrix_offset = len(buf)
    write_quant_matrix(buf, to_np(model.vocab_weight))

    # 6. PLE Matrix Q_ple(V, D_ple)
    ple_matrix_offset = len(buf)
    write_quant_matrix(buf, to_np(model.ple_weight))

    # 7. Embedded S2T / T2S Tables
    s2t_offset = 0
    if has_s2t:
        s2t_npz = np.load(s2t_path)
        s2t_pairs = s2t_npz["s2t_pairs"]
        t2s_pairs = s2t_npz["t2s_pairs"]
        s2t_phrases = s2t_npz["s2t_phrases"] if "s2t_phrases" in s2t_npz else np.zeros((0,), dtype=np.uint8)
        pad64(buf)
        s2t_offset = len(buf)
        buf.extend(struct.pack("<HHHH", len(s2t_pairs), len(t2s_pairs), len(s2t_phrases), 0))
        pad64(buf)
        buf.extend(s2t_pairs.tobytes())
        pad64(buf)
        buf.extend(t2s_pairs.tobytes())
        pad64(buf)
        if len(s2t_phrases) > 0:
            buf.extend(s2t_phrases.tobytes())
            pad64(buf)

    # 8. Calibrated Lattice Ranker Weights (64B)
    pad64(buf)
    ranker_weights_offset = len(buf)
    ranker_w = [
        1.35,  # [0] lm_scale
        0.85,  # [1] lookahead_scale
        0.42,  # [2] eos_scale
        0.22,  # [3] dict_prior_scale (de-biased)
        1.85,  # [4] word_count_bias
        1.60,  # [5] user_habit_scale
        1.00,  # [6] touch_penalty_scale
        1.25,  # [7] exact_match_bonus
        1.75,  # [8] prefix_1key_scale
        0.14,  # [9] assoc_gate_tau
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    buf.extend(struct.pack(RANKER_WEIGHTS_FMT, *ranker_w))
    pad64(buf)

    flags = (
        FLAG_SELF_NORMALIZED
        | FLAG_HAS_SPAN_LOOKAHEAD
        | FLAG_HAS_MATFORMER_TIER1
        | FLAG_HAS_PLE_TABLE
    )
    if has_s2t:
        flags |= FLAG_HAS_S2T_TABLE
    if has_assoc:
        flags |= FLAG_HAS_ASSOC_UTILITY

    crc32 = zlib.crc32(memoryview(buf)[256:]) & 0xFFFFFFFF
    hdr_bytes = struct.pack(
        HEADER_V3_FMT,
        LM3_MAGIC,
        LM3_VERSION,
        LM3_ENDIAN,
        flags,
        crc32,
        V,
        E,
        D_ple,
        D,
        L,
        L1,
        model.n_heads,
        model.n_kv_heads,
        model.d_ff_shared,
        model.num_experts,
        model.d_ff_expert,
        model.d_span,
        int(sp["pad"]),
        int(sp["bos"]),
        int(sp["eos"]),
        int(sp["unk"]),
        int(sp["comma"]),
        V,
        0,
        0,
        0,
        model.span_layers,
        float(SPLIT_PENALTY),
        2.35,
        10000.0,
        1e-5,
        trie_offset,
        trie_size,
        hot_backbone_offset,
        hot_backbone_bytes,
        tier2_backbone_offset,
        vocab_stats_offset,
        vocab_matrix_offset,
        ple_matrix_offset,
        0,
        0,
        s2t_offset,
        ranker_weights_offset,
        len(buf),
        b"\x00" * 24,
    )
    buf[:256] = hdr_bytes
    out_lm3_path.parent.mkdir(parents=True, exist_ok=True)
    out_lm3_path.write_bytes(buf)
    print(
        f"[export_lm3] wrote pure-neural {out_lm3_path} ({len(buf)/(1024*1024):.2f} MB, "
        f"hot_prefix={hot_backbone_bytes/(1024*1024):.2f} MB, crc32=0x{crc32:08x})"
    )


def evaluate_v3_on_spoken_and_probes(
    model: UniversalMatFormerLm3,
    vocab_dir: Path,
    test_spoken_path: Path,
    out_report_path: Path,
) -> None:
    """Evaluate pure neural QAT Tier-1 & Tier-2 on test_spoken.txt & boundary probes."""
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    sp = vocab_meta["special_ids"]
    pad_id, bos_id, eos_id, unk_id, comma_id = (
        int(sp["pad"]),
        int(sp["bos"]),
        int(sp["eos"]),
        int(sp["unk"]),
        int(sp["comma"]),
    )
    special_set = {pad_id, bos_id, eos_id, unk_id, comma_id}
    trie = marisa_trie.Trie()
    trie.load(str(vocab_dir / "vocab.marisa"))
    ulogp = np.load(vocab_dir / "unigram_logp.npy").astype(np.float32)
    assoc_util_p = vocab_dir / "assoc_utility.npy"
    assoc_flags_p = vocab_dir / "assoc_flags.npy"
    assoc_util_ev = np.load(assoc_util_p).astype(np.float32) if assoc_util_p.exists() else np.zeros((model.vocab_size,), dtype=np.float32)
    assoc_flags_ev = np.load(assoc_flags_p).astype(np.uint8) if assoc_flags_p.exists() else np.zeros((model.vocab_size,), dtype=np.uint8)

    cos_main, sin_main = precompute_rope_cos_sin(128, model.d_model // model.n_heads, 10000.0)
    cos_span, sin_span = precompute_rope_cos_sin(128, model.d_span // 4, 10000.0)

    probes = [
        "你好", "他", "我们", "今天天气", "我想", "下班", "回家",
        "不好意思", "谢谢", "怎么", "为什么", "我今天去", "我们一起",
    ]
    probe_out: Dict[str, List[str]] = {}
    for ctx in probes:
        raw_ids = viterbi_segment_ids(ctx, trie, ulogp, unk_id) if ctx else []
        x = mx.array([[bos_id] + raw_ids], dtype=mx.int32)
        _, u2, _ = model.forward_hidden(x, cos_main, sin_main, qat=True)
        logits = np.array(model.project_vocab_logits(u2[:, -1:, :], qat=True).astype(mx.float32))[0, 0]
        for sid in special_set:
            logits[sid] = -1e9
        logits = np.where((assoc_flags_ev & 1) != 0, logits - 2.6, logits + 0.55 * assoc_util_ev)
        top8 = np.argsort(-logits)[:8]
        probe_out[ctx] = [f"{trie.restore_key(int(i))}({logits[int(i)]:.2f})" for i in top8]

    vw_np = np.array(model.vocab_weight.astype(mx.float32))
    bi_probes = [
        (["公司", "公式", "公事", "工事"], ["推导", "推倒"]),
        (["权力", "全力", "权利"], ["以赴", "衣服"]),
        (["反应", "反映"], ["情况", "晴空"]),
        (["需要", "须要"], ["注意", "主意"]),
    ]
    bi_results = []
    for pool0, pool1 in bi_probes:
        ids0 = [trie[w] for w in pool0 if w in trie]
        ids1 = [trie[w] for w in pool1 if w in trie]
        w0 = np.exp((ulogp[ids0] - np.max(ulogp[ids0])) * 0.5)
        w0 /= w0.sum()
        w1 = np.exp((ulogp[ids1] - np.max(ulogp[ids1])) * 0.5)
        w1 /= w1.sum()
        emb0 = (vw_np[ids0] * w0[:, None]).sum(axis=0)
        emb1 = (vw_np[ids1] * w1[:, None]).sum(axis=0)
        pooled = mx.array(np.stack([emb0, emb1], axis=0)[None, :, :], dtype=mx.float32)
        vmask = mx.array([[True, True]])
        r_span = np.array(model.span_encoder(pooled, vmask, cos_span, sin_span, qat=True).astype(mx.float32))[0]
        sc0 = (vw_np[ids0] @ r_span[0]) * 0.25 + ulogp[ids0] * 0.25
        ranked0 = [f"{trie.restore_key(ids0[k])}({sc0[k]:.2f})" for k in np.argsort(-sc0)]
        bi_results.append({"span1_context": pool1[0], "span0_ranked": ranked0})

    repo_root = Path(__file__).resolve().parent.parent
    char_initial: Dict[str, str] = {}
    zi_dict = repo_root / "data/raw/rime_dicts/zi.dict.yaml"
    if zi_dict.exists():
        in_b = False
        with zi_dict.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if not in_b:
                    if s == "...":
                        in_b = True
                    continue
                pts = s.split("\t")
                if len(pts) >= 2 and len(pts[0]) == 1 and pts[0] not in char_initial:
                    c0 = pts[1].strip().lower()[0]
                    if "a" <= c0 <= "z":
                        char_initial[pts[0]] = c0

    ini_buckets: Dict[str, List[int]] = collections.defaultdict(list)
    tok_initial: Dict[int, str] = {}
    for tid in range(model.vocab_size):
        if tid in special_set:
            continue
        w = trie.restore_key(tid)
        if w and w[0] in char_initial:
            c0 = char_initial[w[0]]
            tok_initial[tid] = c0
            ini_buckets[c0].append(tid)
    ini_np: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.int32) for k, v in ini_buckets.items()}

    hit_0key_top1 = 0
    hit_0key_top5 = 0
    hit_0plus1_key_top5 = 0
    total_eval = 0

    if test_spoken_path.exists():
        with test_spoken_path.open("r", encoding="utf-8") as f:
            raw_lines = [ln.strip() for ln in f if len(ln.strip()) >= 3][:1024]
        seqs = []
        for ln in raw_lines:
            ids = viterbi_segment_ids(ln, trie, ulogp, unk_id)
            if 2 <= len(ids) <= 47:
                seqs.append(ids)
        B_ev, T_ev = 64, 48
        for st in range(0, len(seqs), B_ev):
            chunk = seqs[st : st + B_ev]
            x_np = np.full((B_ev, T_ev), pad_id, dtype=np.int32)
            for r, ids in enumerate(chunk):
                x_np[r, 0] = bos_id
                x_np[r, 1 : 1 + len(ids) - 1] = ids[:-1]
            u1, _, _ = model.forward_hidden(mx.array(x_np), cos_main, sin_main, qat=True)
            l_batch = np.array(model.project_vocab_logits(u1, qat=True).astype(mx.float32))
            for r, ids in enumerate(chunk):
                for t_pos in range(1, len(ids)):
                    target_id = ids[t_pos]
                    if target_id in special_set:
                        continue
                    l_vec = l_batch[r, t_pos].copy()
                    for sid in special_set:
                        l_vec[sid] = -1e9
                    top5 = np.argpartition(-l_vec, 5)[:5]
                    top5 = top5[np.argsort(-l_vec[top5])]
                    total_eval += 1
                    if int(top5[0]) == target_id:
                        hit_0key_top1 += 1
                    if target_id in top5:
                        hit_0key_top5 += 1
                        hit_0plus1_key_top5 += 1
                    else:
                        ini = tok_initial.get(target_id)
                        if ini and ini in ini_np:
                            same_ini = ini_np[ini]
                            sub_sc = l_vec[same_ini]
                            k = min(5, len(sub_sc))
                            top5_ini = same_ini[np.argpartition(-sub_sc, k - 1)[:k]]
                            if target_id in top5_ini:
                                hit_0plus1_key_top5 += 1

    golden_ctx = "今天天气"
    g_ids = viterbi_segment_ids(golden_ctx, trie, ulogp, unk_id)
    gx = mx.array([[bos_id] + g_ids], dtype=mx.int32)
    gu1, gu2, _ = model.forward_hidden(gx, cos_main, sin_main, qat=True)
    gl1 = np.array(model.project_vocab_logits(gu1[:, -1:, :], qat=True).astype(mx.float32))[0, 0]
    gl2 = np.array(model.project_vocab_logits(gu2[:, -1:, :], qat=True).astype(mx.float32))[0, 0]
    probe_words = ["不错", "真好", "怎么样", "很", "好"]
    golden_scores = {
        w: {
            "id": int(trie[w]),
            "tier1_raw_logit": float(gl1[trie[w]]),
            "tier2_raw_logit": float(gl2[trie[w]]),
        }
        for w in probe_words
        if w in trie
    }

    report = {
        "evaluated_positions": total_eval,
        "tier1_0key_top1_hit_rate": hit_0key_top1 / max(1, total_eval),
        "tier1_0key_top5_hit_rate": hit_0key_top5 / max(1, total_eval),
        "tier1_0plus1_key_top5_hit_rate": hit_0plus1_key_top5 / max(1, total_eval),
        "golden_context": golden_ctx,
        "golden_token_ids": [int(i) for i in g_ids],
        "golden_word_logits": golden_scores,
        "daily_assoc_probes_v3": probe_out,
        "bidirectional_lookahead_probes": bi_results,
    }
    with out_report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=repo_root / "work_large/ckpt/v3_qat_final.safetensors")
    parser.add_argument("--vocab-dir", type=Path, default=repo_root / "work_large/vocab")
    parser.add_argument("--work-dir", type=Path, default=repo_root / "work_large")
    parser.add_argument("--out-lm3", type=Path, default=repo_root / "work_large/lm.bin")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    with args.ckpt.with_suffix(".json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = UniversalMatFormerLm3(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        ple_dim=cfg["ple_dim"],
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        tier1_layers=cfg["tier1_layers"],
        n_heads=cfg["n_heads"],
        n_kv_heads=cfg["n_kv_heads"],
        d_ff_shared=cfg["d_ff_shared"],
        num_experts=cfg["num_experts"],
        d_ff_expert=cfg["d_ff_expert"],
        d_span=cfg["d_span"],
        span_layers=cfg["span_layers"],
    )
    model.load_weights(str(args.ckpt), strict=True)
    mx.eval(model.parameters())

    export_lm3_binary(model, args.vocab_dir, args.out_lm3)
    if not args.skip_eval:
        evaluate_v3_on_spoken_and_probes(
            model,
            args.vocab_dir,
            repo_root / "eval/test_spoken.txt",
            args.work_dir / "eval_v3_report.json",
        )


if __name__ == "__main__":
    main()
