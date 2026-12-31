#!/usr/bin/env python3
"""Step 3 (RIMELM03-Large): High-Throughput Apple Silicon MLX Training Pipeline:
- Phase 1: Multi-epoch Viterbi Corpus Pretraining (MatFormer Tier-1 + Tier-2 Dual-Exit + Sorted-Gather
           Sparse-MoE + PLE + Unbiased Head+Tail-IS Self-Normalization + Periodic Exact-160K Anchor
           + Symmetric 16-Way Multi-Schema Homophone/T9/Typo/Shape Margin
           + Bidirectional Span-Pool Lookahead Contrastive Disambiguation).
- Phase 2: Qwen4-35B-A3B Sparse Top-48/64 Teacher Partitioned KL Knowledge Distillation + 1:1 Replay.
- Phase 3: Bit-Exact Full-Vocab STE INT8 Quantization-Aware Training (QAT) matching C++ lm3_model.cc.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from functools import partial
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from model_v3_mlx import UniversalMatFormerLm3, precompute_rope_cos_sin


class TailProposalSampler:
    """Builds deterministic Top-H unigram head + unbiased importance-sampled Tail(M) batches."""

    def __init__(
        self,
        ulogp_np: np.ndarray,
        special_ids: List[int],
        head_size: int = 2048,
        tail_sample_size: int = 4096,
        seed: int = 2026,
    ) -> None:
        V = len(ulogp_np)
        spec_set = set(int(s) for s in special_ids)
        non_spec = np.array([i for i in range(V) if i not in spec_set], dtype=np.int32)
        order = non_spec[np.argsort(-ulogp_np[non_spec])]

        H = min(head_size, max(16, len(order) // 2))
        self.head_np = np.concatenate([np.array(sorted(spec_set), dtype=np.int32), order[:H]]).astype(np.uint32)
        self.tail_pool = order[H:].astype(np.uint32)
        self.M = min(tail_sample_size, len(self.tail_pool))

        is_head_np = np.zeros((V,), dtype=np.bool_)
        is_head_np[self.head_np] = True
        self.is_in_head_mx = mx.array(is_head_np)
        self.head_ids_mx = mx.array(self.head_np)

        if self.M > 0:
            raw_p = np.exp(ulogp_np[self.tail_pool].astype(np.float64))
            raw_p = np.power(np.maximum(raw_p, 1e-12), 0.75)
            raw_p = raw_p / np.maximum(raw_p.sum(), 1e-12)
            raw_p = 0.85 * raw_p + 0.15 / float(len(self.tail_pool))
            self.tail_q = raw_p / raw_p.sum()
            self.log_mq_pool = np.log(float(self.M) * self.tail_q).astype(np.float32)
        else:
            self.tail_q = np.ones((1,), dtype=np.float64)
            self.log_mq_pool = np.zeros((1,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def sample_np(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.M <= 0:
            return np.zeros((1,), dtype=np.uint32), np.full((1,), 1e9, dtype=np.float32)
        rel = self.rng.choice(len(self.tail_pool), size=self.M, replace=False, p=self.tail_q)
        return self.tail_pool[rel], self.log_mq_pool[rel]


class ViterbiShardLoader:
    """Fast fixed-shape `(B, T)` batch iterator over memmapped Viterbi token shards with async GPU prefetch."""

    def __init__(
        self,
        shard_dir: Path,
        split: str,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        batch_scale: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.tokens = np.memmap(shard_dir / f"{split}_tokens.bin", dtype=np.uint32, mode="r")
        self.offsets = np.memmap(shard_dir / f"{split}_offsets.bin", dtype=np.uint64, mode="r")
        self.lengths = np.diff(self.offsets).astype(np.int32)
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.seed = seed
        self.epoch = 0

        # 7 tight fixed (B, T) buckets (~87% valid token utilization, only 7 compiled Metal shapes!)
        # Short 2..4 token chat fragments are subsampled 30% so training compute prioritizes
        # complete >=5-token conversational & written multi-clause sentences!
        specs = [
            (4,  max(16, int(512 * batch_scale)), 6,  0.30),
            (7,  max(16, int(384 * batch_scale)), 8,  1.00),
            (11, max(16, int(320 * batch_scale)), 12, 1.00),
            (15, max(16, int(256 * batch_scale)), 16, 1.00),
            (23, max(16, int(192 * batch_scale)), 24, 1.00),
            (31, max(16, int(144 * batch_scale)), 32, 1.00),
            (96, max(16, int(112 * batch_scale)), 48, 1.00),
        ]
        self.tiers: List[Tuple[np.ndarray, int, int, float]] = []
        prev = 1
        for max_raw, b_sz, pad_t, keep_frac in specs:
            idxs = np.flatnonzero((self.lengths > prev) & (self.lengths <= max_raw))
            if len(idxs) > 0:
                eff_frac = keep_frac if split == "train" else 1.0
                self.tiers.append((idxs, b_sz, pad_t, eff_frac))
            prev = max_raw

        self.num_batches = sum(
            (max(1, int(len(idxs) * frac)) + b - 1) // b
            for idxs, b, _, frac in self.tiers
        )

    def _raw_iter_epoch(
        self,
        shuffle: bool = True,
        sampler: Optional[TailProposalSampler] = None,
        skip_batches: int = 0,
    ):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        plan: List[Tuple[np.ndarray, int]] = []
        for idxs, b_sz, pad_t, frac in self.tiers:
            order = rng.permutation(idxs) if shuffle else idxs
            if frac < 0.999 and len(order) > b_sz:
                order = order[: max(b_sz, int(len(order) * frac))]
            for start in range(0, len(order), b_sz):
                chunk = order[start : start + b_sz]
                if len(chunk) < b_sz:
                    if not shuffle:
                        pad_extra = np.full((b_sz - len(chunk),), -1, dtype=order.dtype)
                        chunk = np.concatenate([chunk, pad_extra])
                    else:
                        extra = rng.choice(idxs, size=b_sz - len(chunk), replace=True)
                        chunk = np.concatenate([chunk, extra])
                plan.append((chunk, pad_t))

        if shuffle:
            perm = rng.permutation(len(plan))
            plan = [plan[int(i)] for i in perm]
        if skip_batches > 0 and skip_batches < len(plan):
            plan = plan[skip_batches:]

        tokens = self.tokens
        offsets = self.offsets
        bos = self.bos_id
        eos = self.eos_id
        pad = self.pad_id

        for chunk, pad_t in plan:
            B = len(chunk)
            x_np = np.full((B, pad_t), pad, dtype=np.int32)
            y_np = np.full((B, pad_t), pad, dtype=np.int32)
            max_body = pad_t - 1
            valid_rows = chunk >= 0
            s0_arr = offsets[np.where(valid_rows, chunk, 0)]
            s1_arr = offsets[np.where(valid_rows, chunk + 1, 0)]
            for row in range(B):
                if not valid_rows[row]:
                    continue
                s0 = int(s0_arr[row])
                s1 = int(s1_arr[row])
                if s1 - s0 > max_body:
                    s1 = s0 + max_body
                L = (s1 - s0) + 1
                raw = tokens[s0:s1]
                x_np[row, 0] = bos
                x_np[row, 1:L] = raw
                y_np[row, : L - 1] = raw
                y_np[row, L - 1] = eos
            if sampler is not None:
                t_ids, t_lmq = sampler.sample_np()
                yield mx.array(x_np), mx.array(y_np), mx.array(t_ids), mx.array(t_lmq)
            else:
                yield mx.array(x_np), mx.array(y_np)

    def iter_epoch(
        self,
        shuffle: bool = True,
        sampler: Optional[TailProposalSampler] = None,
        prefetch: int = 6,
        skip_batches: int = 0,
    ):
        if prefetch <= 0:
            yield from self._raw_iter_epoch(shuffle=shuffle, sampler=sampler, skip_batches=skip_batches)
            return

        q: queue.Queue = queue.Queue(maxsize=prefetch)
        stop_ev = threading.Event()
        sentinel = object()

        def _producer():
            try:
                for item in self._raw_iter_epoch(shuffle=shuffle, sampler=sampler, skip_batches=skip_batches):
                    while not stop_ev.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if stop_ev.is_set():
                        break
            except Exception as exc:  # pragma: no cover
                q.put(exc)
            finally:
                while not stop_ev.is_set():
                    try:
                        q.put(sentinel, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_ev.set()


class Qwen4KdLoader:
    """Fixed-shape `(B, T=32)` batch iterator over precomputed Qwen4-35B-A3B Top-K KD targets."""

    def __init__(self, kd_dir: Path, bos_id: int, eos_id: int, pad_id: int, batch_size: int = 128, seed: int = 100):
        with (kd_dir / "kd_meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        self.topk = int(meta["topk"])
        self.num_sents = int(meta["num_sents"])
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        id_dtype = np.uint32 if meta.get("id_dtype") == "uint32" or int(meta.get("vocab_size", 0)) > 65535 else np.uint16
        self.tokens = np.memmap(kd_dir / "kd_tokens.bin", dtype=id_dtype, mode="r")
        self.offsets = np.memmap(kd_dir / "kd_offsets.bin", dtype=np.uint64, mode="r")
        self.pos_offsets = np.memmap(kd_dir / "kd_pos_offsets.bin", dtype=np.uint64, mode="r")
        self.topk_ids = np.memmap(kd_dir / "kd_topk_ids.bin", dtype=id_dtype, mode="r").reshape(-1, self.topk)
        self.topk_probs = np.memmap(kd_dir / "kd_topk_probs.bin", dtype=np.float16, mode="r").reshape(-1, self.topk)
        self.tail_prob = np.memmap(kd_dir / "kd_tail_prob.bin", dtype=np.float16, mode="r")
        self.has_kd = np.memmap(kd_dir / "kd_has_kd.bin", dtype=np.uint8, mode="r")
        self.num_batches = self.num_sents // batch_size

    def iter_epoch(self, pad_t: int = 32):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(self.num_sents)
        B = self.batch_size
        K = self.topk
        for start in range(0, self.num_batches * B, B):
            chunk = order[start : start + B]
            x_np = np.full((B, pad_t), self.pad_id, dtype=np.int32)
            y_np = np.full((B, pad_t), self.pad_id, dtype=np.int32)
            ki_np = np.zeros((B, pad_t, K), dtype=np.int32)
            kp_np = np.zeros((B, pad_t, K), dtype=np.float32)
            kt_np = np.ones((B, pad_t, 1), dtype=np.float32)
            kv_np = np.zeros((B, pad_t), dtype=np.bool_)
            for r, idx in enumerate(chunk):
                s0, s1 = int(self.offsets[idx]), int(self.offsets[idx + 1])
                p0, p1 = int(self.pos_offsets[idx]), int(self.pos_offsets[idx + 1])
                raw = self.tokens[s0:s1]
                if len(raw) == 0:
                    continue
                if len(raw) > pad_t - 1:
                    raw = raw[: pad_t - 1]
                L = len(raw) + 1
                x_np[r, 0] = self.bos_id
                x_np[r, 1:L] = raw
                y_np[r, : L - 1] = raw
                y_np[r, L - 1] = self.eos_id
                M = min(L, p1 - p0)
                if M > 0:
                    ki_np[r, :M] = self.topk_ids[p0 : p0 + M]
                    kp_np[r, :M] = self.topk_probs[p0 : p0 + M]
                    kt_np[r, :M, 0] = self.tail_prob[p0 : p0 + M]
                    kv_np[r, :M] = self.has_kd[p0 : p0 + M] != 0
            yield (
                mx.array(x_np),
                mx.array(y_np),
                mx.array(ki_np),
                mx.array(kp_np),
                mx.array(kt_np),
                mx.array(kv_np),
            )


def _add_margin_loss(
    loss: mx.array,
    u_eff: mx.array,
    w_eff: mx.array,
    b_eff: mx.array,
    y_ids: mx.array,
    target_lp: mx.array,
    pad_id: int,
    conf_table: mx.array,
    margin_lambda: float,
    margin_val: float,
) -> mx.array:
    if margin_lambda <= 0.0 or y_ids.shape[1] <= 1:
        return loss
    ctx_u = u_eff[:, 1:, :]
    ctx_y = y_ids[:, 1:]
    ctx_valid = ctx_y != pad_id
    neg_ids = conf_table[ctx_y]  # [B, T-1, K_neg]
    neg_valid = neg_ids != pad_id
    has_any_neg = mx.any(neg_valid, axis=-1) & ctx_valid

    pos_lp = target_lp[:, 1:]
    neg_lp = UniversalMatFormerLm3.gather_logits_direct(ctx_u, w_eff, b_eff, neg_ids)
    neg_lp = mx.where(neg_valid, neg_lp, -1e9)
    hardest_neg = mx.max(neg_lp, axis=-1)
    hinge = mx.minimum(mx.maximum(margin_val - (pos_lp - hardest_neg), 0.0), 6.5)
    act_f = has_any_neg.astype(mx.float32)
    m_loss = mx.sum(hinge * act_f) / mx.maximum(mx.sum(act_f), 1.0)
    return loss + margin_lambda * m_loss


def compute_exit_ce_sn_margin_sampled(
    model: UniversalMatFormerLm3,
    u: mx.array,
    y_ids: mx.array,
    pad_id: int,
    conf_table: mx.array,
    head_ids: mx.array,
    is_in_head: mx.array,
    tail_ids: mx.array,
    tail_log_mq: mx.array,
    sn_lambda: float,
    margin_lambda: float,
    margin_val: float = 3.8,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Zero-bias Deterministic-Head(2048) + Excluded-Target-IS-Tail(4096) CE + Self-Norm + Margin!
    E[exp(logz)] == Z(u) identically for every target y_t, with logz > target_lp guaranteed
    and 26x lower GEMM cost than full 163,840-way projection!
    """
    valid = y_ids != pad_id
    valid_f = valid.astype(mx.float32)
    denom = mx.maximum(mx.sum(valid_f), 1.0)

    u_eff, w_eff, b_eff = model.effective_vocab_params(u, qat=False)
    target_lp = model.gather_logits_direct(u_eff, w_eff, b_eff, y_ids)  # [B, T]

    head_logits = mx.matmul(u_eff, w_eff[head_ids].T).astype(mx.float32) + b_eff[head_ids]
    head_lse = mx.logsumexp(head_logits, axis=-1)  # [B, T]

    tail_logits = mx.matmul(u_eff, w_eff[tail_ids].T).astype(mx.float32) + (b_eff[tail_ids] - tail_log_mq)
    tail_logits = mx.where(y_ids[..., None].astype(mx.uint32) == tail_ids[None, None, :], -1e9, tail_logits)
    tail_lse = mx.logsumexp(tail_logits, axis=-1)  # [B, T]

    base_lse = mx.logaddexp(head_lse, tail_lse)
    logz = mx.where(is_in_head[y_ids], base_lse, mx.logaddexp(base_lse, target_lp))
    token_logp = target_lp - logz

    ce = mx.sum((-token_logp) * valid_f) / denom
    sn = mx.sum((logz * logz) * valid_f) / denom
    abs_logz = mx.sum(mx.abs(logz) * valid_f) / denom

    loss = ce + sn_lambda * sn
    loss = _add_margin_loss(loss, u_eff, w_eff, b_eff, y_ids, target_lp, pad_id, conf_table, margin_lambda, margin_val)
    return loss, ce, abs_logz, token_logp


def compute_exit_ce_sn_margin_fast(
    model: UniversalMatFormerLm3,
    u: mx.array,
    y_ids: mx.array,
    pad_id: int,
    conf_table: mx.array,
    sn_lambda: float,
    margin_lambda: float,
    margin_val: float = 3.8,
    qat: bool = False,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Exact full-vocabulary SLC-tiled logsumexp + direct O(E=256) embedding gather."""
    valid = y_ids != pad_id
    valid_f = valid.astype(mx.float32)
    denom = mx.maximum(mx.sum(valid_f), 1.0)

    u_eff, w_eff, b_eff = model.effective_vocab_params(u, qat=qat)
    logz = model.tiled_logsumexp(u_eff, w_eff, b_eff)  # [B, T]
    target_lp = model.gather_logits_direct(u_eff, w_eff, b_eff, y_ids)  # [B, T]
    token_logp = target_lp - logz

    ce = mx.sum((-token_logp) * valid_f) / denom
    sn = mx.sum((logz * logz) * valid_f) / denom
    abs_logz = mx.sum(mx.abs(logz) * valid_f) / denom

    loss = ce + sn_lambda * sn
    loss = _add_margin_loss(loss, u_eff, w_eff, b_eff, y_ids, target_lp, pad_id, conf_table, margin_lambda, margin_val)
    return loss, ce, abs_logz, token_logp


def compute_seq_homophone_margin_loss(
    model: UniversalMatFormerLm3,
    x_pos: mx.array,
    y_pos: mx.array,
    tok_logp1_pos: mx.array,
    tok_logp2_pos: mx.array,
    flip_rand: mx.array,
    pad_id: int,
    eos_id: int,
    conf_table: mx.array,
    cos_main: mx.array,
    sin_main: mx.array,
    qat: bool = True,
    per_flip_margin: float = 1.85,
) -> mx.array:
    """Whole-Sentence Sequence-Level Homophone Contrastive Margin Loss!"""
    valid_tok = (y_pos != pad_id) & (y_pos != eos_id)
    top_conf = conf_table[y_pos][:, :, 0]  # [B, T], highest-frequency homophone distractor
    can_flip = valid_tok & (top_conf != pad_id) & (top_conf != y_pos)

    rand_masked = mx.where(can_flip, flip_rand, 2.0)
    min_idx = mx.argmin(rand_masked, axis=-1, keepdims=True)
    pos_arange = mx.arange(y_pos.shape[1])[None, :]
    forced_one = (pos_arange == min_idx) & can_flip
    do_flip = mx.stop_gradient((can_flip & (flip_rand < 0.30)) | forced_one)

    y_tilde = mx.stop_gradient(mx.where(do_flip, top_conf, y_pos))
    x_tilde_tail = mx.where(x_pos[:, 1:] != pad_id, y_tilde[:, :-1], pad_id)
    x_tilde = mx.stop_gradient(mx.concatenate([x_pos[:, :1], x_tilde_tail], axis=1))

    u1_neg, u2_neg, _ = model.forward_hidden(x_tilde, cos_main, sin_main, qat=qat)
    u1e, w1e, b1e = model.effective_vocab_params(u1_neg, qat=qat)
    lz1_neg = model.tiled_logsumexp(u1e, w1e, b1e)
    tlp1_neg = model.gather_logits_direct(u1e, w1e, b1e, y_tilde) - lz1_neg

    u2e, w2e, b2e = model.effective_vocab_params(u2_neg, qat=qat)
    lz2_neg = model.tiled_logsumexp(u2e, w2e, b2e)
    tlp2_neg = model.gather_logits_direct(u2e, w2e, b2e, y_tilde) - lz2_neg

    seq_mask = (y_pos != pad_id).astype(mx.float32)
    s1_pos = mx.sum(tok_logp1_pos * seq_mask, axis=-1)
    s1_neg = mx.sum(tlp1_neg * seq_mask, axis=-1)
    s2_pos = mx.sum(tok_logp2_pos * seq_mask, axis=-1)
    s2_neg = mx.sum(tlp2_neg * seq_mask, axis=-1)

    n_flips = mx.sum(do_flip.astype(mx.float32), axis=-1)
    sent_active = (n_flips > 0.5).astype(mx.float32)
    req_margin = per_flip_margin * mx.minimum(n_flips, 3.0)

    h1 = mx.minimum(mx.maximum(req_margin - (s1_pos - s1_neg), 0.0), 8.0)
    h2 = mx.minimum(mx.maximum(req_margin - (s2_pos - s2_neg), 0.0), 8.0)
    denom = mx.maximum(mx.sum(sent_active), 1.0)
    return mx.sum((0.65 * h1 + 1.0 * h2) * sent_active) / denom


def compute_span_lookahead_loss(
    model: UniversalMatFormerLm3,
    y_ids: mx.array,
    pad_id: int,
    eos_id: int,
    conf_table: mx.array,
    ulogp_arr: mx.array,
    cos_span: mx.array,
    sin_span: mx.array,
    qat: bool = False,
) -> mx.array:
    """Zero-leakage Bidirectional Span-Pool Contrastive Disambiguation Loss over symmetric confusables."""
    valid = (y_ids != pad_id) & (y_ids != eos_id)
    neg_ids = conf_table[y_ids]  # [B, T, K_neg]
    cand_ids = mx.concatenate([y_ids[..., None], neg_ids], axis=-1)  # [B, T, 1+K_neg]
    cand_valid = cand_ids != pad_id

    cand_prior = mx.where(cand_valid, ulogp_arr[cand_ids] * 0.5, -1e9)
    pool_weights = mx.stop_gradient(mx.softmax(cand_prior, axis=-1))

    vw = mx.stop_gradient(model.vocab_weight.astype(mx.float32))
    cand_embs = vw[cand_ids]
    pooled_emb = mx.sum(cand_embs * pool_weights[..., None], axis=2).astype(model.span_encoder.w_span_in.dtype)

    r_span = model.span_encoder(pooled_emb, valid, cos_span, sin_span, qat=qat).astype(mx.float32)
    scores = mx.sum(cand_embs * r_span[:, :, None, :], axis=-1) * 0.25 + mx.where(
        cand_valid, ulogp_arr[cand_ids] * 0.25, -1e9
    )
    log_denom = mx.logsumexp(scores, axis=-1)
    nll = log_denom - scores[:, :, 0]

    has_neg = valid & mx.any(neg_ids != pad_id, axis=-1)
    act_f = has_neg.astype(mx.float32)
    return mx.sum(nll * act_f) / mx.maximum(mx.sum(act_f), 1.0)


def evaluate_model(
    model: UniversalMatFormerLm3,
    val_loader: ViterbiShardLoader,
    pad_id: int,
    cos_main: mx.array,
    sin_main: mx.array,
    qat: bool = False,
) -> Tuple[float, float, float]:
    total_ce1 = 0.0
    total_ce2 = 0.0
    total_abs_lz1 = 0.0
    total_toks = 0
    for x, y in val_loader.iter_epoch(shuffle=False, prefetch=2):
        u1, u2, _ = model.forward_hidden(x, cos_main, sin_main, qat=qat)
        valid = y != pad_id
        vf = valid.astype(mx.float32)
        n = int(mx.sum(vf).item())
        if n == 0:
            continue
        u1e, w1e, b1e = model.effective_vocab_params(u1, qat=qat)
        lz1 = model.tiled_logsumexp(u1e, w1e, b1e)
        t1 = model.gather_logits_direct(u1e, w1e, b1e, y)

        u2e, w2e, b2e = model.effective_vocab_params(u2, qat=qat)
        lz2 = model.tiled_logsumexp(u2e, w2e, b2e)
        t2 = model.gather_logits_direct(u2e, w2e, b2e, y)
        mx.eval(lz1, t1, lz2, t2)

        ce1 = float(mx.sum((lz1 - t1) * vf).item())
        ce2 = float(mx.sum((lz2 - t2) * vf).item())
        alz1 = float(mx.sum(mx.abs(lz1) * vf).item())
        total_ce1 += ce1
        total_ce2 += ce2
        total_abs_lz1 += alz1
        total_toks += n
    denom = max(1, total_toks)
    return total_ce1 / denom, total_ce2 / denom, total_abs_lz1 / denom


def cast_model_bf16_except_norms(model: UniversalMatFormerLm3) -> None:
    """Keep RMSNorm, Router, vocab_bias, vocab_weight & ple_weight in float32 master precision
    (eliminating bf16 AdamW update underflow on 160K sparse embeddings!), dense layers in bfloat16."""

    def _cast_fn(path: str, arr: mx.array) -> mx.array:
        if (
            "norm" in path
            or "router" in path
            or "vocab_bias" in path
            or "vocab_weight" in path
            or "ple_weight" in path
        ):
            return arr.astype(mx.float32)
        return arr.astype(mx.bfloat16)

    new_params = tree_map(lambda x: x, model.parameters())
    flat = tree_flatten(new_params)
    updates = [(k, _cast_fn(k, v)) for k, v in flat if isinstance(v, mx.array)]
    model.load_weights(updates, strict=False)


def save_ckpt(model: UniversalMatFormerLm3, out_path: Path, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flat = {k: v.astype(mx.float32) for k, v in tree_flatten(model.parameters()) if isinstance(v, mx.array)}
    tmp_path = out_path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(tmp_path), flat)
    tmp_path.replace(out_path)
    with out_path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-dir", type=Path, default=repo_root / "work_large/vocab")
    parser.add_argument("--work-dir", type=Path, default=repo_root / "work_large")
    parser.add_argument("--kd-dir", type=Path, default=repo_root / "work_large/qwen4_kd_viterbi")
    parser.add_argument("--conf-file", type=Path, default=None)
    parser.add_argument("--num-layers", type=int, default=10)
    parser.add_argument("--tier1-layers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--ple-dim", type=int, default=128)
    parser.add_argument("--d-ff-shared", type=int, default=1024)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--d-ff-expert", type=int, default=1024)
    parser.add_argument("--d-span", type=int, default=384)
    parser.add_argument("--pretrain-epochs", type=float, default=2.0)
    parser.add_argument("--kd-epochs", type=int, default=2)
    parser.add_argument("--qat-steps", type=int, default=4500)
    parser.add_argument("--batch-scale", type=float, default=1.25)
    parser.add_argument("--lr", type=float, default=7.5e-4)
    parser.add_argument("--max-pretrain-steps", type=int, default=0)
    parser.add_argument("--max-kd-steps", type=int, default=0)
    parser.add_argument("--exact-lse-interval", type=int, default=16)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--resume-step", type=int, default=0)
    args = parser.parse_args()

    mx.set_cache_limit(1024 * 1024 * 1024)  # Cap Metal buffer cache at 1 GB to eliminate macOS VM compressor/swap thrashing!
    mx.random.seed(2026)
    np.random.seed(2026)

    with (args.vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    V = int(vocab_meta["vocab_size"])
    sp = vocab_meta["special_ids"]
    pad_id, bos_id, eos_id = int(sp["pad"]), int(sp["bos"]), int(sp["eos"])
    ulogp_np = np.load(args.vocab_dir / "unigram_logp.npy").astype(np.float32)
    ulogp_mx = mx.array(ulogp_np)

    conf_path = args.conf_file
    if conf_path is None:
        p16 = args.work_dir / "confusables_v3_k16.npy"
        conf_path = p16 if p16.exists() else (args.work_dir / "confusables_v3_k12.npy")
    conf_np = np.load(conf_path).astype(np.int32)
    conf_mx = mx.array(conf_np)

    sampler = TailProposalSampler(ulogp_np, list(sp.values()), head_size=2048, tail_sample_size=4096)

    model = UniversalMatFormerLm3(
        vocab_size=V,
        embed_dim=args.embed_dim,
        ple_dim=args.ple_dim,
        d_model=args.d_model,
        num_layers=args.num_layers,
        tier1_layers=args.tier1_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff_shared=args.d_ff_shared,
        num_experts=args.num_experts,
        d_ff_expert=args.d_ff_expert,
        d_span=args.d_span,
        span_layers=2,
        unigram_logp=ulogp_np,
    )
    if args.resume and args.resume.exists():
        print(f"[train_v3] resuming weights from {args.resume} (start_step={args.resume_step})", flush=True)
        model.load_weights(str(args.resume), strict=True)

    cast_model_bf16_except_norms(model)
    mx.eval(model.parameters())

    total_params = sum(v.size for _, v in tree_flatten(model.parameters()) if isinstance(v, mx.array))
    print(
        f"[train_v3] RIMELM03-Large initialized: total_params={total_params/1e6:.2f}M "
        f"(V={V}, D={args.d_model}, L={args.num_layers}, L1={args.tier1_layers}, "
        f"Shared={args.d_ff_shared}, Experts={args.num_experts}x{args.d_ff_expert}, "
        f"PLE={args.ple_dim}, D_span={args.d_span}, K_neg={conf_np.shape[1]})",
        flush=True,
    )

    cos_main, sin_main = precompute_rope_cos_sin(256, args.d_model // args.n_heads, 10000.0)
    cos_span, sin_span = precompute_rope_cos_sin(256, args.d_span // 4, 10000.0)
    mx.eval(cos_main, sin_main, cos_span, sin_span)

    shard_dir = args.work_dir / "shards_viterbi"
    train_loader = ViterbiShardLoader(shard_dir, "train", bos_id, eos_id, pad_id, batch_scale=args.batch_scale)
    val_loader = ViterbiShardLoader(shard_dir, "val", bos_id, eos_id, pad_id, batch_scale=1.0)
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.work_dir / "ckpt")

    meta_cfg = {
        "vocab_size": V,
        "embed_dim": args.embed_dim,
        "ple_dim": args.ple_dim,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "tier1_layers": args.tier1_layers,
        "n_heads": args.n_heads,
        "n_kv_heads": args.n_kv_heads,
        "d_ff_shared": args.d_ff_shared,
        "num_experts": args.num_experts,
        "d_ff_expert": args.d_ff_expert,
        "d_span": args.d_span,
        "span_layers": 2,
    }

    # =========================================================================
    # PHASE 1: Deep Viterbi Corpus Pretraining (Fast Sampled-IS + Periodic Exact LSE)
    # =========================================================================
    est_pre_steps = int(train_loader.num_batches * args.pretrain_epochs)
    if args.max_pretrain_steps > 0:
        est_pre_steps = min(est_pre_steps, args.max_pretrain_steps)

    if est_pre_steps > args.resume_step:
        warmup = min(1200, max(50, est_pre_steps // 30))
        base_sched = optim.join_schedules(
            [
                optim.linear_schedule(1e-5, args.lr, warmup),
                optim.cosine_decay(args.lr, max(1, est_pre_steps - warmup), args.lr * 0.10),
            ],
            [warmup],
        )
        if args.resume_step > 0:
            res_lr = float(base_sched(args.resume_step))
            rem_decay = max(1, est_pre_steps - args.resume_step - 500)
            sched = optim.join_schedules(
                [
                    optim.linear_schedule(1e-5, res_lr, 500),
                    optim.cosine_decay(res_lr, rem_decay, args.lr * 0.10),
                ],
                [500],
            )
            train_loader.epoch = args.resume_step // max(1, train_loader.num_batches)
        else:
            sched = base_sched
        opt = optim.AdamW(learning_rate=sched, weight_decay=0.01, bias_correction=True)
        opt.init(model.trainable_parameters())
        mx.eval(opt.state)
        state = [model.state, opt.state]

        def pretrain_sampled_fn(
            m: UniversalMatFormerLm3,
            x: mx.array,
            y: mx.array,
            t_ids: mx.array,
            t_lmq: mx.array,
        ):
            u1, u2, aux_moe = m.forward_hidden(x, cos_main, sin_main, qat=False)
            l2, ce2, _, _ = compute_exit_ce_sn_margin_sampled(
                m, u2, y, pad_id, conf_mx, sampler.head_ids_mx, sampler.is_in_head_mx,
                t_ids, t_lmq, sn_lambda=0.45, margin_lambda=0.25,
            )
            l1, ce1, alz1, _ = compute_exit_ce_sn_margin_sampled(
                m, u1, y, pad_id, conf_mx, sampler.head_ids_mx, sampler.is_in_head_mx,
                t_ids, t_lmq, sn_lambda=0.45, margin_lambda=0.22,
            )
            valid_f = (y != pad_id).astype(mx.float32)[..., None]
            feat_distill = mx.sum(mx.square(u1.astype(mx.float32) - mx.stop_gradient(u2.astype(mx.float32))) * valid_f) / (
                mx.maximum(mx.sum(valid_f), 1.0) * float(args.embed_dim)
            )
            span_l = compute_span_lookahead_loss(m, y, pad_id, eos_id, conf_mx, ulogp_mx, cos_span, sin_span, qat=False)
            total = l2 + 0.60 * l1 + 0.25 * feat_distill + 0.35 * span_l + 0.015 * aux_moe
            return total, (ce1, ce2, span_l, alz1)

        def pretrain_exact_fn(m: UniversalMatFormerLm3, x: mx.array, y: mx.array):
            u1, u2, aux_moe = m.forward_hidden(x, cos_main, sin_main, qat=False)
            l2, ce2, _, _ = compute_exit_ce_sn_margin_fast(
                m, u2, y, pad_id, conf_mx, sn_lambda=0.50, margin_lambda=0.25, qat=False
            )
            l1, ce1, alz1, _ = compute_exit_ce_sn_margin_fast(
                m, u1, y, pad_id, conf_mx, sn_lambda=0.50, margin_lambda=0.22, qat=False
            )
            valid_f = (y != pad_id).astype(mx.float32)[..., None]
            feat_distill = mx.sum(mx.square(u1.astype(mx.float32) - mx.stop_gradient(u2.astype(mx.float32))) * valid_f) / (
                mx.maximum(mx.sum(valid_f), 1.0) * float(args.embed_dim)
            )
            span_l = compute_span_lookahead_loss(m, y, pad_id, eos_id, conf_mx, ulogp_mx, cos_span, sin_span, qat=False)
            total = l2 + 0.60 * l1 + 0.25 * feat_distill + 0.35 * span_l + 0.015 * aux_moe
            return total, (ce1, ce2, span_l, alz1)

        lg_pre_samp = nn.value_and_grad(model, pretrain_sampled_fn)
        lg_pre_exact = nn.value_and_grad(model, pretrain_exact_fn)

        @partial(mx.compile, inputs=state, outputs=state)
        def step_pretrain_sampled(x: mx.array, y: mx.array, t_ids: mx.array, t_lmq: mx.array):
            (tot, metrics), grads = lg_pre_samp(model, x, y, t_ids, t_lmq)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.5)
            opt.update(model, grads)
            return tot, metrics

        @partial(mx.compile, inputs=state, outputs=state)
        def step_pretrain_exact(x: mx.array, y: mx.array):
            (tot, metrics), grads = lg_pre_exact(model, x, y)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.5)
            opt.update(model, grads)
            return tot, metrics

        print(
            f"[Phase 1] Starting Viterbi Pretraining for {est_pre_steps:,} steps "
            f"(~{train_loader.num_batches:,}/epoch, start={args.resume_step})...",
            flush=True,
        )
        g_step = args.resume_step
        t_phase = time.time()
        t_log = time.time()
        tok_acc = 0
        valid_tok_acc = 0
        full_epochs = int(math.ceil(args.pretrain_epochs)) + 1
        exact_int = args.exact_lse_interval

        first_skip = (args.resume_step % max(1, train_loader.num_batches)) if args.resume_step > 0 else 0
        for ep in range(full_epochs):
            cur_skip = first_skip if ep == 0 else 0
            for x, y, t_ids, t_lmq in train_loader.iter_epoch(
                shuffle=True, sampler=sampler, prefetch=4, skip_batches=cur_skip
            ):
                g_step += 1
                if exact_int <= 0 or (g_step % exact_int) != 0:
                    tot, (ce1, ce2, spl, alz1) = step_pretrain_sampled(x, y, t_ids, t_lmq)
                else:
                    tot, (ce1, ce2, spl, alz1) = step_pretrain_exact(x, y)
                mx.eval(state, tot, ce1, ce2, spl, alz1)
                tok_acc += x.size
                if g_step % 400 == 0 or g_step == args.resume_step + 1:
                    dt = max(1e-3, time.time() - t_log)
                    tps = tok_acc / dt
                    tok_acc = 0
                    t_log = time.time()
                    rem_steps = max(0, est_pre_steps - g_step)
                    avg_step_s = (time.time() - t_phase) / max(1, g_step - args.resume_step)
                    eta_h = (rem_steps * avg_step_s) / 3600.0
                    print(
                        f"  [P1 step {g_step:6d}/{est_pre_steps}] ce_t1={float(ce1.item()):.3f} "
                        f"ce_t2={float(ce2.item()):.3f} span_nll={float(spl.item()):.3f} "
                        f"|logZ1|={float(alz1.item()):.3f} tok/s={tps:,.0f} "
                        f"elapsed={(time.time()-t_phase)/60:.1f}m eta={eta_h:.2f}h",
                        flush=True,
                    )
                if g_step % 5000 == 0:
                    mx.clear_cache()
                    v_ce1, v_ce2, v_lz1 = evaluate_model(model, val_loader, pad_id, cos_main, sin_main, qat=False)
                    mx.clear_cache()
                    print(
                        f"  >>> [P1 VAL @ {g_step}] val_ce_t1={v_ce1:.4f} (ppl={math.exp(min(15,v_ce1)):.1f}) "
                        f"val_ce_t2={v_ce2:.4f} (ppl={math.exp(min(15,v_ce2)):.1f}) |logZ1|={v_lz1:.4f}",
                        flush=True,
                    )
                    meta_step = dict(meta_cfg, completed_pretrain_steps=g_step, val_ce_t1=v_ce1, val_ce_t2=v_ce2)
                    save_ckpt(model, ckpt_dir / "v3_pretrain.safetensors", meta_step)
                    t_log = time.time()
                if g_step >= est_pre_steps:
                    break
            if g_step >= est_pre_steps:
                break

        v_ce1, v_ce2, v_lz1 = evaluate_model(model, val_loader, pad_id, cos_main, sin_main, qat=False)
        print(f"[Phase 1 Done] val_ce_t1={v_ce1:.4f} val_ce_t2={v_ce2:.4f} |logZ1|={v_lz1:.4f}", flush=True)
        save_ckpt(model, ckpt_dir / "v3_pretrain.safetensors", meta_cfg)

    # =========================================================================
    # PHASE 2: Viterbi-Aligned Qwen4-35B-A3B Sparse KL + 1:1 Balanced Corpus Replay
    # =========================================================================
    if args.kd_epochs > 0 and (args.kd_dir / "kd_meta.json").exists():
        kd_loader = Qwen4KdLoader(args.kd_dir, bos_id, eos_id, pad_id, batch_size=144)
        kd_steps = kd_loader.num_batches * args.kd_epochs
        if args.max_kd_steps > 0:
            kd_steps = min(kd_steps, args.max_kd_steps)
        sched_kd = optim.cosine_decay(args.lr * 0.25, max(1, kd_steps * 2), args.lr * 0.04)
        opt_kd = optim.AdamW(learning_rate=sched_kd, weight_decay=0.01)
        state_kd = [model.state, opt_kd.state]
        kd_temp = 1.5
        inv_t = 1.0 / kd_temp
        tail_n = float(V - kd_loader.topk)

        def sparse_kl_term_sampled(
            m: UniversalMatFormerLm3,
            u: mx.array,
            ki: mx.array,
            kp: mx.array,
            kt: mx.array,
            kv: mx.array,
            valid: mx.array,
            t_ids: mx.array,
            t_lmq: mx.array,
        ) -> mx.array:
            u_eff, w_eff, b_eff = m.effective_vocab_params(u, qat=False)
            lse = m.sampled_head_tail_logsumexp(
                u_eff, w_eff, b_eff, sampler.head_ids_mx, t_ids, t_lmq, inv_temp=inv_t
            )[..., None]
            ki_logits = m.gather_logits_direct(u_eff, w_eff, b_eff, ki) * inv_t
            lse_safe = mx.maximum(lse, mx.logsumexp(ki_logits, axis=-1, keepdims=True) + 1e-4)
            log_ps_k = ki_logits - lse_safe
            ps_k = mx.exp(log_ps_k)
            ps_tail = mx.maximum(1.0 - mx.sum(ps_k, axis=-1, keepdims=True), 1e-7)

            pt_k = mx.power(mx.maximum(kp, 1e-8), inv_t)
            pt_tail = (tail_n ** (1.0 - inv_t)) * mx.power(mx.maximum(kt, 1e-7), inv_t)
            t_all = mx.concatenate([pt_k, pt_tail], axis=-1)
            t_all = t_all / mx.maximum(mx.sum(t_all, axis=-1, keepdims=True), 1e-7)
            s_log_all = mx.concatenate([log_ps_k, mx.log(ps_tail)], axis=-1)
            kl_bt = mx.sum(t_all * (mx.log(mx.maximum(t_all, 1e-8)) - s_log_all), axis=-1)
            act = (valid & kv).astype(mx.float32)
            return (mx.sum(kl_bt * act) / mx.maximum(mx.sum(act), 1.0)) * (kd_temp * kd_temp)

        def kd_loss_fn(m: UniversalMatFormerLm3, x, y, ki, kp, kt, kv, t_ids, t_lmq):
            u1, u2, aux_moe = m.forward_hidden(x, cos_main, sin_main, qat=False)
            valid = y != pad_id
            l2, ce2, _, _ = compute_exit_ce_sn_margin_sampled(
                m, u2, y, pad_id, conf_mx, sampler.head_ids_mx, sampler.is_in_head_mx,
                t_ids, t_lmq, sn_lambda=0.40, margin_lambda=0.28,
            )
            l1, ce1, alz1, _ = compute_exit_ce_sn_margin_sampled(
                m, u1, y, pad_id, conf_mx, sampler.head_ids_mx, sampler.is_in_head_mx,
                t_ids, t_lmq, sn_lambda=0.40, margin_lambda=0.28,
            )
            kl2 = sparse_kl_term_sampled(m, u2, ki, kp, kt, kv, valid, t_ids, t_lmq)
            kl1 = sparse_kl_term_sampled(m, u1, ki, kp, kt, kv, valid, t_ids, t_lmq)
            span_l = compute_span_lookahead_loss(m, y, pad_id, eos_id, conf_mx, ulogp_mx, cos_span, sin_span, qat=False)
            tot = (0.50 * l2 + 0.50 * kl2) + 0.65 * (0.50 * l1 + 0.50 * kl1) + 0.30 * span_l + 0.01 * aux_moe
            return tot, (ce1, ce2, kl1, alz1)

        def replay_loss_fn(m: UniversalMatFormerLm3, x: mx.array, y: mx.array, t_ids: mx.array, t_lmq: mx.array):
            u1, u2, aux_moe = m.forward_hidden(x, cos_main, sin_main, qat=False)
            l2, ce2, _, _ = compute_exit_ce_sn_margin_sampled(
                m, u2, y, pad_id, conf_mx, sampler.head_ids_mx, sampler.is_in_head_mx,
                t_ids, t_lmq, sn_lambda=0.40, margin_lambda=0.28,
            )
            l1, ce1, alz1, _ = compute_exit_ce_sn_margin_sampled(
                m, u1, y, pad_id, conf_mx, sampler.head_ids_mx, sampler.is_in_head_mx,
                t_ids, t_lmq, sn_lambda=0.40, margin_lambda=0.25,
            )
            span_l = compute_span_lookahead_loss(m, y, pad_id, eos_id, conf_mx, ulogp_mx, cos_span, sin_span, qat=False)
            return l2 + 0.60 * l1 + 0.35 * span_l + 0.01 * aux_moe, (ce1, ce2, span_l, alz1)

        lg_kd = nn.value_and_grad(model, kd_loss_fn)
        lg_rep = nn.value_and_grad(model, replay_loss_fn)

        @partial(mx.compile, inputs=state_kd, outputs=state_kd)
        def step_kd(x, y, ki, kp, kt, kv, t_ids, t_lmq):
            (tot, mets), grads = lg_kd(model, x, y, ki, kp, kt, kv, t_ids, t_lmq)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.2)
            opt_kd.update(model, grads)
            return tot, mets

        @partial(mx.compile, inputs=state_kd, outputs=state_kd)
        def step_kd_replay(xr, yr, t_ids, t_lmq):
            (tot, mets), grads = lg_rep(model, xr, yr, t_ids, t_lmq)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.2)
            opt_kd.update(model, grads)
            return tot, mets

        print(
            f"[Phase 2] Starting Viterbi Qwen4-35B-A3B Sparse KD + 1:1 Multi-Domain Replay for {kd_steps:,} pairs...",
            flush=True,
        )
        replay_iter = train_loader.iter_epoch(shuffle=True, sampler=sampler, prefetch=4)
        ks = 0
        t_p2 = time.time()
        for ep in range(args.kd_epochs):
            for batch in kd_loader.iter_epoch(pad_t=32):
                tk_np, tq_np = sampler.sample_np()
                tot, (ce1, ce2, kl1, alz1) = step_kd(*batch, mx.array(tk_np), mx.array(tq_np))
                try:
                    xr, yr, tr_ids, tr_lmq = next(replay_iter)
                except StopIteration:
                    replay_iter = train_loader.iter_epoch(shuffle=True, sampler=sampler, prefetch=4)
                    xr, yr, tr_ids, tr_lmq = next(replay_iter)
                rtot, (rce1, rce2, rspl, _) = step_kd_replay(xr, yr, tr_ids, tr_lmq)
                mx.eval(state_kd, tot, ce1, ce2, kl1, alz1, rtot, rce1, rce2, rspl)
                ks += 1
                if ks % 250 == 0 or ks == 1:
                    print(
                        f"  [P2 KD+Replay {ks:5d}/{kd_steps}] kd_ce1={float(ce1.item()):.3f} "
                        f"kd_ce2={float(ce2.item()):.3f} kl1={float(kl1.item()):.3f} "
                        f"rep_ce2={float(rce2.item()):.3f} span={float(rspl.item()):.3f} "
                        f"|logZ1|={float(alz1.item()):.3f} elapsed={(time.time()-t_p2)/60:.1f}m",
                        flush=True,
                    )
                if ks >= kd_steps:
                    break
            if ks >= kd_steps:
                break
        v_ce1, v_ce2, v_lz1 = evaluate_model(model, val_loader, pad_id, cos_main, sin_main, qat=False)
        print(f"[Phase 2 Done] val_ce_t1={v_ce1:.4f} val_ce_t2={v_ce2:.4f} |logZ1|={v_lz1:.4f}", flush=True)
        save_ckpt(model, ckpt_dir / "v3_kd.safetensors", meta_cfg)

    # =========================================================================
    # PHASE 3: Bit-Exact Full-Vocab STE INT8 QAT + Whole-Sentence Homophone Margin
    # =========================================================================
    if args.qat_steps > 0:
        mx.clear_cache()
        qat_loader = ViterbiShardLoader(
            shard_dir, "train", bos_id, eos_id, pad_id, batch_scale=min(0.75, args.batch_scale), seed=77
        )
        f32_updates = [
            (k, v.astype(mx.float32))
            for k, v in tree_flatten(model.parameters())
            if isinstance(v, mx.array)
        ]
        model.load_weights(f32_updates, strict=False)
        mx.eval(model.parameters())

        sched_qat = optim.cosine_decay(args.lr * 0.12, args.qat_steps, args.lr * 0.01)
        opt_qat = optim.AdamW(learning_rate=sched_qat, weight_decay=0.005)
        state_qat = [model.state, opt_qat.state]

        def qat_loss_fn(m: UniversalMatFormerLm3, x: mx.array, y: mx.array, flip_rand: mx.array):
            u1, u2, aux_moe = m.forward_hidden(x, cos_main, sin_main, qat=True)
            l2, ce2, _, tlp2 = compute_exit_ce_sn_margin_fast(
                m, u2, y, pad_id, conf_mx, sn_lambda=0.55, margin_lambda=0.30, margin_val=4.0, qat=True
            )
            l1, ce1, alz1, tlp1 = compute_exit_ce_sn_margin_fast(
                m, u1, y, pad_id, conf_mx, sn_lambda=0.55, margin_lambda=0.30, margin_val=4.0, qat=True
            )
            span_l = compute_span_lookahead_loss(m, y, pad_id, eos_id, conf_mx, ulogp_mx, cos_span, sin_span, qat=True)
            seq_m = compute_seq_homophone_margin_loss(
                m, x, y, tlp1, tlp2, flip_rand, pad_id, eos_id, conf_mx, cos_main, sin_main, qat=True
            )
            tot = l2 + 0.65 * l1 + 0.35 * span_l + 0.25 * seq_m + 0.005 * aux_moe
            return tot, (ce1, ce2, span_l, seq_m, alz1)

        lg_qat = nn.value_and_grad(model, qat_loss_fn)

        @partial(mx.compile, inputs=state_qat, outputs=state_qat)
        def step_qat(x: mx.array, y: mx.array, flip_rand: mx.array):
            (tot, mets), grads = lg_qat(model, x, y, flip_rand)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt_qat.update(model, grads)
            return tot, mets

        print(
            f"[Phase 3] Starting Bit-Exact Full-Vocab STE INT8 QAT + Whole-Sentence Homophone Margin for {args.qat_steps:,} steps...",
            flush=True,
        )
        qat_rng = np.random.default_rng(20261228)
        qs = 0
        t_p3 = time.time()
        while qs < args.qat_steps:
            for x, y in qat_loader.iter_epoch(shuffle=True, prefetch=2):
                fr = mx.array(qat_rng.random(y.shape, dtype=np.float32))
                tot, (ce1, ce2, spl, sqm, alz1) = step_qat(x, y, fr)
                mx.eval(state_qat, tot, ce1, ce2, spl, sqm, alz1)
                qs += 1
                if qs % 200 == 0 or qs == 1:
                    print(
                        f"  [P3 QAT {qs:4d}/{args.qat_steps}] ce_t1={float(ce1.item()):.3f} "
                        f"ce_t2={float(ce2.item()):.3f} span={float(spl.item()):.3f} "
                        f"seq_m={float(sqm.item()):.3f} |logZ1|={float(alz1.item()):.3f} "
                        f"elapsed={(time.time()-t_p3)/60:.1f}m",
                        flush=True,
                    )
                if qs >= args.qat_steps:
                    break

        v_ce1, v_ce2, v_lz1 = evaluate_model(model, val_loader, pad_id, cos_main, sin_main, qat=True)
        print(f"[Phase 3 QAT Done] INT8 QAT val_ce_t1={v_ce1:.4f} val_ce_t2={v_ce2:.4f} |logZ1|={v_lz1:.4f}", flush=True)
        save_ckpt(model, ckpt_dir / "v3_qat_final.safetensors", meta_cfg)


if __name__ == "__main__":
    main()
