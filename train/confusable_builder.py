#!/usr/bin/env python3
"""Build [V, K_neg] phonetic homophone & QWERTY touch-neighbor confusable table
(Full Pinyin + Flypy 小鹤双拼 + ZRM 自然码) for Contrastive Typo & Homophone Margin Training."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

QWERTY_NEIGHBORS: Dict[str, str] = {
    "q": "wa",
    "w": "qeas",
    "e": "wrds",
    "r": "etfd",
    "t": "rygf",
    "y": "tuhg",
    "u": "yijh",
    "i": "uokj",
    "o": "iplk",
    "p": "ol",
    "a": "qwsz",
    "s": "awedxz",
    "d": "serfcx",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kop",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
}

FLYPY_FINALS: Dict[str, str] = {
    "iu": "q", "ei": "w", "e": "e", "uan": "r", "ue": "t", "ve": "t",
    "un": "y", "u": "u", "i": "i", "uo": "o", "o": "o", "ie": "p",
    "a": "a", "ong": "s", "iong": "s", "ai": "d", "en": "f", "eng": "g",
    "ang": "h", "an": "j", "uai": "k", "ing": "k", "iang": "l", "uang": "l",
    "ou": "z", "ia": "x", "ua": "x", "ao": "c", "ui": "v", "v": "v",
    "in": "b", "iao": "n", "ian": "m",
}
FLYPY_ZERO_INITIAL: Dict[str, str] = {
    "a": "aa", "e": "ee", "o": "oo", "ai": "ai", "ei": "ei", "ou": "ou",
    "an": "an", "en": "en", "ang": "ah", "eng": "eg", "er": "er",
}

ZRM_FINALS: Dict[str, str] = {
    "iu": "q", "ia": "w", "ua": "w", "e": "e", "uan": "r", "ue": "t", "ve": "t",
    "uai": "y", "ing": "y", "u": "u", "i": "i", "uo": "o", "o": "o", "un": "p",
    "a": "a", "ong": "s", "iong": "s", "iang": "d", "uang": "d", "en": "f",
    "eng": "g", "ang": "h", "an": "j", "ao": "k", "ai": "l",
    "ei": "z", "ie": "x", "iao": "c", "ui": "v", "v": "v",
    "ou": "b", "in": "n", "ian": "m",
}

SYL_CLEAN_RE = re.compile(r"[^a-z]")


def split_initial_final(syl: str) -> Tuple[str, str]:
    if not syl:
        return "", ""
    if syl.startswith(("zh", "ch", "sh")):
        return syl[:2], syl[2:]
    if syl[0] in "bpmfdtnlgkhjqxzcsryw":
        return syl[0], syl[1:]
    return "", syl


def to_double_pinyin(syl: str, finals_map: Dict[str, str], is_flypy: bool) -> str:
    if not syl:
        return ""
    ini, fin = split_initial_final(syl)
    if not ini:
        if is_flypy:
            return FLYPY_ZERO_INITIAL.get(syl, (syl[0] + syl[-1]) if len(syl) >= 2 else (syl * 2))
        if len(syl) == 1:
            return syl + syl
        if len(syl) == 2:
            return syl
        return syl[0] + finals_map.get(syl, syl[-1])
    ini_key = {"zh": "v", "ch": "i", "sh": "u"}.get(ini, ini)
    if ini in ("j", "q", "x", "y") and fin == "u":
        fin_lookup = "u"
    elif ini in ("j", "q", "x", "y") and fin == "ue":
        fin_lookup = "ue"
    else:
        fin_lookup = fin
    fk = finals_map.get(fin_lookup)
    if not fk:
        return ""
    return ini_key + fk


def fuzzy_syllable_variants(syl: str) -> List[str]:
    out: List[str] = []
    if syl.startswith("zh"):
        out.append("z" + syl[2:])
    elif syl.startswith("z"):
        out.append("zh" + syl[1:])
    if syl.startswith("ch"):
        out.append("c" + syl[2:])
    elif syl.startswith("c"):
        out.append("ch" + syl[1:])
    if syl.startswith("sh"):
        out.append("s" + syl[2:])
    elif syl.startswith("s"):
        out.append("sh" + syl[1:])
    if syl.startswith("n") and len(syl) > 1:
        out.append("l" + syl[1:])
    elif syl.startswith("l") and len(syl) > 1:
        out.append("n" + syl[1:])

    if syl.endswith("ing"):
        out.append(syl[:-3] + "in")
    elif syl.endswith("in"):
        out.append(syl[:-2] + "ing")
    elif syl.endswith("eng"):
        out.append(syl[:-3] + "en")
    elif syl.endswith("en"):
        out.append(syl[:-2] + "eng")
    elif syl.endswith("ang"):
        out.append(syl[:-3] + "an")
    elif syl.endswith("an") and not syl.endswith(("ian", "uan")):
        out.append(syl[:-2] + "ang")
    return out


def clean_dict_pinyin(raw_code: str) -> Tuple[str, ...]:
    syls: List[str] = []
    for part in raw_code.strip().split():
        base = part.split(";")[0].lower()
        base = base.replace("ü", "v")
        base = SYL_CLEAN_RE.sub("", base)
        if not base:
            return ()
        syls.append(base)
    return tuple(syls)


def build_or_load_confusable_table(
    vocab_dir: Path,
    rime_dict_dirs: Sequence[Path],
    k_neg: int = 8,
) -> np.ndarray:
    """Build or load cached [V, k_neg] int32 confusable token ID table."""
    cache_path = vocab_dir / f"confusables_k{k_neg}.npy"
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    V = int(vocab_meta["vocab_size"])
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (V, k_neg):
            return arr.astype(np.int32)

    id_to_token: List[str] = vocab_meta["id_to_token"]
    sp = vocab_meta["special_ids"]
    pad_id = int(sp["pad"])
    special_set = set(int(v) for v in sp.values())
    unigram_logp = np.load(vocab_dir / "unigram_logp.npy").astype(np.float32)

    tok_to_id: Dict[str, int] = {
        tok: idx for idx, tok in enumerate(id_to_token) if idx not in special_set and tok
    }

    word_pinyins: Dict[int, Tuple[str, ...]] = {}
    char_pinyin: Dict[str, str] = {}
    char_best_w: Dict[str, int] = {}

    for ddir in rime_dict_dirs:
        if not ddir or not ddir.exists():
            continue
        for fp in sorted(ddir.rglob("*.dict.yaml")):
            if "english" in fp.name or "mixedcode" in fp.name or "reverse" in fp.name:
                continue
            in_body = False
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    if not in_body:
                        if s == "...":
                            in_body = True
                        continue
                    parts = s.split("\t")
                    if len(parts) < 2:
                        continue
                    w = parts[0].strip()
                    vid = tok_to_id.get(w)
                    if vid is None and len(w) != 1:
                        continue
                    py = clean_dict_pinyin(parts[1])
                    if not py or len(py) != len(w):
                        continue
                    weight = 0
                    if len(parts) >= 3:
                        try:
                            weight = int(float(parts[2].strip()))
                        except ValueError:
                            weight = 0
                    if len(w) == 1 and weight >= char_best_w.get(w, -1):
                        char_pinyin[w] = py[0]
                        char_best_w[w] = weight
                    if vid is not None and vid not in word_pinyins:
                        word_pinyins[vid] = py

    # Fill missing multi-char in-vocab words compositionally from single-char pinyins
    for tok, vid in tok_to_id.items():
        if vid in word_pinyins:
            continue
        if all(ch in char_pinyin for ch in tok):
            word_pinyins[vid] = tuple(char_pinyin[ch] for ch in tok)

    # Build inverted indices sorted descending by unigram_logp
    by_pinyin: Dict[Tuple[str, ...], List[int]] = {}
    by_flypy: Dict[str, List[int]] = {}
    by_zrm: Dict[str, List[int]] = {}
    by_full_str: Dict[str, List[int]] = {}

    ranked_vids = sorted(word_pinyins.keys(), key=lambda i: float(-unigram_logp[i]))
    word_flypy: Dict[int, str] = {}
    word_zrm: Dict[int, str] = {}
    word_full: Dict[int, str] = {}

    for vid in ranked_vids:
        py = word_pinyins[vid]
        lst = by_pinyin.setdefault(py, [])
        if len(lst) < 10:
            lst.append(vid)

        fp_parts = [to_double_pinyin(s, FLYPY_FINALS, True) for s in py]
        if all(len(p) == 2 for p in fp_parts):
            fc = "".join(fp_parts)
            word_flypy[vid] = fc
            flst = by_flypy.setdefault(fc, [])
            if len(flst) < 6:
                flst.append(vid)

        zr_parts = [to_double_pinyin(s, ZRM_FINALS, False) for s in py]
        if all(len(p) == 2 for p in zr_parts):
            zc = "".join(zr_parts)
            word_zrm[vid] = zc
            zlst = by_zrm.setdefault(zc, [])
            if len(zlst) < 6:
                zlst.append(vid)

        if len(py) <= 3:
            fstr = "".join(py)
            if len(fstr) <= 14:
                word_full[vid] = fstr
                plst = by_full_str.setdefault(fstr, [])
                if len(plst) < 5:
                    plst.append(vid)

    table = np.full((V, k_neg), pad_id, dtype=np.int32)
    covered = 0

    for vid in ranked_vids:
        py = word_pinyins[vid]
        tok_len = len(id_to_token[vid])
        own_uni = float(unigram_logp[vid])
        cands: List[int] = []
        seen: Set[int] = {vid}

        def try_add(other_id: int, max_count: int) -> None:
            if len(cands) >= max_count or other_id in seen:
                return
            if len(id_to_token[other_id]) != tok_len:
                return
            # Avoid ultra-obscure noise distractors more than 7 nats rarer than target
            if float(unigram_logp[other_id]) < own_uni - 6.5:
                return
            seen.add(other_id)
            cands.append(other_id)

        # 1. Exact homophones (up to 4)
        for hid in by_pinyin.get(py, ()):
            try_add(hid, 4)

        # 2. 1-syllable fuzzy-pinyin confusables (zh/z, in/ing, en/eng, n/l)
        if len(cands) < 5 and len(py) <= 4:
            for pos_i, s in enumerate(py):
                for vs in fuzzy_syllable_variants(s):
                    alt_py = py[:pos_i] + (vs,) + py[pos_i + 1 :]
                    for fid in by_pinyin.get(alt_py, ())[:2]:
                        try_add(fid, 5)
                if len(cands) >= 5:
                    break

        # 3. Flypy (小鹤双拼) 1-key QWERTY adjacent touch neighbors
        fc = word_flypy.get(vid)
        if fc and len(cands) < k_neg:
            for pos_i, ch in enumerate(fc):
                for nb in QWERTY_NEIGHBORS.get(ch, ""):
                    alt_fc = fc[:pos_i] + nb + fc[pos_i + 1 :]
                    for nid in by_flypy.get(alt_fc, ())[:2]:
                        try_add(nid, k_neg - 1)
                    if len(cands) >= k_neg - 1:
                        break
                if len(cands) >= k_neg - 1:
                    break

        # 4. ZRM (自然码) & Full-Pinyin 1-key QWERTY adjacent touch neighbors
        zc = word_zrm.get(vid)
        if zc and len(cands) < k_neg:
            for pos_i, ch in enumerate(zc):
                for nb in QWERTY_NEIGHBORS.get(ch, ""):
                    alt_zc = zc[:pos_i] + nb + zc[pos_i + 1 :]
                    for nid in by_zrm.get(alt_zc, ())[:1]:
                        try_add(nid, k_neg)
                    if len(cands) >= k_neg:
                        break
                if len(cands) >= k_neg:
                    break

        fstr = word_full.get(vid)
        if fstr and len(cands) < k_neg:
            for pos_i, ch in enumerate(fstr):
                for nb in QWERTY_NEIGHBORS.get(ch, ""):
                    alt_fs = fstr[:pos_i] + nb + fstr[pos_i + 1 :]
                    for nid in by_full_str.get(alt_fs, ())[:1]:
                        try_add(nid, k_neg)
                    if len(cands) >= k_neg:
                        break
                if len(cands) >= k_neg:
                    break

        if cands:
            covered += 1
            for j, cid in enumerate(cands[:k_neg]):
                table[vid, j] = cid

    np.save(cache_path, table)
    print(
        f"[confusables] built {table.shape} phonetic+Flypy+ZRM+FullPinyin neighbor table: "
        f"covered={covered}/{len(tok_to_id)} ({100.0 * covered / max(1, len(tok_to_id)):.1f}%) -> {cache_path}",
        flush=True,
    )
    return table
