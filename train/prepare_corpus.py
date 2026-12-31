#!/usr/bin/env python3
"""Step 1: Strict punctuation-respecting corpus cleaning, safety/PII filtering, and leak-free splits."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Deque, Iterable, Iterator, List, Optional, Set

HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PEM_OR_KEY_RE = re.compile(r"-----\s*BEGIN\s+[A-Z0-9 ]+-----", re.IGNORECASE)
LONG_BASE64_RE = re.compile(r"[A-Za-z0-9+/=]{32,}")
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
EMOJI_SPAM_RE = re.compile(r"[\U0001F300-\U0001FAFF]{4,}")
CJK_SPACE_RE = re.compile(
    r"(?<=[\u3400-\u9fff\uf900-\ufaff，。？！；：、（）《》“”「」『』…—～])\s+"
    r"(?=[\u3400-\u9fff\uf900-\ufaff，。？！；：、（）《》“”「」『』…—～])"
)
# Split on all clause/sentence/parenthetical/heading boundaries so adjacent headings
# or parenthetical notes NEVER glue onto neighboring words.
SENT_SPLIT_RE = re.compile(r"[。？！?!；;：:\n\r\t…—–~～\(\)（）\[\]【】\|/\\]+")
LEADING_LIST_NUM_RE = re.compile(r"^\s*(?:第?[一二三四五六七八九十百千万0-9]+[、.．]|#{1,6}\s+)")
ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
LONG_CHAR_REPEAT_RE = re.compile(r"(.)\1{4,}")

# Conservative content-safety blacklist for iOS App Store compliance.
DEFAULT_BLACKLIST = {
    "操你妈", "草泥马", "傻逼", "妈逼", "鸡巴", "约炮", "裸聊", "色情",
    "黄片", "毛片", "嫖娼", "卖淫", "赌博", "博彩", "网赌", "冰毒",
    "海洛因", "办假证", "代开发票", "迷药", "枪支弹药", "滚蛋", "去死",
    "尼玛", "卧槽", "他妈的", "操蛋", "装逼", "逼逼", "骚货", "贱人",
    "狗日的", "王八蛋", "草你", "日你", "干死", "智障", "脑残", "死全家",
}

# Filter out AI-assistant prose templates, scripted bots, spam ads, and encyclopedia bio boilerplate.
NOISE_TEMPLATES = (
    "希望这些信息",
    "希望对你有帮助",
    "以下是一些",
    "作为一个人工智能",
    "没有查到符合",
    "关注公众号",
    "微信公众号",
    "点击下方",
    "转发抽奖",
    "加微信",
    "私信我",
    "复制链接",
    "图源网络",
    "侵删",
    "展开全文",
    "查看原文",
    "责任编辑",
    "本文来源",
    "谢邀",
    "题主",
    "匿名用户",
    "以上回答",
    "出生于",
    "逝世于",
    "搬个小板凳",
)

# Quote/book marks safe to unwrap when interior is pure Chinese.
STRIP_QUOTES_TRANS = str.maketrans("", "", '“”"\'‘’「」『』《》〈〉·•*')


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF)


def collapse_cjk_spaces(text: str) -> str:
    # Run twice for consecutive single-char tokens separated by spaces ("我 在 家" -> "我在家").
    s = CJK_SPACE_RE.sub("", text)
    s = CJK_SPACE_RE.sub("", s)
    return s


def normalize_text(text: str) -> str:
    chars = []
    for ch in text:
        cp = ord(ch)
        if 0xFF01 <= cp <= 0xFF5E:
            chars.append(chr(cp - 0xFEE0))
        elif cp == 0x3000:
            chars.append(" ")
        else:
            chars.append(ch)
    s = "".join(chars)
    s = CODE_FENCE_RE.sub("\n", s)
    s = HTML_TAG_RE.sub("\n", s)
    s = URL_RE.sub("\n", s)
    s = EMAIL_RE.sub("\n", s)
    s = collapse_cjk_spaces(s)
    s = s.replace(",", "，").replace("、", "，")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s


def has_pii_or_unsafe(line: str, blacklist: Set[str]) -> bool:
    if PEM_OR_KEY_RE.search(line):
        return True
    if LONG_BASE64_RE.search(line):
        return True
    if PHONE_RE.search(line) or ID_CARD_RE.search(line) or BANK_CARD_RE.search(line):
        return True
    if EMOJI_SPAM_RE.search(line):
        return True
    for bad in blacklist:
        if bad and bad in line:
            return True
    return False


def has_noise_template(seg: str) -> bool:
    for tpl in NOISE_TEMPLATES:
        if tpl in seg:
            return True
    return False


def clean_sentence(raw: str) -> str:
    s = LEADING_LIST_NUM_RE.sub("", raw).strip()
    if not s:
        return ""
    if has_noise_template(s):
        return ""
    # Reject clauses with embedded ASCII letters or digits instead of deleting them
    # mid-sentence and gluing surrounding words into broken fragments ("第1步" -> "第步").
    if ASCII_ALNUM_RE.search(s):
        return ""
    s = s.translate(STRIP_QUOTES_TRANS).strip()
    if not s or LONG_CHAR_REPEAT_RE.search(s):
        return ""

    # Require every remaining non-whitespace char to be CJK or Chinese comma,
    # guaranteeing ZERO silent deletion/gluing of unknown symbols.
    kept: List[str] = []
    cjk_chars: List[str] = []
    for ch in s:
        if is_cjk(ch):
            kept.append(ch)
            cjk_chars.append(ch)
        elif ch == "，":
            if kept and kept[-1] != "，":
                kept.append("，")
        elif ch.isspace():
            continue
        else:
            # Unexpected punctuation/emoji/symbol inside clause: reject instead of gluing.
            return ""

    while kept and kept[0] == "，":
        kept.pop(0)
    while kept and kept[-1] == "，":
        kept.pop()
    cleaned = "".join(kept)
    if not cleaned:
        return ""
    cjk_count = len(cjk_chars)
    if cjk_count < 3 or cjk_count > 96:
        return ""
    # Drop pure filler repetitions like "哈哈哈" / "嗯嗯嗯" / "啊啊啊".
    if len(set(cjk_chars)) < 2:
        return ""
    # Reject comma-only enumeration lists (e.g. textbook TOCs "变速器，分动器，制动器，转向器").
    comma_count = cleaned.count("，")
    if comma_count >= 4 and (cjk_count / (comma_count + 1)) < 4.5:
        return ""
    return cleaned


def iter_file_lines(fp: Path) -> Iterator[str]:
    with fp.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if fp.suffix.lower() == ".jsonl":
                try:
                    obj = json.loads(line)
                    if isinstance(obj, list):
                        for utt in obj:
                            if isinstance(utt, str):
                                yield utt
                    elif isinstance(obj, dict):
                        for k in ("text", "content", "sentence", "utterance", "问", "答"):
                            if isinstance(obj.get(k), str):
                                yield obj[k]
                except json.JSONDecodeError:
                    continue
            else:
                yield line


def iter_raw_lines(directory: Path) -> Iterable[str]:
    if not directory or not directory.exists():
        return
    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".jsonl", ".json", ".tsv"}
    )
    if not files:
        return
    queue: Deque[Iterator[str]] = collections.deque(iter_file_lines(fp) for fp in files)
    try:
        while queue:
            it = queue.popleft()
            try:
                yield next(it)
                queue.append(it)
            except StopIteration:
                pass
    finally:
        for it in queue:
            close_fn = getattr(it, "close", None)
            if close_fn is not None:
                close_fn()


def iter_rime_dict_entries(rime_dict_dir: Optional[Path]) -> Iterable[str]:
    if not rime_dict_dir or not rime_dict_dir.exists():
        return
    for fp in sorted(rime_dict_dir.rglob("*")):
        if not fp.is_file():
            continue
        if not (fp.name.endswith(".dict.yaml") or fp.name == "essay.txt"):
            continue
        in_body = fp.name == "essay.txt"
        with fp.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if not in_body:
                    if s == "...":
                        in_body = True
                    continue
                word = s.split("\t")[0].strip()
                if word and all(is_cjk(c) for c in word):
                    yield word


def extract_sentences(directory: Optional[Path], blacklist: Set[str], max_bytes: int) -> List[str]:
    if not directory or not directory.exists() or max_bytes <= 0:
        return []
    out: List[str] = []
    acc_bytes = 0
    for raw_line in iter_raw_lines(directory):
        if has_pii_or_unsafe(raw_line, blacklist):
            continue
        norm = normalize_text(raw_line)
        for seg in SENT_SPLIT_RE.split(norm):
            seg = seg.strip()
            if not seg or has_pii_or_unsafe(seg, blacklist):
                continue
            cleaned = clean_sentence(seg)
            if cleaned and not has_pii_or_unsafe(cleaned, blacklist):
                out.append(cleaned)
                acc_bytes += len(cleaned.encode("utf-8")) + 1
                if acc_bytes >= max_bytes:
                    return out
    return out


def take_by_bytes(pool: List[str], budget: int) -> List[str]:
    if not pool or budget <= 0:
        return []
    res: List[str] = []
    used = 0
    for s in pool:
        b = len(s.encode("utf-8")) + 1
        res.append(s)
        used += b
        if used >= budget:
            break
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare spotless human Chinese corpus splits for MicroImeGRU")
    parser.add_argument("--spoken-dir", type=Path, default=None)
    parser.add_argument("--written-dir", type=Path, default=None)
    parser.add_argument("--formal-dir", type=Path, default=None)
    parser.add_argument("--rime-dict-dir", type=Path, default=None)
    parser.add_argument("--blacklist-file", type=Path, default=None)
    parser.add_argument("--max-mb", type=float, default=350.0)
    parser.add_argument("--spoken-ratio", type=float, default=0.55)
    parser.add_argument("--written-ratio", type=float, default=0.35)
    parser.add_argument("--formal-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    blacklist = set(DEFAULT_BLACKLIST)
    if args.blacklist_file and args.blacklist_file.exists():
        with args.blacklist_file.open("r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith("#"):
                    blacklist.add(w)

    target_bytes = int(max(0.05, args.max_mb) * 1024 * 1024)
    has_spoken = bool(args.spoken_dir and args.spoken_dir.exists())
    has_written = bool(args.written_dir and args.written_dir.exists())
    has_formal = bool(args.formal_dir and args.formal_dir.exists())

    # Normalize ratios across available source directories.
    w_s = args.spoken_ratio if has_spoken else 0.0
    w_w = args.written_ratio if has_written else 0.0
    w_f = args.formal_ratio if has_formal else 0.0
    w_sum = w_s + w_w + w_f
    if w_sum <= 0.0:
        raise SystemExit("Error: no valid corpus directory provided")
    spoken_budget = int(target_bytes * (w_s / w_sum))
    written_budget = int(target_bytes * (w_w / w_sum))
    formal_budget = int(target_bytes * (w_f / w_sum))

    # Over-collect before global deduplication.
    spoken_raw = extract_sentences(args.spoken_dir, blacklist, int(spoken_budget * 1.45)) if has_spoken else []
    written_raw = extract_sentences(args.written_dir, blacklist, int(written_budget * 1.35)) if has_written else []
    formal_raw = extract_sentences(args.formal_dir, blacklist, int(formal_budget * 1.35)) if has_formal else []

    seen: Set[bytes] = set()

    def dedup(items: List[str]) -> List[str]:
        res: List[str] = []
        for s in items:
            h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
            if h not in seen:
                seen.add(h)
                res.append(s)
        return res

    spoken = dedup(spoken_raw)
    written = dedup(written_raw)
    formal = dedup(formal_raw)
    if not spoken and not written and not formal:
        raise SystemExit("Error: no valid sentences extracted")

    rng.shuffle(spoken)
    rng.shuffle(written)
    rng.shuffle(formal)

    chosen_spoken = take_by_bytes(spoken, spoken_budget)
    chosen_written = take_by_bytes(written, written_budget)
    chosen_formal = take_by_bytes(formal, formal_budget)

    # Strictly disjoint real human spoken test set (~10,000 sentences for large corpora).
    spoken_pool = chosen_spoken if chosen_spoken else (chosen_written or chosen_formal)
    n_test = min(10000, max(20, int(len(spoken_pool) * 0.005)), max(1, len(spoken_pool) // 5))
    test_spoken = spoken_pool[:n_test]
    test_set = set(test_spoken)

    remaining = [
        s for s in (chosen_spoken[n_test:] + chosen_written + chosen_formal) if s not in test_set
    ]
    rng.shuffle(remaining)
    n_val = min(10000, max(20, int(len(remaining) * 0.005)), max(1, len(remaining) // 5))
    val_sents = remaining[:n_val]
    train_sents = remaining[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.txt", train_sents), ("val.txt", val_sents), ("test_spoken.txt", test_spoken)):
        out_path = args.out_dir / name
        with out_path.open("w", encoding="utf-8") as f:
            for s in data:
                f.write(s + "\n")

    def mb_of(lines: List[str]) -> float:
        return sum(len(s.encode("utf-8")) + 1 for s in lines) / (1024 * 1024)

    print(
        f"[prepare_corpus] spoken={len(chosen_spoken)} ({mb_of(chosen_spoken):.1f}MB) "
        f"written={len(chosen_written)} ({mb_of(chosen_written):.1f}MB) "
        f"formal={len(chosen_formal)} ({mb_of(chosen_formal):.1f}MB) | "
        f"train={len(train_sents)} ({mb_of(train_sents):.1f}MB) "
        f"val={len(val_sents)} test_spoken={len(test_spoken)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
