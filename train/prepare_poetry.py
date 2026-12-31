#!/usr/bin/env python3
"""Curate MIT-licensed classical Chinese poetry & prose (chinese-poetry) into clean
Simplified Chinese training lines, classic couplet pairs, and a strictly disjoint holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from prepare_corpus import is_cjk

FOOTNOTE_RE = re.compile(r"\[\d+\]|【[^】]*】|（[^）]*）|\([^)]*\)|〔[^〕]*〕|〈[^〉]*〉")
SPLIT_SENT_RE = re.compile(r"[。？！?!；;\n\r\t]+")
KEEP_PUNCT_RE = re.compile(r"[，、：:]")
STRIP_DECOR_TRANS = str.maketrans("", "", '“”"\'‘’「」『』《》·•*—…─ ')

# Unambiguous archaic/variant forms common in Quan Tang Shi that may not appear in TSCharacters.
EXTRA_VARIANT_MAP: Dict[str, str] = {
    "牀": "床",
    "峯": "峰",
    "煙": "烟",
    "迴": "回",
    "閒": "闲",
    "裏": "里",
    "臺": "台",
    "纔": "才",
    "羣": "群",
    "劒": "剑",
    "棊": "棋",
    "桮": "杯",
    "柸": "杯",
    "嵗": "岁",
    "溼": "湿",
    "猨": "猿",
    "畧": "略",
    "喫": "吃",
    "覩": "睹",
    "覔": "觅",
    "慙": "惭",
    "爲": "为",
    "衆": "众",
    "於": "于",
    "餘": "余",
    "雲": "云",
    "蘓": "苏",
    "臯": "皋",
    "眞": "真",
    "直": "直",
    "敎": "教",
    "敍": "叙",
    "殽": "肴",
    "飜": "翻",
    "飇": "飙",
    "飈": "飙",
    "鸎": "莺",
    "鶑": "莺",
    "鷗": "鸥",
    "鶩": "鹜",
    "檣": "樯",
    "棹": "棹",
    "嶽": "岳",
    "巖": "岩",
    "岡": "冈",
    "嶺": "岭",
    "渓": "溪",
    "谿": "溪",
    "汙": "污",
    "汚": "污",
    "洩": "泄",
    "踴": "踊",
    "稜": "棱",
    "涼": "凉",
    "凈": "净",
    "淨": "净",
    "卻": "却",
    "卽": "即",
    "旣": "既",
    "歎": "叹",
    "歡": "欢",
    "歸": "归",
    "歷": "历",
    "曆": "历",
    "殘": "残",
    "盡": "尽",
    "着": "着",
    "著": "着",
    "詠": "咏",
    "謠": "谣",
    "辭": "辞",
    "邊": "边",
    "遙": "遥",
    "還": "还",
    "酒": "酒",
    "醉": "醉",
    "鐵": "铁",
    "鐘": "钟",
    "長": "长",
    "門": "门",
    "陽": "阳",
    "陰": "阴",
    "雙": "双",
    "難": "难",
    "雪": "雪",
    "風": "风",
    "飛": "飞",
    "馬": "马",
    "魚": "鱼",
    "鳥": "鸟",
    "鳳": "凤",
    "鳴": "鸣",
    "鴉": "鸦",
    "鴻": "鸿",
    "鶴": "鹤",
    "鷹": "鹰",
    "黃": "黄",
    "龍": "龙",
}

# Classical/literary phrases where T2S must preserve standard Simplified orthography.
POETRY_T2S_PHRASE_OVERRIDES: Dict[str, str] = {
    "乾坤": "乾坤",
    "坤乾": "坤乾",
    "乾隆": "乾隆",
    "乾清": "乾清",
    "沈思": "沉思",
    "沈默": "沉默",
    "沈吟": "沉吟",
    "沈醉": "沉醉",
    "沈舟": "沉舟",
    "沈香": "沉香",
    "沈浮": "沉浮",
    "沈淪": "沉沦",
    "沈重": "沉重",
    "易沈": "易沉",
    "沈水": "沉水",
    "沈澱": "沉淀",
    "沈睡": "沉睡",
    "沈靜": "沉静",
    "沈寂": "沉寂",
    "沈痛": "沉痛",
    "著作": "著作",
    "著名": "著名",
    "顯著": "显著",
    "著書": "著书",
    "土著": "土著",
    "執著": "执着",
    "松柏": "松柏",
    "松風": "松风",
    "蒼松": "苍松",
    "青松": "青松",
    "古松": "古松",
    "白髮": "白发",
    "華髮": "华发",
    "紅顏": "红颜",
    "綠髮": "绿发",
    "鬚髮": "须发",
    "冠髮": "冠发",
    "鍾情": "钟情",
    "鍾山": "钟山",
    "鍾愛": "钟爱",
    "鍾靈": "钟灵",
    "鬱鬱": "郁郁",
    "抑鬱": "抑郁",
    "憂鬱": "忧郁",
    "馥鬱": "馥郁",
    "皇后": "皇后",
    "太后": "太后",
    "天后": "天后",
    "後人": "后人",
    "後來": "后来",
    "今後": "今后",
    "從此": "从此",
    "徵羽": "徵羽",
    "宮商角徵羽": "宫商角徵羽",
    "慰藉": "慰藉",
    "狼藉": "狼藉",
    "憑藉": "凭借",
    "萬里": "万里",
    "千里": "千里",
    "百里": "百里",
    "故里": "故里",
    "鄰里": "邻里",
    "鄉里": "乡里",
    "雲海": "云海",
    "白雲": "白云",
    "青雲": "青云",
    "浮雲": "浮云",
    "孤雲": "孤云",
    "風雲": "风云",
    "行雲": "行云",
    "祥雲": "祥云",
    "雲深": "云深",
    "雲端": "云端",
    "雲間": "云间",
    "雲夢": "云梦",
    "天涯": "天涯",
    "海角": "海角",
    "千載": "千载",
    "萬載": "万载",
    "幾時": "几时",
    "幾許": "几许",
    "幾多": "几多",
    "幾度": "几度",
    "幾回": "几回",
    "幾處": "几处",
    "幾家": "几家",
    "幾重": "几重",
    "茶幾": "茶几",
    "窗明幾淨": "窗明几净",
}

FAMOUS_SONG_POETS: Set[str] = {
    "苏轼", "陆游", "杨万里", "范成大", "欧阳修", "王安石", "辛弃疾", "朱熹",
    "黄庭坚", "李清照", "梅尧臣", "晏殊", "秦观", "林逋", "文天祥", "白玉蟾",
    "曾巩", "司马光", "程颢", "邵雍", "苏辙", "苏洵", "柳永", "周邦彦",
    "姜夔", "贺铸", "晏几道", "张孝祥", "陈与义", "张耒", "晁补之", "叶绍翁",
    "林升", "卢梅坡", "翁卷", "赵师秀", "雷震", "戴复古", "陈师道", "王禹偁",
    "寇准", "范仲淹", "张先", "王令", "孔平仲", "唐庚", "吕本中", "曾几",
    "朱淑真", "李之仪", "魏野", "潘阆", "林景熙", "谢翱", "汪元量", "刘克庄",
    "徐玑", "徐照", "真德秀", "吴文英", "张炎", "王沂孙", "史达祖", "蒋捷",
    "岳飞", "韩世忠", "张元干", "陈亮", "刘过", "严羽", "戴石屏", "洪迈",
}


class OpenCCT2S:
    """Deterministic phrase-first Traditional-to-Simplified converter using local OpenCC dicts."""

    def __init__(self, opencc_dict_dir: Path) -> None:
        self.char_map: Dict[str, str] = {}
        self.phrase_map: Dict[str, str] = {}

        # Load compatibility normalization first, then TSCharacters (later overrides earlier).
        # Note: TWVariants.txt / HKVariants.txt map Standard -> TW/HK (wrong direction!), so skip them.
        for fname in (
            "CJK_Compatibility_Ideographs.txt",
            "TSCharacters.txt",
        ):
            p = opencc_dict_dir / fname
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split("\t")
                    if len(parts) < 2:
                        continue
                    src = parts[0]
                    dst = parts[1].split(" ")[0]
                    if len(src) == 1 and len(dst) == 1 and src != dst:
                        self.char_map[src] = dst

        for src, dst in EXTRA_VARIANT_MAP.items():
            if src not in self.char_map or src in ("爲", "衆", "於", "餘", "雲", "牀", "峯", "煙", "迴", "閒", "裏", "臺", "纔", "羣", "著"):
                self.char_map[src] = dst

        # Multi-char phrases (TWVariantsRevPhrases -> TSPhrases -> POETRY_T2S_PHRASE_OVERRIDES).
        for fname in ("TWVariantsRevPhrases.txt", "TSPhrases.txt"):
            p = opencc_dict_dir / fname
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split("\t")
                    if len(parts) < 2:
                        continue
                    src = parts[0]
                    dst = parts[1].split(" ")[0]
                    if len(src) >= 2 and dst:
                        self.phrase_map[src] = dst

        # Apply T2S character mapping on phrase destinations from TWVariantsRevPhrases so
        # no traditional character survives in phrase_map values.
        for src, dst in list(self.phrase_map.items()):
            if src not in POETRY_T2S_PHRASE_OVERRIDES:
                self.phrase_map[src] = "".join(self.char_map.get(c, c) for c in dst)

        for src, dst in POETRY_T2S_PHRASE_OVERRIDES.items():
            self.phrase_map[src] = dst
            # Also add simplified-key version (e.g. "乾坤") so char_map won't touch it
            self.phrase_map[dst] = dst

        self.max_plen = max((len(k) for k in self.phrase_map), default=1)

    def convert(self, text: str) -> str:
        out: List[str] = []
        n = len(text)
        i = 0
        pmap = self.phrase_map
        cmap = self.char_map
        max_l = min(6, self.max_plen)
        while i < n:
            matched = False
            upper = min(max_l, n - i)
            for l in range(upper, 1, -1):
                sub = text[i : i + l]
                rep = pmap.get(sub)
                if rep is not None:
                    out.append(rep)
                    i += l
                    matched = True
                    break
            if not matched:
                ch = text[i]
                out.append(cmap.get(ch, ch))
                i += 1
        return "".join(out)


def is_bmp_cjk(ch: str) -> bool:
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF


def clean_poetry_line(raw: str, t2s: OpenCCT2S, space_as_comma: bool = False) -> List[str]:
    """Convert raw poetry paragraph into clean Simplified Chinese lines (CJK + '，' only)."""
    if not raw or "□" in raw or "■" in raw or "○" in raw:
        return []
    s = FOOTNOTE_RE.sub("", raw)
    if space_as_comma:
        s = re.sub(r"\s+", "，", s.strip())
    s = s.translate(STRIP_DECOR_TRANS)
    s = KEEP_PUNCT_RE.sub("，", s)
    s = t2s.convert(s)

    out: List[str] = []
    for seg in SPLIT_SENT_RE.split(s):
        seg = re.sub(r"，{2,}", "，", seg).strip("，")
        if not seg:
            continue
        # Reject any line with non-BMP-CJK / non-comma chars (keeps vocabulary clean)
        if not all(ch == "，" or is_bmp_cjk(ch) for ch in seg):
            continue
        cjk_len = sum(1 for ch in seg if ch != "，")
        if cjk_len < 4 or cjk_len > 48:
            continue
        # Drop degenerate single-char clauses repeated everywhere or corrupted lines
        clauses = [c for c in seg.split("，") if c]
        if not clauses:
            continue
        if any(len(c) > 20 for c in clauses):
            continue
        out.append("，".join(clauses))
    return out


def extract_paragraphs_from_json(obj, default_key: str = "paragraphs") -> List[Tuple[str, List[str], bool]]:
    """Return list of (author, paragraphs, space_as_comma) tuples from varied chinese-poetry schemas."""
    results: List[Tuple[str, List[str], bool]] = []

    def walk(node, author: str = "") -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, author)
        elif isinstance(node, dict):
            cur_author = str(node.get("author") or author or "").strip()
            for key in (default_key, "paragraphs", "para", "content"):
                val = node.get(key)
                if isinstance(val, list) and val:
                    if all(isinstance(x, str) for x in val):
                        results.append((cur_author, val, False))
                        return
                    else:
                        walk(val, cur_author)
                        return
                elif isinstance(val, str) and val.strip():
                    results.append((cur_author, [val], False))
                    return
    walk(obj)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate classical Chinese poetry corpus (MIT)")
    parser.add_argument(
        "--poetry-repo",
        type=Path,
        default=Path(__file__).parent / "data/raw/_cache/chinese-poetry",
    )
    parser.add_argument(
        "--opencc-dir",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "deps/opencc/data/dictionary",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent / "data/raw/poetry",
    )
    parser.add_argument("--holdout-poems", type=int, default=300)
    args = parser.parse_args()

    t2s = OpenCCT2S(args.opencc_dir)
    root = args.poetry_repo
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tier-1 Classics (high-value canonical anthologies & prose)
    tier1_files = [
        ("全唐诗/唐诗三百首.json", False),
        ("蒙学/tangshisanbaishou.json", False),
        ("水墨唐诗/shuimotangshi.json", False),
        ("蒙学/qianjiashi.json", False),
        ("宋词/宋词三百首.json", False),
        ("诗经/shijing.json", False),
        ("楚辞/chuci.json", False),
        ("论语/lunyu.json", False),
        ("四书五经/daxue.json", False),
        ("四书五经/zhongyong.json", False),
        ("四书五经/mengzi.json", False),
        ("曹操诗集/caocao.json", False),
        ("纳兰性德/纳兰性德诗集.json", False),
        ("五代诗词/nantang/poetrys.json", False),
        ("蒙学/guwenguanzhi.json", False),
        ("蒙学/sanzijing-new.json", False),
        ("蒙学/dizigui.json", True),
        ("蒙学/shenglvqimeng.json", False),
        ("蒙学/zengguangxianwen.json", False),
        ("蒙学/youxueqionglin.json", False),
        ("蒙学/zhuzijiaxun.json", False),
        ("幽梦影/youmengying.json", False),
    ]
    # Add Huajianji volumes (skip preface)
    for fp in sorted((root / "五代诗词/huajianji").glob("huajianji-[1-9]*.json")):
        tier1_files.append((str(fp.relative_to(root)), False))

    tier0_lines: List[str] = []
    tier0_seen: Set[str] = set()
    tier1_lines: List[str] = []
    tier1_seen: Set[str] = set()
    couplet_pairs: List[Tuple[str, str]] = []
    couplet_seen: Set[Tuple[str, str]] = set()

    def add_line(line: str, bucket: List[str], seen: Set[str], record_couplet: bool = False) -> None:
        if line not in seen:
            seen.add(line)
            bucket.append(line)
        if record_couplet and "，" in line:
            parts = line.split("，")
            for k in range(len(parts) - 1):
                a, b = parts[k], parts[k + 1]
                if 3 <= len(a) <= 10 and 3 <= len(b) <= 10:
                    pair = (a, b)
                    if pair not in couplet_seen:
                        couplet_seen.add(pair)
                        couplet_pairs.append(pair)
                    # Also emit comma-free continuous couplet for Tier-0 classics (<= 16 chars)
                    # so continuous full-sentence typing without comma key hits exact transitions.
                    joined = a + b
                    if len(joined) <= 16 and joined not in seen:
                        seen.add(joined)
                        bucket.append(joined)

    for rel, sp_comma in tier1_files:
        p = root / rel
        if not p.exists():
            print(f"[poetry] warn: missing {rel}")
            continue
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        for _author, paras, _ in extract_paragraphs_from_json(data):
            for raw in paras:
                for ln in clean_poetry_line(raw, t2s, space_as_comma=sp_comma):
                    add_line(ln, tier0_lines, tier0_seen, record_couplet=True)
                    # Also emit standalone 5..9 char half-lines for Tier-0 classics so
                    # typing a single half-line (without comma) is equally strong!
                    if "，" in ln:
                        for cl in ln.split("，"):
                            if 5 <= len(cl) <= 9:
                                add_line(cl, tier0_lines, tier0_seen, record_couplet=False)

    # Special handling for 千字文 (pair consecutive 4-char phrases into 8-char couplets)
    qzw_path = root / "蒙学/qianziwen.json"
    if qzw_path.exists():
        qzw = json.loads(qzw_path.read_text(encoding="utf-8", errors="ignore"))
        paras = qzw.get("paragraphs", [])
        clean_4 = [t2s.convert(x.strip()) for x in paras if len(x.strip()) == 4 and all(is_bmp_cjk(c) for c in t2s.convert(x.strip()))]
        for i in range(0, len(clean_4) - 1, 2):
            ln = f"{clean_4[i]}，{clean_4[i + 1]}"
            add_line(ln, tier0_lines, tier0_seen, record_couplet=True)

    # Promote canonical textbook poems from 全唐诗 / 全宋诗 into Tier-0 by iconic title match
    # (catches poems like 使至塞上 / 游山西村 / 题西林壁 / 小池 / 泊船瓜洲 / 观书有感 / 示儿 / 过零丁洋).
    TEXTBOOK_TITLES: Set[str] = {
        "使至塞上", "游山西村", "题西林壁", "小池", "晓出净慈寺送林子方", "泊船瓜洲",
        "观书有感", "示儿", "过零丁洋", "石灰吟", "竹石", "己亥杂诗", "村居", "所见",
        "惠崇春江晚景", "饮湖上初晴后雨", "六月二十七日望湖楼醉书", "元日", "梅花",
        "春日", "书湖阴先生壁", "四时田园杂兴", "约客", "乡村四月", "游园不值",
        "题临安邸", "雪梅", "三衢道中", "绝句", "春夜喜雨", "江雪", "渔歌子", "忆江南",
        "咏柳", "回乡偶书", "出塞", "凉州词", "芙蓉楼送辛渐", "送元二使安西", "九月九日忆山东兄弟",
        "鹿柴", "竹里馆", "相思", "山居秋暝", "静夜思", "望庐山瀑布", "早发白帝城",
        "赠汪伦", "黄鹤楼送孟浩然之广陵", "将进酒", "蜀道难", "行路难", "望天门山",
        "独坐敬亭山", "闻王昌龄左迁龙标遥有此寄", "登鹳雀楼", "春晓", "悯农", "咏鹅",
        "风", "古朗月行", "赋得古原草送别", "忆江东", "钱塘湖春行", "琵琶行", "长恨歌",
        "清明", "山行", "江南春", "泊秦淮", "赤壁", "秋夕", "乌衣巷", "陋室铭",
        "酬乐天扬州初逢席上见赠", "望洞庭", "浪淘沙", "竹枝词", "望岳", "春望", "登高",
        "茅屋为秋风所破歌", "闻官军收河南河北", "客至", "登岳阳楼", "枫桥夜泊",
        "别董大", "白雪歌送武判官归京", "逢入京使", "登幽州台歌", "送杜少府之任蜀州",
        "黄鹤楼", "题都城南庄", "游子吟", "寒食", "滁州西涧", "逢雪宿芙蓉山主人",
        "寻隐者不遇", "夜雨寄北", "无题", "锦瑟", "乐游原", "嫦娥", "蝉", "马诗",
        "雁门太守行", "早春呈水部张十八员外", "小儿垂钓", "蜂", "江上渔者",
    }

    tier1_seen = set(tier0_seen)
    # Scan Tang poems for textbook titles first -> Tier-0
    for fp in sorted((root / "全唐诗").glob("poet.tang.*.json")):
        data = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
        for item in data:
            if not isinstance(item, dict):
                continue
            title = t2s.convert(str(item.get("title") or "").strip()).split(" ")[0]
            if title in TEXTBOOK_TITLES:
                for raw in item.get("paragraphs") or []:
                    for ln in clean_poetry_line(raw, t2s):
                        add_line(ln, tier0_lines, tier0_seen, record_couplet=True)
                        if "，" in ln:
                            for cl in ln.split("，"):
                                if 5 <= len(cl) <= 9:
                                    add_line(cl, tier0_lines, tier0_seen, record_couplet=False)
    tier1_seen = set(tier0_seen)

    # Famous Song poets from 全唐诗/poet.song.*.json -> Tier-0 if textbook title, else Tier-1!
    famous_song_poems = 0
    for fp in sorted((root / "全唐诗").glob("poet.song.*.json")):
        data = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
        for item in data:
            if not isinstance(item, dict):
                continue
            author = t2s.convert(str(item.get("author") or "").strip())
            title = t2s.convert(str(item.get("title") or "").strip()).split(" ")[0]
            if title in TEXTBOOK_TITLES:
                for raw in item.get("paragraphs") or []:
                    for ln in clean_poetry_line(raw, t2s):
                        add_line(ln, tier0_lines, tier0_seen, record_couplet=True)
                        tier1_seen.add(ln)
                        if "，" in ln:
                            for cl in ln.split("，"):
                                if 5 <= len(cl) <= 9:
                                    add_line(cl, tier0_lines, tier0_seen, record_couplet=False)
                                    tier1_seen.add(cl)
                continue
            if author not in FAMOUS_SONG_POETS:
                continue
            famous_song_poems += 1
            for raw in item.get("paragraphs") or []:
                for ln in clean_poetry_line(raw, t2s):
                    add_line(ln, tier1_lines, tier1_seen, record_couplet=False)

    print(
        f"[poetry] Tier-0 anthologies+textbook: lines={len(tier0_lines)} couplet_pairs={len(couplet_pairs)}\n"
        f"[poetry] Tier-1 famous Song poets: lines={len(tier1_lines)} ({famous_song_poems} poems)",
        flush=True,
    )

    # 2. Tier-2 Broad Classical Corpus: Full Tang + Full Song Ci + Full Yuan Qu
    # Reserve deterministic strictly-disjoint holdout poems from Tang/SongCi!
    tier2_lines: List[str] = []
    tier2_seen: Set[str] = set(tier1_seen)
    holdout_lines: List[str] = []
    holdout_seen: Set[str] = set()

    tier2_sources: List[Path] = []
    tier2_sources.extend(sorted((root / "全唐诗").glob("poet.tang.*.json")))
    if (root / "全唐诗/唐诗补录.json").exists():
        tier2_sources.append(root / "全唐诗/唐诗补录.json")
    tier2_sources.extend(sorted((root / "宋词").glob("ci.song.*.json")))
    if (root / "元曲/yuanqu.json").exists():
        tier2_sources.append(root / "元曲/yuanqu.json")

    for fp in tier2_sources:
        is_holdout_eligible = fp.name.startswith(("poet.tang.", "ci.song."))
        data = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            paras = item.get("paragraphs") or []
            if not paras:
                continue
            poem_lines: List[str] = []
            for raw in paras:
                poem_lines.extend(clean_poetry_line(raw, t2s))
            if not poem_lines:
                continue

            # Deterministic holdout selection (only poems completely unseen in Tier-1)
            poem_key = "|".join(poem_lines[:2])
            h = int(hashlib.blake2b(poem_key.encode("utf-8"), digest_size=4).hexdigest(), 16)
            if (
                is_holdout_eligible
                and len(holdout_lines) < args.holdout_poems
                and (h % 200) == 0
                and all(ln not in tier1_seen for ln in poem_lines)
                and any("，" in ln and 10 <= len(ln) <= 15 for ln in poem_lines)
            ):
                for ln in poem_lines:
                    if "，" in ln and 10 <= len(ln) <= 15 and ln not in holdout_seen:
                        holdout_seen.add(ln)
                        holdout_lines.append(ln)
                        break
                continue

            for ln in poem_lines:
                if ln not in holdout_seen:
                    add_line(ln, tier2_lines, tier2_seen, record_couplet=False)

    # Ensure zero holdout leakage into tier0, tier1, or tier2
    holdout_clean = [
        ln for ln in holdout_lines
        if ln not in tier0_seen and ln not in tier1_seen and ln not in tier2_seen
    ]

    t0_path = args.out_dir / "poetry_tier0_anthologies.txt"
    t1_path = args.out_dir / "poetry_tier1_famous.txt"
    t2_path = args.out_dir / "poetry_tier2_broad.txt"
    cp_path = args.out_dir / "poetry_couplet_pairs.tsv"
    ho_path = args.out_dir / "poetry_holdout_raw.txt"

    t0_path.write_text("\n".join(tier0_lines) + "\n", encoding="utf-8")
    t1_path.write_text("\n".join(tier1_lines) + "\n", encoding="utf-8")
    t2_path.write_text("\n".join(tier2_lines) + "\n", encoding="utf-8")
    cp_path.write_text("\n".join(f"{a}\t{b}" for a, b in couplet_pairs) + "\n", encoding="utf-8")
    ho_path.write_text("\n".join(holdout_clean) + "\n", encoding="utf-8")

    print(
        f"[poetry] wrote:\n"
        f"  {t0_path} ({len(tier0_lines)} lines, {t0_path.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  {t1_path} ({len(tier1_lines)} lines, {t1_path.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  {t2_path} ({len(tier2_lines)} lines, {t2_path.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  {cp_path} ({len(couplet_pairs)} couplets)\n"
        f"  {ho_path} ({len(holdout_clean)} strictly disjoint unseen poems)",
        flush=True,
    )

    # Spot-check iconic classical poetry lines to verify T2S & coverage!
    spot_checks = [
        "床前明月光，疑是地上霜",
        "春眠不觉晓，处处闻啼鸟",
        "落霞与孤鹜齐飞，秋水共长天一色",
        "山重水复疑无路，柳暗花明又一村",
        "明月几时有，把酒问青天",
        "人生若只如初见，何事秋风悲画扇",
        "醉翁之意不在酒，在乎山水之间也",
        "大漠孤烟直，长河落日圆",
        "会当凌绝顶，一览众山小",
        "海内存知己，天涯若比邻",
        "关关雎鸠，在河之洲",
        "天地玄黄，宇宙洪荒",
        "人之初，性本善",
    ]
    all_t0_text = "\n".join(tier0_lines)
    all_t1_text = "\n".join(tier1_lines)
    all_t2_text = "\n".join(tier2_lines)
    hits = 0
    for sc in spot_checks:
        tag = "T0" if sc in all_t0_text else ("T1" if sc in all_t1_text else ("T2" if sc in all_t2_text else "MISS"))
        if tag != "MISS":
            hits += 1
        print(f"  [spot] {tag:4s} | {sc}")
    print(f"[poetry] iconic spot-check: {hits}/{len(spot_checks)}")


if __name__ == "__main__":
    main()
