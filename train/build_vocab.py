#!/usr/bin/env python3
"""Step 2 (RIMELM02): Build 96K/128K Marisa vocabulary (key_id-ordered), unigram_logp,
dedicated association utility head (assoc_utility.npy + assoc_flags.npy), and S2T/T2S tables."""

from __future__ import annotations

import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import jieba
import marisa_trie
import numpy as np

from prepare_corpus import DEFAULT_BLACKLIST, is_cjk

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "，"]

ASSOC_FLAG_STOPWORD = 1 << 0
ASSOC_FLAG_CONVERSATIONAL_PHRASE = 1 << 1
ASSOC_FLAG_PROPER_OR_IDIOM = 1 << 2

# Core single-char non-standalone grammatical glue flagged for the dedicated association
# utility head (never penalizes sentence-making, and preserves natural conversational 1-char
# completions like 你/了/想/去/吃/看/好/吗/吧/信/博).
CORE_PARTICLE_STOPWORDS: Set[str] = set("的地得着之和与及或而所被把向从于")
FUNCTION_1CHAR_STOPWORDS: Set[str] = CORE_PARTICLE_STOPWORDS | set(
    "其乃且亦并既虽因如若某每各该此彼"
)
CONVERSATIONAL_1CHAR_ALLOW: Set[str] = set(
    "你您我他她了啦吗吧呢呀啊想去看吃买说做走来好行对是没不有在到会能要给让带找等谢信博影果脑"
)

LOW_UTILITY_2CHAR_FUNCTION: Set[str] = {
    "这个", "那个", "一个", "一些", "一点", "一下", "这种", "那种", "这些", "那些",
    "因为", "所以", "但是", "如果", "虽然", "或者", "而且", "并且", "以及", "不过",
    "就是", "还是", "不是", "只是", "可是", "然后", "于是", "因此", "此外", "其中",
}

# High-value conversational 2..4-char phrases prioritized for natural next-word association.
CONVERSATIONAL_ASSOC_PHRASES: Set[str] = {
    "不早了", "打扰了", "打扰一下", "麻烦了", "辛苦了", "太好了", "收到了", "出发了",
    "到家了", "下班了", "上班了", "睡觉了", "起床了", "回来了", "吃饭了", "搞定了",
    "拜托了", "久等了", "破费了", "见笑了", "承让了", "客气了", "不客气", "没问题",
    "没关系", "不要紧", "无所谓", "不好意思", "对不起", "谢谢你", "谢谢您", "多谢了",
    "周末愉快", "节日快乐", "生日快乐", "新年快乐", "中秋快乐", "国庆快乐", "早点休息",
    "注意安全", "一路顺风", "一路平安", "照顾自己", "保持联系", "下次再约", "不见不散",
    "早上好", "上午好", "中午好", "下午好", "晚上好", "晚安啦", "早安呀", "明天见",
    "回头见", "一会儿见", "等一下", "稍等一下", "看一看", "想一想", "试一试", "聊一聊",
    "没毛病", "安排上", "真不错", "太棒了", "辛苦啦", "收到啦", "好的呢", "好滴呢",
    "没空啊", "在忙吗", "吃了吗", "睡了吗", "到哪了", "怎么了", "怎么办", "怎么样",
    "为什么", "什么时候", "在哪里", "多少钱", "来得及", "来不及", "受不了", "差不多",
    "不一定", "说不定", "怪不得", "恨不得", "总而言之", "换句话说", "与此同时", "无论如何",
    "除此之外", "一般来说", "总体来说", "敬请期待", "供参考", "请查收", "请稍候", "请放心",
}

# True daily lexical words explicitly protected from pronoun/particle heuristics.
PROTECTED_DAILY_WORDS: Set[str] = CONVERSATIONAL_ASSOC_PHRASES | {
    "我们", "你们", "他们", "她们", "它们", "咱们", "我俩", "你俩", "他俩", "咱俩",
    "你好", "您好", "自我", "我国", "我校", "我方", "我军", "他人", "自己", "大家",
    "好的", "是的", "真的", "有的", "目的", "的确", "为了", "不了", "对了", "好了",
    "算了", "罢了", "除了", "得了", "行了", "好吧", "行吧", "干嘛", "了解", "了事",
    "了结", "了然", "了得", "了悟", "昨天", "今天", "明天", "前天", "后天", "上班",
    "下班", "加班", "调休", "双休", "回家", "吃饭", "睡觉", "没事", "难过", "开心",
    "真好", "早安", "晚安", "不错", "马上", "赶紧", "终于", "刚才", "刚刚", "现在",
    "以前", "以后", "最近", "周末", "早上", "上午", "中午", "下午", "晚上", "半夜",
    "时候", "时间", "工作", "学习", "生活", "问题", "办法", "意思", "关系", "消息",
    "电话", "视频", "微信", "手机", "电脑", "朋友", "家人", "同事", "老板", "老师",
    "同学", "天气", "下雨", "晴天", "外面", "里面", "前面", "后面", "上面", "下面",
    "旁边", "对面", "附近", "地方", "东西", "电影", "音乐", "游戏", "咖啡", "奶茶",
    "外卖", "火锅", "烧烤", "地铁", "高铁", "飞机", "酒店", "医院", "学校", "公司",
    "家里", "觉得", "希望", "喜欢", "知道", "谢谢", "抱歉", "麻烦", "打扰", "辛苦",
    "保重", "再见", "拜拜", "可以", "没有", "已经", "一起", "一下", "一点", "一些",
    "一个", "一直", "一般", "一定", "一样", "这个", "那个", "什么", "怎么", "这么",
    "那么", "不是", "应该", "可能", "因为", "所以", "但是", "如果", "虽然", "就是",
    "还是", "或者", "正在", "其实", "不过", "而且", "比较", "非常", "特别", "确实",
    "实在", "大概", "整句", "整段", "整篇", "超支", "微博", "知乎", "靠谱", "吐槽",
    "好用", "淡定", "生产力", "新质", "大模型", "智能体", "云计算", "大数据", "芯片",
    "半导体", "客户端", "服务器", "数据库", "输入法", "语言模型", "神经网络", "纠错",
    "开玩笑", "一会儿", "一方面", "越来越", "忍不住", "看起来", "听起来", "说起来",
    "想起来", "有没有", "是不是", "能不能", "会不会", "要不要", "好不好", "对不对",
    "行不行", "男朋友", "女朋友", "小时候", "普通话", "互联网", "人工智能", "朋友圈",
    "小红书", "性价比", "电影院", "图书馆", "火车站", "飞机场", "身份证", "二维码",
    "小程序", "新能源", "打工人", "上班族", "开开心心", "平平安安", "顺顺利利",
    "健健康康", "快快乐乐", "高高兴兴", "实事求是", "一模一样", "理所当然", "莫名其妙",
    "顺其自然", "不可思议", "迫不及待", "一见钟情", "小心翼翼", "半途而废", "千方百计",
    "全心全意", "脚踏实地", "胡说八道", "自言自语", "稀里糊涂", "乱七八糟", "马马虎虎",
    "简简单单", "明明白白", "清清楚楚", "认认真真", "老老实实", "实实在在", "确确实实",
    "怎么回事", "不好说", "不怎么", "一下子", "一块儿", "没什么", "不得不", "难怪",
    "在梦里", "梦里", "梦想", "想到", "经常", "就像", "黄鹤楼", "孟浩然", "广陵",
    # Curated high-frequency classical poetry & literary lexicon (Stage 2)
    "明月", "清风", "落霞", "孤鹜", "秋水", "长天", "天涯", "故人", "长河", "孤烟",
    "绝顶", "扁舟", "斜阳", "残月", "相思", "红豆", "白发", "青天", "碧水", "黄昏",
    "西风", "独酌", "沧海", "昆仑", "江南", "长安", "洛阳", "扬州", "姑苏", "赤壁",
    "岳阳", "洞庭", "巫山", "浔阳", "婵娟", "茱萸", "琵琶", "芙蓉", "潇湘", "玉门关",
    "阳关", "楼兰", "阴山", "寒山寺", "杏花村", "鹦鹉洲", "白帝城", "鹳雀楼", "蓬蒿",
    "金樽", "云帆", "蓑笠", "寒江", "三春晖", "画扇", "阑珊", "汗青", "知否", "绿肥红瘦",
    "东篱", "南山", "雎鸠", "蒹葭", "伊人", "求索", "伏枥", "洪荒", "玄黄", "山重水复",
    "柳暗花明", "落花", "春风", "秋风", "寒山", "青苔", "清泉", "明月光", "地上霜",
    "闻啼鸟", "一层楼", "千里目", "万里船", "千秋雪", "白鹭", "黄鹂", "翠柳", "广厦",
    "寒士", "欢颜", "彩凤", "灵犀", "西窗烛", "巴山", "夜雨", "霜叶", "杏花", "后庭花",
    "病树", "沉舟", "王谢", "寻常", "碧霄", "梨花", "乌啼", "渔火", "钟声", "汉阳",
    "芳草", "烟波", "乡关", "潮水", "剪刀", "夜光杯", "沙场", "征战", "悲欢离合",
    "阴晴圆缺", "西湖", "西子", "淡妆浓抹", "庐山", "真面目", "鸭先知", "大江东去",
    "风流人物", "两茫茫", "徐行", "中原", "躬行", "小荷", "尖尖角", "蜻蜓", "莲叶",
    "荷花", "浮云", "源头", "活水", "东风", "万紫千红", "千百度", "蓦然回首", "灯火阑珊",
    "挑灯看剑", "连营", "丹心", "燕归来", "朝朝暮暮", "憔悴", "人杰", "鬼雄", "春水",
    "离愁", "初见", "醉翁", "山水之间", "窈窕淑女", "君子好逑", "修远兮", "老骥伏枥",
    "志在千里", "壮心不已", "对酒当歌", "人生几何", "悠然", "自强不息", "厚德载物",
    "红杏", "春泥", "护花", "草长莺飞", "杨柳", "春烟", "逊雪", "比邻", "知己",
    "无情物", "红尘", "万里", "千里", "千山", "万径", "孤舟", "春蚕", "蜡炬", "灵犀",
    "春宵", "秋月", "冬雪", "夏荷", "江枫", "客船", "孤城", "边塞", "胡马", "金甲",
}

ACCIDENTAL_3_PREP_PRONOUN_PREFIX = frozenset("像把被给向对跟和比从让叫使帮")
ACCIDENTAL_3_PRONOUN_TAIL = frozenset({
    "自己", "大家", "别人", "我们", "你们", "他们", "她们", "这个", "那个",
})
LEGIT_3CHAR_XIA_NOUNS = frozenset({
    "接下来", "一下子", "私底下", "天底下", "眼底下", "脚底下", "手底下", "门底下",
    "屋檐下", "太阳下", "阳光下", "月光下", "灯光下", "树荫下", "蓝天下", "星空下",
    "夕阳下", "高架下", "桥底下", "山脚下", "屋顶下", "楼梯下", "台阶下", "窗户下",
    "枕头下", "被窝下", "地下室", "全天下", "海内外", "上下班", "中下游", "上中下",
    "不计下", "不如下", "省一下", "等一下", "稍等下",
})
SIMPLIFIED_TRAD_WHITELIST = frozenset({"乾", "藉", "徵", "夥", "瞭", "麽", "摺"})

PRONOUN_SINGLE_PREFIX = frozenset("我你他她它您咱")
PARTICLE_SUFFIX_2 = frozenset("的了吗呢啊呀吧嘛啦哈哦着过")
ACCIDENTAL_34_PRONOUN_PREFIX = (
    "我们", "你们", "他们", "她们", "它们", "咱们", "我去", "你去", "他去",
    "我在", "你在", "他在", "我想", "你想", "他想", "我要", "你要", "他要",
    "我是", "你是", "他是", "我有", "你有", "他有", "我把", "你把", "他把",
)
ACCIDENTAL_34_PARTICLE_SUFFIX = frozenset("吗呢啊呀吧嘛啦哈哦呗")

# Core high-frequency one-to-many s2t disambiguation overrides guaranteed priority.
CORE_S2T_PHRASES = [
    "头发", "出发", "后面", "皇后", "吃面", "里面", "干净", "干活",
    "发现", "发展", "发生", "发动", "发表", "发挥", "发布", "发送",
    "面条", "面包", "面对", "面积", "面临", "面试", "表面", "方面",
    "以后", "然后", "最后", "后来", "后果", "后悔", "背后", "前后",
    "干嘛", "干什么", "工作干", "饼干", "烘干", "干燥", "干涉", "干扰",
    "公里", "这里", "那里", "哪里", "心里", "家里", "手里", "眼里",
    "天后", "太后", "王后", "理发", "白发", "长发", "短发",
    "发烧", "发财", "发芽", "发型", "发夹", "批发",
    "复杂", "复习", "回复", "恢复", "重复", "往复", "反反复复", "答复",
    "云彩", "白云", "乌云", "风云", "云南", "云计算", "人云亦云",
    "钟表", "时钟", "闹钟", "分钟", "秒钟", "钟头", "一点钟", "一见钟情",
    "台风", "台湾", "台北", "舞台", "阳台", "平台", "后台", "前台",
    "松鼠", "轻松", "放松", "松树", "松散", "宽松", "松手",
    "准时", "准备", "标准", "准确", "批准", "水准", "瞄准",
    "出丑", "丑陋", "小丑", "丑闻", "丑时",
    "谷物", "山谷", "稻谷", "硅谷", "五谷", "河谷",
    "联系", "关系", "系统", "系列", "系数", "系鞋带", "中文系",
    "只有", "只是", "只要", "只能", "一只", "船只", "只身",
    "划船", "计划", "规划", "划算", "划分", "策划",
    "斗争", "战斗", "奋斗", "北斗", "烟斗", "漏斗",
    "萝卜", "占卜", "前景", "办法", "法律", "方法", "做法", "想法",
    "纪录", "记录", "纪念", "世纪", "年纪", "纪律",
    "板凳", "老板", "木板", "黑板", "地板", "平板",
]


def load_rime_whitelist(
    rime_dict_dirs: Sequence[Path],
) -> Tuple[List[str], Set[str], Dict[str, int]]:
    """Load single chars + 2..4 char word whitelist & max weights across one or more Rime dict directories."""
    char_weights: Dict[str, int] = {}
    multi_words: Set[str] = set()
    multi_weights: Dict[str, int] = {}
    for rime_dict_dir in rime_dict_dirs:
        if not rime_dict_dir or not rime_dict_dir.exists():
            continue
        for fp in sorted(rime_dict_dir.rglob("*")):
            if not fp.is_file():
                continue
            if not (fp.name.endswith(".dict.yaml") or fp.name == "essay.txt"):
                continue
            if "english" in fp.name or "mixedcode" in fp.name or "reverse" in fp.name:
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
                    parts = s.split("\t")
                    word = parts[0].strip()
                    if not word or not all(is_cjk(c) for c in word):
                        continue
                    w = 0
                    for col in parts[1:]:
                        col_s = col.strip()
                        if col_s and (col_s.isdigit() or (col_s[0].isdigit() and "." in col_s)):
                            try:
                                w = int(float(col_s))
                                break
                            except ValueError:
                                pass
                    if len(word) == 1:
                        if w > char_weights.get(word, -1):
                            char_weights[word] = w
                    elif 2 <= len(word) <= 4:
                        multi_words.add(word)
                        if w > multi_weights.get(word, -1):
                            multi_weights[word] = w
    single_chars = [ch for ch, _ in sorted(char_weights.items(), key=lambda kv: (-kv[1], kv[0]))]
    return single_chars, multi_words, multi_weights


def is_clean_lexical_word(
    word: str,
    in_rime_dict: bool = False,
    top_2char_set: Optional[Set[str]] = None,
) -> bool:
    """Filter accidental cross-word globs while allowing genuine Rime lexicon words & conversational phrases."""
    n = len(word)
    if n < 2 or n > 4:
        return False
    if word in PROTECTED_DAILY_WORDS:
        return True
    if n == 2:
        if word[0] in PRONOUN_SINGLE_PREFIX or word[-1] in PRONOUN_SINGLE_PREFIX:
            return False
        if word[0] in "的了着过得地吗呢啊呀吧嘛啦哈哦呗":
            return False
        if word[0] in "太很真更最" and not in_rime_dict:
            return False
        if word == "太紧":
            return False
        if word[-1] in PARTICLE_SUFFIX_2 and not in_rime_dict:
            return False
        if word[-1] in "的吗呢啊呀吧嘛啦哈哦":
            return False
        return True
    # Length 3 or 4: strictly prevent FMM-tearing cross-boundary globs (e.g. 相信他, 为什么有, 真的不是)
    if word[0] in PRONOUN_SINGLE_PREFIX or word[-1] in PRONOUN_SINGLE_PREFIX:
        return False
    if word.startswith(ACCIDENTAL_34_PRONOUN_PREFIX):
        return False
    if word[-1] in ACCIDENTAL_34_PARTICLE_SUFFIX:
        return False
    if word[0] in "的了着过得地" or word[-1] in "的了着过得地是在有":
        return False
    # Prevent greedy FMM boundary-crossing traps like "像自己", "讨论下", "经常在"
    if n == 3:
        if word[0] in ACCIDENTAL_3_PREP_PRONOUN_PREFIX and word[1:] in ACCIDENTAL_3_PRONOUN_TAIL:
            return False
        if word[2] == "下" and word not in LEGIT_3CHAR_XIA_NOUNS:
            if top_2char_set is None or word[:2] in top_2char_set:
                return False
    if any(ch in PRONOUN_SINGLE_PREFIX for ch in word) and not in_rime_dict:
        return False
    if not in_rime_dict:
        if word[-1] in "了着过":
            return False
        if n == 4 and top_2char_set is not None:
            if word[:2] in top_2char_set and word[2:] in top_2char_set:
                return False
    elif n == 4 and top_2char_set is not None:
        # Even if a huge dictionary (e.g. tencent) contains transparent temporal/pronoun
        # 2+2 clauses like "今天天气" / "明天晚上", keep them as 2 tokens so transitions generalize.
        if word[:2] in {"今天", "明天", "昨天", "现在", "刚才", "大家", "自己"} and word[2:] in top_2char_set:
            return False
    return True


def fmm_segment(text: str, trie: marisa_trie.Trie) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        rem = text[i : min(n, i + 8)]
        prefixes = trie.prefixes(rem)
        if prefixes:
            best = max(prefixes, key=len)
            out.append(best)
            i += len(best)
        else:
            out.append("<UNK>")
            i += 1
    return out


_WORKER_TRIE: Optional[marisa_trie.Trie] = None
_WORKER_CAND_TRIE: Optional[marisa_trie.Trie] = None
_WORKER_OPENCC_KEYS: Set[str] = set()


def _init_scan_worker(cand_marisa_path: str, opencc_keys: Set[str]) -> None:
    global _WORKER_CAND_TRIE, _WORKER_OPENCC_KEYS
    _WORKER_OPENCC_KEYS = opencc_keys
    ct = marisa_trie.Trie()
    ct.load(cand_marisa_path)
    _WORKER_CAND_TRIE = ct
    jieba.setLogLevel(40)
    for w in PROTECTED_DAILY_WORDS:
        if 2 <= len(w) <= 4:
            jieba.add_word(w, freq=20000)


def _count_scan_chunk(
    lines: List[str],
) -> Tuple[collections.Counter, np.ndarray, collections.Counter, collections.Counter]:
    """Count chars, Rime dictionary candidate occurrences (via fast Marisa FMM+prefix scan),
    jieba non-dict words, and OpenCC phrase frequencies in one parallel pass."""
    cand_trie = _WORKER_CAND_TRIE
    assert cand_trie is not None
    char_cnt: collections.Counter = collections.Counter()
    cand_hits = np.zeros((len(cand_trie),), dtype=np.int64)
    jieba_cnt: collections.Counter = collections.Counter()
    opencc_cnt: collections.Counter = collections.Counter()
    opencc_keys = _WORKER_OPENCC_KEYS

    for line in lines:
        s = line.strip()
        if not s:
            continue
        for seg in s.split("，"):
            if not seg:
                continue
            for ch in seg:
                if is_cjk(ch):
                    char_cnt[ch] += 1
            # 1) Greedy FMM over candidate Rime dictionary trie gives clean non-overlapping lexical hits
            n = len(seg)
            i = 0
            while i < n:
                prefixes = cand_trie.prefixes(seg[i : min(n, i + 4)])
                if prefixes:
                    best = max(prefixes, key=len)
                    cand_hits[int(cand_trie[best])] += 1
                    # Also credit 2-char sub-prefix if best is 4-char so 2-char cores aren't starved
                    if len(best) >= 3:
                        for p in prefixes:
                            if len(p) == 2:
                                cand_hits[int(cand_trie[p])] += 1
                    i += len(best)
                else:
                    i += 1

            # 2) Also sample jieba segmentation on 25% of clauses to catch clean corpus words outside dict
            if (hash(seg) & 3) == 0:
                for tok in jieba.cut(seg, cut_all=False, HMM=False):
                    if 2 <= len(tok) <= 4:
                        jieba_cnt[tok] += 1

            if opencc_keys:
                for length in (2, 3, 4):
                    if n < length:
                        break
                    for pos in range(0, n - length + 1):
                        sub = seg[pos : pos + length]
                        if sub in opencc_keys:
                            opencc_cnt[sub] += 1

    return char_cnt, cand_hits, jieba_cnt, opencc_cnt


def _init_fmm_worker(marisa_path: str) -> None:
    global _WORKER_TRIE
    t = marisa_trie.Trie()
    t.load(marisa_path)
    _WORKER_TRIE = t


def _count_fmm_chunk(lines: List[str]) -> np.ndarray:
    trie = _WORKER_TRIE
    assert trie is not None
    counts = np.zeros((len(trie),), dtype=np.int64)
    for line in lines:
        s = line.strip()
        if not s:
            continue
        for tok in fmm_segment(s, trie):
            counts[int(trie[tok])] += 1
    return counts


def iter_line_chunks(path: Path, chunk_size: int = 50000):
    buf: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def parse_opencc_char_file(path: Path) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    if not path.exists():
        return mapping
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "\t" not in s:
                continue
            src, dst_all = s.split("\t", 1)
            dst = dst_all.split(" ")[0].strip()
            if len(src) != 1 or len(dst) != 1:
                continue
            sc, dc = ord(src), ord(dst)
            if sc <= 0xFFFF and dc <= 0xFFFF and sc != dc:
                mapping[sc] = dc
    return mapping


def load_opencc_s2t_phrase_keys(opencc_dir: Optional[Path]) -> Set[str]:
    keys: Set[str] = set()
    if not opencc_dir or not opencc_dir.exists():
        return keys
    path = opencc_dir / "STPhrases.txt"
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "\t" not in s:
                continue
            src = s.split("\t", 1)[0]
            if 2 <= len(src) <= 4 and all(ord(c) <= 0xFFFF for c in src):
                keys.add(src)
    return keys


def parse_opencc_s2t_phrases(
    path: Path,
    s2t_char_map: Dict[int, int],
    phrase_counts: collections.Counter,
    max_phrases: int = 512,
) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 2, 4), dtype=np.uint16)

    candidates: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "\t" not in s:
                continue
            src, dst_all = s.split("\t", 1)
            dst = dst_all.split(" ")[0].strip()
            if not (2 <= len(src) <= 4) or len(src) != len(dst):
                continue
            if not all(ord(c) <= 0xFFFF for c in src) or not all(ord(c) <= 0xFFFF for c in dst):
                continue
            char_fallback = "".join(chr(s2t_char_map.get(ord(c), ord(c))) for c in src)
            if dst != char_fallback:
                candidates[src] = dst

    core_set = set(CORE_S2T_PHRASES)
    scored: List[Tuple[int, int, str, str]] = []
    for src, dst in candidates.items():
        prio = 1 if src in core_set else 0
        freq = int(phrase_counts.get(src, 0))
        scored.append((prio, freq, src, dst))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    selected = scored[:max_phrases]

    rows: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    for _, _, src, dst in selected:
        sk = tuple(ord(src[i]) if i < len(src) else 0 for i in range(4))
        dk = tuple(ord(dst[i]) if i < len(dst) else 0 for i in range(4))
        rows.append((sk, dk))
    rows.sort(key=lambda r: r[0])

    arr = np.zeros((len(rows), 2, 4), dtype=np.uint16)
    for idx, (sk, dk) in enumerate(rows):
        arr[idx, 0, :] = sk
        arr[idx, 1, :] = dk
    return arr


def build_assoc_utility_arrays(
    id_to_token: List[str],
    special_ids: Dict[str, int],
    unigram_logp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build calibrated association utility bias (FP32 -> saved for FP16 export) & flags[V]."""
    V = len(id_to_token)
    util = np.zeros((V,), dtype=np.float32)
    flags = np.zeros((V,), dtype=np.uint8)
    special_set = set(special_ids.values())

    for tid, tok in enumerate(id_to_token):
        if tid in special_set or not tok:
            util[tid] = -10.0
            continue
        L = len(tok)
        uni = float(unigram_logp[tid])
        if L == 1:
            if tok in CORE_PARTICLE_STOPWORDS:
                flags[tid] |= ASSOC_FLAG_STOPWORD
                util[tid] = -1.15
            elif tok in FUNCTION_1CHAR_STOPWORDS:
                flags[tid] |= ASSOC_FLAG_STOPWORD
                util[tid] = -0.85
            elif tok in CONVERSATIONAL_1CHAR_ALLOW:
                util[tid] = -0.10
            elif uni > -5.15:
                util[tid] = -0.45
            else:
                # Concrete 1-char content noun/verb (e.g. 饭, 菜, 书, 雨)
                util[tid] = -0.15
        elif tok in CONVERSATIONAL_ASSOC_PHRASES:
            flags[tid] |= ASSOC_FLAG_CONVERSATIONAL_PHRASE
            util[tid] = 0.48 if L >= 3 else 0.30
        elif L == 2:
            if tok in LOW_UTILITY_2CHAR_FUNCTION:
                util[tid] = -0.35
            else:
                # Mildly reward informative mid-frequency content words over generic glue
                info_lift = float(np.clip((-7.0 - uni) * 0.06, -0.10, 0.22))
                util[tid] = 0.16 + info_lift
        else:
            # 3..4-char lexical words, idioms, and proper nouns
            flags[tid] |= ASSOC_FLAG_PROPER_OR_IDIOM
            info_lift = float(np.clip((-8.0 - uni) * 0.05, -0.05, 0.20))
            util[tid] = 0.26 + info_lift

    return util, flags


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 96K/128K RIMELM02 Marisa key_id-aligned vocab, assoc utility head, and S2T/T2S tables"
    )
    parser.add_argument("--train-txt", type=Path, required=True)
    parser.add_argument("--rime-dict-dir", type=Path, nargs="*", default=[])
    parser.add_argument("--opencc-dir", type=Path, default=None)
    parser.add_argument("--blacklist-file", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=131072)
    parser.add_argument("--single-char-budget", type=int, default=8200)
    parser.add_argument("--two-char-budget", type=int, default=76000)
    parser.add_argument("--min-corpus-count-2", type=int, default=3)
    parser.add_argument("--min-corpus-count-34", type=int, default=3)
    parser.add_argument("--s2t-max-phrases", type=int, default=512)
    parser.add_argument("--workers", type=int, default=min(12, max(1, os.cpu_count() or 1)))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.vocab_size < 16 or args.vocab_size > 262144:
        raise SystemExit("Error: --vocab-size must be in [16, 262144]")

    blacklist = set(DEFAULT_BLACKLIST)
    if args.blacklist_file and args.blacklist_file.exists():
        with args.blacklist_file.open("r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith("#"):
                    blacklist.add(w)

    # Identify pure traditional-only characters (e.g. 給/說/來/這/為/會/總) from OpenCC
    # TSCharacters vs STCharacters so simplified vocab.marisa has 0 stray traditional tokens.
    pure_trad_chars: Set[str] = set()
    if args.opencc_dir and args.opencc_dir.exists():
        st_path = args.opencc_dir / "STCharacters.txt"
        ts_path = args.opencc_dir / "TSCharacters.txt"
        st_sources: Set[str] = set()
        if st_path.exists():
            with st_path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith("#"):
                        st_sources.add(s.split("\t")[0])
        if ts_path.exists():
            with ts_path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split("\t")
                    if len(parts) >= 2 and len(parts[0]) == 1:
                        src = parts[0]
                        dst = parts[1].split(" ")[0]
                        if src != dst and src not in st_sources and src not in SIMPLIFIED_TRAD_WHITELIST:
                            pure_trad_chars.add(src)
        print(f"[build_vocab] loaded pure_trad_chars filter: {len(pure_trad_chars)} chars", flush=True)

    def is_safe_word(w: str) -> bool:
        for ch in w:
            if ch in pure_trad_chars:
                return False
        for bad in blacklist:
            if bad and bad in w:
                return False
        return True

    dict_chars, dict_words, dict_weights = load_rime_whitelist(args.rime_dict_dir or [])
    opencc_src_keys = load_opencc_s2t_phrase_keys(args.opencc_dir)
    print(
        f"[build_vocab] loaded Rime dicts: chars={len(dict_chars)} multi_words={len(dict_words)}",
        flush=True,
    )

    cand_pool_set: Set[str] = set()
    for w in PROTECTED_DAILY_WORDS:
        if 2 <= len(w) <= 4 and all(is_cjk(c) for c in w) and is_safe_word(w):
            cand_pool_set.add(w)
    for w in dict_words:
        if 2 <= len(w) <= 4 and is_safe_word(w) and is_clean_lexical_word(w, in_rime_dict=True):
            cand_pool_set.add(w)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cand_trie = marisa_trie.Trie(sorted(cand_pool_set))
    cand_marisa_path = args.out_dir / "_tmp_cand.marisa"
    cand_trie.save(str(cand_marisa_path))

    char_counts: collections.Counter = collections.Counter()
    total_cand_hits = np.zeros((len(cand_trie),), dtype=np.int64)
    jieba_counts: collections.Counter = collections.Counter()
    opencc_counts: collections.Counter = collections.Counter()

    try:
        if args.workers > 1 and args.train_txt.stat().st_size > 2 * 1024 * 1024:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_scan_worker,
                initargs=(str(cand_marisa_path), opencc_src_keys),
            ) as ex:
                for c_cnt, c_hits, j_cnt, o_cnt in ex.map(
                    _count_scan_chunk, iter_line_chunks(args.train_txt)
                ):
                    char_counts.update(c_cnt)
                    total_cand_hits += c_hits
                    jieba_counts.update(j_cnt)
                    opencc_counts.update(o_cnt)
        else:
            _init_scan_worker(str(cand_marisa_path), opencc_src_keys)
            for chunk in iter_line_chunks(args.train_txt):
                c_cnt, c_hits, j_cnt, o_cnt = _count_scan_chunk(chunk)
                char_counts.update(c_cnt)
                total_cand_hits += c_hits
                jieba_counts.update(j_cnt)
                opencc_counts.update(o_cnt)
    finally:
        cand_marisa_path.unlink(missing_ok=True)

    word_counts: Dict[str, int] = {}
    for w in cand_pool_set:
        cnt = int(total_cand_hits[int(cand_trie[w])])
        if cnt > 0:
            word_counts[w] = cnt
    for w, j_cnt in jieba_counts.items():
        # Scale 25%-sampled jieba counts by 4x for non-dict corpus words with strong frequency
        est = int(j_cnt) * 4
        if est >= 16 and w not in word_counts and all(is_cjk(c) for c in w) and is_safe_word(w):
            if is_clean_lexical_word(w, in_rime_dict=False):
                word_counts[w] = est

    tokens: List[str] = list(SPECIAL_TOKENS)
    token_set: Set[str] = set(tokens)

    # 1. Single CJK characters (~8,200 covers modern Chinese + full classical poetry chars)
    max_single_budget = min(args.single_char_budget, max(32, int(args.vocab_size * 0.35)))
    single_added = 0
    for ch, _ in char_counts.most_common():
        if single_added >= max_single_budget or len(tokens) >= args.vocab_size:
            break
        if ch not in token_set and is_safe_word(ch):
            tokens.append(ch)
            token_set.add(ch)
            single_added += 1
    for ch in dict_chars:
        if single_added >= max_single_budget or len(tokens) >= args.vocab_size:
            break
        if ch not in token_set and is_safe_word(ch):
            tokens.append(ch)
            token_set.add(ch)
            single_added += 1

    # 2. Multi-char lexical words: ~58,000 2-char words + ~33,500 3..4-char words/phrases/idioms
    remaining_slots = max(0, args.vocab_size - len(tokens))
    two_char_budget = min(args.two_char_budget, int(remaining_slots * 0.65))
    three_four_budget = remaining_slots - two_char_budget

    cand_2 = [
        (cnt, dict_weights.get(w, 0), w)
        for w, cnt in word_counts.items()
        if len(w) == 2
        and cnt >= args.min_corpus_count_2
        and w not in token_set
        and is_safe_word(w)
        and is_clean_lexical_word(w, in_rime_dict=(w in dict_words))
    ]
    cand_2.sort(key=lambda x: (-x[0], -x[1], x[2]))

    two_added: List[str] = []
    for w in sorted(PROTECTED_DAILY_WORDS):
        if len(w) == 2 and w not in token_set and is_safe_word(w) and len(two_added) < two_char_budget:
            tokens.append(w)
            token_set.add(w)
            two_added.append(w)

    for _, _, w in cand_2:
        if len(two_added) >= two_char_budget or len(tokens) >= args.vocab_size:
            break
        if w not in token_set:
            tokens.append(w)
            token_set.add(w)
            two_added.append(w)

    top_2char_set = set(w for _, _, w in cand_2[:3000])

    cand_34 = [
        (cnt, dict_weights.get(w, 0), w)
        for w, cnt in word_counts.items()
        if 3 <= len(w) <= 4
        and cnt >= args.min_corpus_count_34
        and w not in token_set
        and is_safe_word(w)
        and is_clean_lexical_word(w, in_rime_dict=(w in dict_words), top_2char_set=top_2char_set)
    ]
    cand_34.sort(key=lambda x: (-x[0], -x[1], x[2]))

    three_four_added = 0
    for w in sorted(PROTECTED_DAILY_WORDS):
        if 3 <= len(w) <= 4 and w not in token_set and is_safe_word(w):
            if three_four_added < three_four_budget and len(tokens) < args.vocab_size:
                tokens.append(w)
                token_set.add(w)
                three_four_added += 1

    for _, _, w in cand_34:
        if three_four_added >= three_four_budget or len(tokens) >= args.vocab_size:
            break
        if w not in token_set:
            tokens.append(w)
            token_set.add(w)
            three_four_added += 1

    # Top up remaining slots with additional corpus-attested 2..4-char words, then high-weight Rime dict words
    for _, _, w in cand_2:
        if len(tokens) >= args.vocab_size:
            break
        if w not in token_set:
            tokens.append(w)
            token_set.add(w)

    for _, _, w in cand_34:
        if len(tokens) >= args.vocab_size:
            break
        if w not in token_set:
            tokens.append(w)
            token_set.add(w)

    if dict_words and len(tokens) < args.vocab_size:
        ranked_dict = sorted(
            (
                (word_counts.get(w, 0), dict_weights.get(w, 0), w)
                for w in dict_words
                if w not in token_set
                and is_safe_word(w)
                and is_clean_lexical_word(w, in_rime_dict=True, top_2char_set=top_2char_set)
            ),
            key=lambda x: (-x[0], -x[1], x[2]),
        )
        for _, _, w in ranked_dict:
            if len(tokens) >= args.vocab_size:
                break
            tokens.append(w)
            token_set.add(w)

    for cp in range(0x4E00, 0x9FFF + 1):
        if len(tokens) >= args.vocab_size:
            break
        ch = chr(cp)
        if ch not in token_set and is_safe_word(ch):
            tokens.append(ch)
            token_set.add(ch)

    assert len(tokens) == args.vocab_size, f"Expected {args.vocab_size}, got {len(tokens)}"

    trie = marisa_trie.Trie(tokens)
    marisa_path = args.out_dir / "vocab.marisa"
    trie.save(str(marisa_path))

    id_to_token = [""] * args.vocab_size
    for tok in tokens:
        kid = int(trie[tok])
        id_to_token[kid] = tok

    special_ids = {
        "pad": int(trie["<PAD>"]),
        "bos": int(trie["<BOS>"]),
        "eos": int(trie["<EOS>"]),
        "unk": int(trie["<UNK>"]),
        "comma": int(trie["，"]),
    }

    # Pass 2: Parallel FMM over train.txt to compute unigram_logp[0..V-1] matching C++ TokenizeFmm.
    counts = np.ones((args.vocab_size,), dtype=np.float64)
    if args.workers > 1 and args.train_txt.stat().st_size > 2 * 1024 * 1024:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_fmm_worker,
            initargs=(str(marisa_path),),
        ) as ex:
            for partial in ex.map(_count_fmm_chunk, iter_line_chunks(args.train_txt)):
                counts += partial
    else:
        _init_fmm_worker(str(marisa_path))
        for chunk in iter_line_chunks(args.train_txt):
            counts += _count_fmm_chunk(chunk)

    total = float(counts.sum())
    unigram_logp = np.log(counts / total).astype(np.float32)
    unk_id = special_ids["unk"]
    unigram_logp[unk_id] = min(float(unigram_logp[unk_id]), -12.5)
    np.save(args.out_dir / "unigram_logp.npy", unigram_logp)
    np.save(args.out_dir / "fmm_counts.npy", counts.astype(np.int64))

    assoc_utility, assoc_flags = build_assoc_utility_arrays(id_to_token, special_ids, unigram_logp)
    np.save(args.out_dir / "assoc_utility.npy", assoc_utility)
    np.save(args.out_dir / "assoc_flags.npy", assoc_flags)

    meta = {
        "vocab_size": args.vocab_size,
        "special_ids": special_ids,
        "id_to_token": id_to_token,
    }
    with (args.out_dir / "vocab_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    s2t_map: Dict[int, int] = {}
    t2s_map: Dict[int, int] = {}
    s2t_phrases = np.zeros((0, 2, 4), dtype=np.uint16)
    if args.opencc_dir and args.opencc_dir.exists():
        s2t_map = parse_opencc_char_file(args.opencc_dir / "STCharacters.txt")
        t2s_map = parse_opencc_char_file(args.opencc_dir / "TSCharacters.txt")
        s2t_phrases = parse_opencc_s2t_phrases(
            args.opencc_dir / "STPhrases.txt",
            s2t_map,
            opencc_counts,
            max_phrases=args.s2t_max_phrases,
        )

    s2t_pairs = np.array(sorted(s2t_map.items()), dtype=np.uint16).reshape(-1, 2)
    t2s_pairs = np.array(sorted(t2s_map.items()), dtype=np.uint16).reshape(-1, 2)
    np.savez(
        args.out_dir / "s2t_tables.npz",
        s2t_pairs=s2t_pairs,
        t2s_pairs=t2s_pairs,
        s2t_phrases=s2t_phrases,
    )

    len_dist = collections.Counter(
        len(t) for i, t in enumerate(id_to_token) if i not in special_ids.values()
    )
    fmm_multi = float(
        sum(
            counts[i]
            for i, t in enumerate(id_to_token)
            if i not in special_ids.values() and len(t) >= 2
        )
    )
    fmm_non_spec = float(
        sum(counts[i] for i in range(args.vocab_size) if i not in special_ids.values())
    )
    print(
        f"[build_vocab] V={args.vocab_size} len_dist={dict(sorted(len_dist.items()))} "
        f"corpus_multi_token_ratio={100.0 * fmm_multi / max(1.0, fmm_non_spec):.1f}% "
        f"stopwords_flagged={int((assoc_flags & ASSOC_FLAG_STOPWORD).astype(bool).sum())} "
        f"conv_phrases_flagged={int((assoc_flags & ASSOC_FLAG_CONVERSATIONAL_PHRASE).astype(bool).sum())} "
        f"s2t_phrases={len(s2t_phrases)} -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
