"""Theme extraction — group mentions into the topics people keep raising.

No API key, no embeddings: a transparent TF-based salient-term extractor that
clusters mentions by their dominant shared terms. Good enough to answer "what
are people actually talking about?" at a glance. An optional LLM pass can relabel
these themes with nicer names (see :meth:`harken.pipeline.Pipeline._maybe_llm_label`).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from math import ceil

try:
    import jieba as _jieba
except ImportError:  # Chinese segmentation remains usable through the built-in bigram fallback.
    _jieba = None

from harken.models import Mention

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "if",
    "then",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "at",
    "by",
    "from",
    "as",
    "into",
    "about",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
    "them",
    "my",
    "your",
    "our",
    "their",
    "me",
    "us",
    "so",
    "just",
    "very",
    "really",
    "not",
    "no",
    "yes",
    "can",
    "will",
    "would",
    "should",
    "could",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "get",
    "got",
    "im",
    "ive",
    "id",
    "youre",
    "dont",
    "doesnt",
    "didnt",
    "isnt",
    "wasnt",
    "arent",
    "thats",
    "whats",
    "there",
    "here",
    "what",
    "which",
    "who",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "some",
    "more",
    "most",
    "much",
    "many",
    "one",
    "two",
    "up",
    "out",
    "down",
    "over",
    "than",
    "too",
    "also",
    "like",
    "use",
    "using",
    "used",
    "still",
    "even",
    "now",
    "new",
    "make",
    "makes",
    "made",
    "take",
    "takes",
    "taking",
    "via",
    "after",
    "before",
    "while",
    "well",
    "because",
    "http",
    "https",
    "com",
    "www",
    "amp",
    # generic product/review and valence words make poor topic labels
    "app",
    "apps",
    "product",
    "products",
    "tool",
    "tools",
    "thing",
    "things",
    "both",
    "around",
    "actually",
    "again",
    "genuinely",
    "honestly",
    "feel",
    "feels",
    "whole",
    "bit",
    "nothing",
    "groundbreaking",
    "note",
    "notes",
    "good",
    "better",
    "bad",
    "great",
    "love",
    "loved",
    "nice",
    "best",
    "worse",
    "beautiful",
    "delightful",
    "confusing",
    "expensive",
    "ridiculous",
    "solid",
    "fine",

    # Chinese conversational filler and generic review vocabulary.
    "我們",
    "我們的",
    "你們",
    "你们",
    "他們",
    "他们",
    "這個",
    "这个",
    "那個",
    "那个",
    "這些",
    "这些",
    "那些",
    "一個",
    "一个",
    "一些",
    "一樣",
    "一样",
    "自己",
    "現在",
    "现在",
    "目前",
    "之前",
    "後來",
    "后来",
    "已經",
    "已经",
    "就是",
    "因為",
    "因为",
    "所以",
    "但是",
    "而且",
    "還是",
    "还是",
    "還有",
    "还有",
    "沒有",
    "没有",
    "不是",
    "可以",
    "不會",
    "不会",
    "這樣",
    "这样",
    "感覺",
    "感觉",
    "覺得",
    "觉得",
    "真的",
    "非常",
    "比較",
    "比较",
    "有點",
    "有点",
    "一直",
    "這次",
    "这次",
    "一點",
    "一点",
    "東西",
    "东西",
    "問題",
    "问题",
    "服務",
    "服务",
    "商品",
    "產品",
    "产品",
    "品牌",
    "使用",
    "購買",
    "购买",
    "推薦",
    "推荐",
    "喜歡",
    "喜欢",
    "滿意",
    "满意",
    "好用",
    "不好用",
    "難用",
    "难用",
    "方便",
    "很差",
    "很慢",
    "不錯",
    "不错",
    "太貴",
    "太贵",
    "踩雷",
}

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9'+-]{1,}")

# Collapse a small set of high-confidence variants before document-frequency
# counting. This is deliberately conservative: it fixes obvious fragmentation
# ("fast" versus "speed") without pretending to be a general stemmer.
_ALIASES = {
    "cost": "pricing",
    "costs": "pricing",
    "docs": "documentation",
    "fast": "performance",
    "faster": "performance",
    "fastest": "performance",
    "latency": "performance",
    "performant": "performance",
    "price": "pricing",
    "prices": "pricing",
    "slow": "performance",
    "sluggish": "performance",
    "speed": "performance",
    "speedy": "performance",
    "synchronization": "sync",
    "syncing": "sync",

    # Cross-market Chinese pain-point aliases; canonical English labels keep
    # Taiwan, mainland, and global themes comparable in one dashboard.
    "價格": "pricing",
    "价钱": "pricing",
    "價錢": "pricing",
    "费用": "pricing",
    "費用": "pricing",
    "收费": "pricing",
    "收費": "pricing",
    "售价": "pricing",
    "售價": "pricing",
    "客服": "support",
    "客戶服務": "support",
    "客户服务": "support",
    "售後": "support",
    "售后": "support",
    "客服態度": "support",
    "客服态度": "support",
    "物流": "shipping",
    "配送": "shipping",
    "送貨": "shipping",
    "送货": "shipping",
    "出貨": "shipping",
    "发货": "shipping",
    "發貨": "shipping",
    "快遞": "shipping",
    "快递": "shipping",
    "退款": "refunds",
    "退費": "refunds",
    "退费": "refunds",
    "退貨": "refunds",
    "退货": "refunds",
    "品質": "quality",
    "质量": "quality",
    "品控": "quality",
    "瑕疵": "quality",
    "做工": "quality",
    "功能": "features",
    "功能性": "features",
    "相容性": "compatibility",
    "兼容性": "compatibility",
    "相容": "compatibility",
    "兼容": "compatibility",
    "支援": "compatibility",
    "支持": "compatibility",
    "教學": "documentation",
    "教程": "documentation",
    "說明書": "documentation",
    "说明书": "documentation",
    "文檔": "documentation",
    "文档": "documentation",
    "登入": "account",
    "登录": "account",
    "帳號": "account",
    "账号": "account",
    "驗證": "account",
    "验证": "account",
    "安裝": "setup",
    "安装": "setup",
    "設定": "setup",
    "设置": "setup",
    "配置": "setup",
    "當機": "performance",
    "当机": "performance",
    "崩潰": "performance",
    "崩溃": "performance",
    "閃退": "performance",
    "闪退": "performance",
    "卡頓": "performance",
    "卡顿": "performance",
    "效能": "performance",
    "性能": "performance",
    "廣告": "ads",
    "广告": "ads",
    "推播": "notifications",
    "通知": "notifications",
    "退訂": "cancellation",
    "退订": "cancellation",
    "隱私": "privacy",
    "隐私": "privacy",
}


@dataclass
class Theme:
    label: str
    terms: list[str]
    count: int = 0
    mention_ids: list[str] = field(default_factory=list)


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def _cjk_tokens(text: str) -> list[str]:
    """Segment Chinese text with optional Jieba, or deterministic character bigrams."""
    tokens: list[str] = []
    for run in _CJK_RE.findall(text):
        if _jieba is not None:
            tokens.extend(
                token.strip().lower()
                for token in _jieba.cut(run, HMM=False)
                if token.strip()
            )
        elif len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _tokens(text: str, extra_stop: set[str]) -> list[str]:
    out = []
    # Preserve a few common multi-word concepts as one thematic token.
    normalized = re.sub(r"\b(?:open|closed)\s+source\b", "open-source", text.lower())
    raw_tokens = _TOKEN_RE.findall(normalized) + _cjk_tokens(normalized)
    for token in raw_tokens:
        token = token.split("'")[0].strip("-+")  # normalise possessives/contractions
        is_cjk = bool(_CJK_RE.fullmatch(token))
        minimum_length = 2 if is_cjk else 3
        if (
            len(token) < minimum_length
            or token in _STOPWORDS
            or token in extra_stop
            or token.isdigit()
        ):
            continue
        out.append(_ALIASES.get(token, token))
    return out

class ThemeExtractor:
    """Cluster mentions into themes by shared salient terms."""

    name = "tf-themes"

    def __init__(self, max_themes: int = 6, min_cluster: int = 2):
        self.max_themes = max_themes
        self.min_cluster = min_cluster

    def extract(self, mentions: list[Mention]) -> list[Theme]:
        if not mentions:
            return []

        # Re-analysis must remove labels that no longer belong to a cluster;
        # otherwise unclaimed mentions retain stale themes from an older run.
        for mn in mentions:
            mn.theme = None

        # the tracked query terms should not themselves become themes
        extra_stop: set[str] = set()
        for mn in mentions:
            extra_stop.update(_tokens(mn.query, set()))

        # document frequency of each term. Insert in sorted order so that
        # Counter's tie-breaking (which follows dict insertion order) is
        # deterministic across processes — plain `set` iteration order is
        # randomised per-process by PYTHONHASHSEED and would otherwise make
        # theme labels flip between runs on identical data.
        df: Counter[str] = Counter()
        per_mention: dict[str, set[str]] = {}
        for mn in mentions:
            toks = set(_tokens(mn.content, extra_stop))
            per_mention[mn.id] = toks
            df.update(sorted(toks))

        # Consider every recurring candidate. Taking only max_themes seeds here
        # loses topics when early seeds overlap and claim the same mentions.
        seeds = [t for t, c in df.most_common() if c >= self.min_cluster]
        if not seeds:
            return []

        themes: list[Theme] = []
        claimed: set[str] = set()
        for seed in seeds:
            if len(themes) >= self.max_themes:
                break
            members = [mn for mn in mentions if mn.id not in claimed and seed in per_mention[mn.id]]
            if len(members) < self.min_cluster:
                continue
            # enrich the label with the next most co-occurring term
            co: Counter[str] = Counter()
            for mn in members:
                co.update(sorted(per_mention[mn.id]))
            co.pop(seed, None)
            # A label's second word should describe the cluster, not merely be
            # an incidental word in one member. Keep it only when it recurs in
            # at least half of the cluster (and at least two mentions).
            secondary = [
                term for term, count in co.most_common(2) if count >= max(2, ceil(len(members) / 2))
            ]
            terms = [seed] + secondary
            label = " / ".join(terms[:2]) if len(terms) > 1 else seed
            theme = Theme(
                label=label,
                terms=terms,
                count=len(members),
                mention_ids=[mn.id for mn in members],
            )
            for mn in members:
                mn.theme = label
                claimed.add(mn.id)
            themes.append(theme)

        themes.sort(key=lambda t: (-t.count, t.label))
        return themes
