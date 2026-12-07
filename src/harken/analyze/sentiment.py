"""Lexicon-based sentiment analysis — no API key, no model download, no network.

This is intentionally simple and transparent: a curated valence lexicon plus
negation, intensifier, and contrastive-conjunction handling, scored VADER-style
and normalised to roughly [-1, 1]. It will never beat an LLM, but it runs
instantly on a clean clone and makes the zero-config demo honest. Swap in a
different analyzer for better results by implementing the same ``score()``
interface (see :class:`LexiconSentiment`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from harken.models import Sentiment

# --- Curated valence lexicon -------------------------------------------------
# Hand-built (MIT-clean, no third-party data licence). Values are signed
# valence in roughly [-3, 3]. Not exhaustive — covers common product / social
# sentiment vocabulary. Contributions welcome.
_LEXICON: dict[str, float] = {
    # strong positive
    "amazing": 3,
    "awesome": 3,
    "excellent": 3,
    "fantastic": 3,
    "incredible": 3,
    "love": 3,
    "loved": 3,
    "perfect": 3,
    "perfectly": 3,
    "brilliant": 3,
    "outstanding": 3,
    "wonderful": 3,
    "superb": 3,
    "delightful": 3,
    "phenomenal": 3,
    "gem": 3,
    # positive
    "good": 2,
    "great": 2,
    "nice": 2,
    "helpful": 2,
    "useful": 2,
    "solid": 2,
    "clean": 2,
    "cleaner": 2,
    "beautiful": 2,
    "gorgeous": 2,
    "fast": 2,
    "instant": 2,
    "instantly": 2,
    "smooth": 2,
    "happy": 2,
    "glad": 2,
    "impressed": 2,
    "impressive": 2,
    "reliable": 2,
    "intuitive": 2,
    "elegant": 2,
    "polished": 2,
    "recommend": 2,
    "recommended": 2,
    "works": 1.5,
    "working": 1.5,
    "worth": 1.5,
    "trust": 1.5,
    "thanks": 2,
    "thank": 2,
    "appreciate": 2,
    "win": 2,
    "winning": 2,
    "best": 2.5,
    "like": 1.5,
    "liked": 1.5,
    "enjoy": 2,
    "enjoyed": 2,
    "cool": 1.5,
    "neat": 1.5,
    "yay": 2,
    "kudos": 2,
    "promising": 1.5,
    "slick": 2,
    "lightweight": 1.5,
    "free": 1,
    # mild positive
    "ok": 0.5,
    "okay": 0.5,
    "fine": 0.5,
    "decent": 1,
    "better": 1,
    "improved": 1.5,
    "fixed": 2,
    # negative
    "bad": -2,
    "poor": -2,
    "slow": -2,
    "buggy": -2.5,
    "bug": -1.5,
    "broken": -2.5,
    "broke": -2,
    "crash": -2.5,
    "crashes": -2.5,
    "crashed": -2.5,
    "crashing": -2.5,
    "corrupt": -3,
    "corrupted": -3,
    "fail": -2,
    "failed": -2,
    "failing": -2,
    "error": -1.5,
    "errors": -1.5,
    "issue": -1,
    "issues": -1,
    "problem": -1.5,
    "problems": -1.5,
    "complaint": -1.5,
    "complaints": -1.5,
    "annoying": -2,
    "frustrating": -2.5,
    "frustrated": -2.5,
    "confusing": -2,
    "confused": -1.5,
    "disappointing": -2.5,
    "disappointed": -2.5,
    "useless": -3,
    "worthless": -3,
    "garbage": -3,
    "trash": -3,
    "horrible": -3,
    "terrible": -3,
    "awful": -3,
    "hate": -3,
    "hated": -3,
    "worst": -3,
    "sucks": -2.5,
    "suck": -2.5,
    "painful": -2,
    "clunky": -2,
    "bloated": -2,
    "expensive": -1.5,
    "overpriced": -2,
    "scam": -3,
    "spam": -2,
    "lacking": -1.5,
    "missing": -1,
    "unreliable": -2.5,
    "insecure": -2,
    "vulnerable": -1.5,
    "regret": -2.5,
    "meh": -1,
    "disaster": -3,
    "nightmare": -3,
    "concerned": -1.5,
    "concern": -1.5,
    "worried": -1.5,
    "ugly": -2,
    "worse": -2,
    "rough": -1.5,
    "steep": -2.5,
    "ridiculous": -2.5,
    "dealbreaker": -2.5,
    # churn / brand-monitoring signals: unresponsive support, outages, price hikes
    "outage": -2,
    "outages": -2,
    "downtime": -2,
    "unresponsive": -2.5,
    "ghosted": -2.5,
    "churn": -1.5,
    "churned": -2,
    "overhyped": -2,
    "hike": -1.5,
    "hiked": -1.5,
}

# Fixed idioms whose sentiment doesn't decompose into single tokens (checked as
# lowercase substrings against the raw text). Kept short and unambiguous.
_PHRASE_VALENCE: dict[str, float] = {
    "no notice": -2.0,
    "never replied": -2.0,
    "never responded": -2.0,
    "no response": -1.5,
    "switched off": -1.5,
    "went silent": -2.0,
    "radio silence": -2.0,
    "lack of": -1.5,
    "non-starter": -2.5,
    "pricing went up": -2.0,
    "price went up": -2.0,
    "too much for me": -2.0,
    # Stock phrases that are conventionally neutral despite positive tokens.
    "works as described": -1.5,
    "nothing special": -0.5,
}

# Typographic quote variants that should read as the plain ASCII apostrophe —
# otherwise "don't" (curly ’) fails to tokenize as a single word, "don" isn't a
# recognised negator, and the negation is silently dropped.
_QUOTE_NORMALIZE = str.maketrans(
    {
        "’": "'",  # RIGHT SINGLE QUOTATION MARK (’)
        "‘": "'",  # LEFT SINGLE QUOTATION MARK (‘)
        "ʼ": "'",  # MODIFIER LETTER APOSTROPHE (ʼ)
    }
)

# Contrastive-conjunction weighting: sentiment before "but" matters less than
# what follows it ("fine but overhyped" should read negative, not positive).
_CONTRAST_PRE = 0.5
_CONTRAST_POST = 1.5

_INTENSIFIERS: dict[str, float] = {
    "very": 1.4,
    "really": 1.4,
    "absolutely": 1.6,
    "extremely": 1.7,
    "so": 1.3,
    "super": 1.5,
    "incredibly": 1.6,
    "totally": 1.4,
    "completely": 1.4,
    "highly": 1.4,
    "insanely": 1.6,
    "ridiculously": 1.5,
    "remarkably": 1.4,
}
_DAMPENERS: dict[str, float] = {
    "slightly": 0.6,
    "somewhat": 0.7,
    "kinda": 0.7,
    "barely": 0.5,
    "a": 1.0,
    "bit": 0.7,
    "little": 0.7,
}
_NEGATORS = {
    "not",
    "no",
    "never",
    "n't",
    "cannot",
    "cant",
    "can't",
    "without",
    "hardly",
    "neither",
    "nor",
    "isnt",
    "isn't",
    "wasnt",
    "wasn't",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "less",
    # negating contractions — the tokenizer keeps them whole (e.g. "won't"),
    # so each surface form must be listed; the generic `endswith("n't")` check
    # in score() is the backstop for any apostrophe form not enumerated here.
    "wont",
    "won't",
    "wouldnt",
    "wouldn't",
    "couldnt",
    "couldn't",
    "shouldnt",
    "shouldn't",
    "arent",
    "aren't",
    "werent",
    "weren't",
    "havent",
    "haven't",
    "hasnt",
    "hasn't",
    "hadnt",
    "hadn't",
    "aint",
    "ain't",
}

# Presentation variation selectors (U+FE0E/U+FE0F) are stripped so that a
# multi-code-point emoji like ❤️ (U+2764 U+FE0F) matches on its base code point
# exactly once, and a stray selector never scores sentiment on its own.
_VARIATION_SELECTORS = "\ufe0e\ufe0f"  # U+FE0E VS15, U+FE0F VS16


def _emoji_set(chars: str) -> frozenset[str]:
    return frozenset(ch for ch in chars if ch not in _VARIATION_SELECTORS)


_POSITIVE_EMOJI = _emoji_set("🎉🚀😀😃😄😁😊🙂👍❤️💜✨🔥💯🥳😍🤩👏")
_NEGATIVE_EMOJI = _emoji_set("😞😢😭😠😡👎💩😤🤬😩😖💔🙄😒")

_TOKEN_RE = re.compile(r"[a-zA-Z']+")
# Traditional and Simplified Chinese phrases used by Taiwanese and mainland
# product-review communities. Phrase matching is longest-first to prevent
# nested matches such as "不好用" from also scoring "好用" as positive.
# This is a small, auditable baseline, not a claim of corpus-level accuracy.
_ZH_PHRASE_VALENCE: dict[str, float] = {
    "非常好用": 2.8,
    "超級好用": 2.8,
    "超级好用": 2.8,
    "超好用": 2.7,
    "很好用": 2.5,
    "好用": 2.0,
    "服務很好": 2.2,
    "服务很好": 2.2,
    "客服很好": 2.2,
    "客服親切": 2.2,
    "客服亲切": 2.2,
    "品質很好": 2.2,
    "质量很好": 2.2,
    "品質不錯": 1.8,
    "质量不错": 1.8,
    "價格合理": 1.6,
    "价钱合理": 1.6,
    "物超所值": 2.4,
    "值得購買": 2.1,
    "值得购买": 2.1,
    "值得推薦": 2.0,
    "值得推荐": 2.0,
    "出貨很快": 1.8,
    "发货很快": 1.8,
    "到貨很快": 1.8,
    "到货很快": 1.8,
    "非常滿意": 2.5,
    "非常满意": 2.5,
    "不太好用": -2.6,
    "不好用": -2.5,
    "很難用": -2.8,
    "很难用": -2.8,
    "難用": -2.2,
    "难用": -2.2,
    "服務很差": -2.6,
    "服务很差": -2.6,
    "客服很差": -2.6,
    "客服態度差": -2.5,
    "客服态度差": -2.5,
    "客服不回覆": -2.5,
    "客服不回复": -2.5,
    "客服不理人": -2.5,
    "售後服務差": -2.7,
    "售后服务差": -2.7,
    "售後很差": -2.5,
    "售后很差": -2.5,
    "品質很差": -2.7,
    "质量很差": -2.7,
    "品質不好": -2.2,
    "质量不好": -2.2,
    "價格太高": -2.5,
    "价格太高": -2.5,
    "價格太貴": -2.5,
    "价格太贵": -2.5,
    "太貴": -2.1,
    "太贵": -2.1,
    "退款困難": -2.5,
    "退款困难": -2.5,
    "退貨困難": -2.5,
    "退货困难": -2.5,
    "物流很慢": -2.2,
    "物流太慢": -2.2,
    "出貨很慢": -2.2,
    "发货很慢": -2.2,
    "不會再買": -2.7,
    "不会再买": -2.7,
    "不會回購": -2.7,
    "不会回购": -2.7,
    "後悔購買": -2.6,
    "后悔购买": -2.6,
    "浪費錢": -2.6,
    "浪费钱": -2.6,
    "問題一堆": -2.6,
    "问题一堆": -2.6,
    "一直當機": -2.6,
    "一直当机": -2.6,
    "一直閃退": -2.6,
    "一直闪退": -2.6,
    "無法登入": -2.4,
    "无法登录": -2.4,
    "不能登入": -2.4,
    "不能登录": -2.4,
    "一直出錯": -2.2,
    "一直出错": -2.2,
    "沒有回覆": -2.2,
    "没有回复": -2.2,
    "沒人處理": -2.2,
    "没人处理": -2.2,
    "不值得": -2.1,
    "不推薦": -2.2,
    "不推荐": -2.2,
    "踩雷": -2.5,
    "詐騙": -3.0,
    "诈骗": -3.0,
    "假貨": -3.0,
    "假货": -3.0,
    "好評": 1.6,
    "好评": 1.6,
    "滿意": 2.0,
    "满意": 2.0,
    "喜歡": 1.8,
    "喜欢": 1.8,
    "推薦": 1.8,
    "推荐": 1.8,
    "方便": 1.5,
    "穩定": 1.5,
    "稳定": 1.5,
    "順暢": 1.5,
    "流畅": 1.5,
    "划算": 1.6,
    "超值": 2.0,
    "便宜": 1.1,
    "不錯": 1.2,
    "不错": 1.2,
    "爛": -2.6,
    "烂": -2.6,
    "糟糕": -2.6,
    "失望": -2.2,
    "垃圾": -3.0,
    "瑕疵": -1.8,
    "破損": -2.0,
    "破损": -2.0,
    "缺貨": -1.5,
    "缺货": -1.5,
    "延遲": -1.5,
    "延迟": -1.5,
    "卡頓": -1.8,
    "卡顿": -1.8,
    "閃退": -2.5,
    "闪退": -2.5,
    "當機": -2.5,
    "当机": -2.5,
    "貴": -1.2,
    "贵": -1.2,
}
_ZH_NEGATORS = (
    "沒有",
    "没有",
    "不是",
    "不太",
    "不夠",
    "不够",
    "無法",
    "无法",
    "從不",
    "从不",
    "不",
    "沒",
    "没",
    "未",
    "無",
    "无",
)
_ZH_INTENSIFIERS = {
    "非常": 1.6,
    "極度": 1.7,
    "极度": 1.7,
    "超級": 1.6,
    "超级": 1.6,
    "真的": 1.3,
    "相當": 1.3,
    "相当": 1.3,
    "很": 1.3,
    "太": 1.4,
    "超": 1.5,
    "有點": 0.7,
    "有点": 0.7,
    "稍微": 0.7,
    "有些": 0.8,
}
_ZH_CONTRAST = ("但是", "不過", "不过", "可是", "然而", "但")
_ZH_TRIM = " \t\r\n,，。.!！?？:：;；、"
_ZH_SORTED_PHRASES = tuple(
    sorted(_ZH_PHRASE_VALENCE.items(), key=lambda item: (-len(item[0]), item[0]))
)
_ZH_SORTED_NEGATORS = tuple(sorted(_ZH_NEGATORS, key=len, reverse=True))
_ZH_SORTED_INTENSIFIERS = tuple(sorted(_ZH_INTENSIFIERS, key=len, reverse=True))


def _score_chinese(text: str) -> tuple[float, int]:
    """Score known Chinese review phrases with negation and contrast handling."""
    total = 0.0
    hits = 0
    occupied: list[tuple[int, int]] = []
    contrast_positions = [
        position
        for word in _ZH_CONTRAST
        if (position := text.find(word)) >= 0
    ]
    contrast_at = min(contrast_positions, default=-1)

    for phrase, base_value in _ZH_SORTED_PHRASES:
        start = 0
        while (position := text.find(phrase, start)) >= 0:
            end = position + len(phrase)
            start = end
            if any(
                position < old_end and end > old_start
                for old_start, old_end in occupied
            ):
                continue
            occupied.append((position, end))

            prefix = text[max(0, position - 8) : position].rstrip(_ZH_TRIM)
            negator = next(
                (word for word in _ZH_SORTED_NEGATORS if prefix.endswith(word)),
                None,
            )
            intensifier = next(
                (word for word in _ZH_SORTED_INTENSIFIERS if prefix.endswith(word)),
                None,
            )
            value = base_value
            if intensifier:
                value *= _ZH_INTENSIFIERS[intensifier]
            if negator:
                value = -value * 0.85
            if contrast_at >= 0:
                value *= 0.5 if position < contrast_at else 1.5

            total += value
            hits += 1

    return total, hits


@dataclass
class SentimentResult:
    label: Sentiment
    score: float  # signed, roughly [-1, 1]


class LexiconSentiment:
    """Rule-based sentiment scorer. Stateless and thread-safe."""

    name = "lexicon"

    def __init__(self, threshold: float = 0.15):
        self.threshold = threshold

    def score(self, text: str) -> SentimentResult:
        if not text or not text.strip():
            return SentimentResult(Sentiment.NEUTRAL, 0.0)

        text = text.translate(_QUOTE_NORMALIZE)
        tokens = _TOKEN_RE.findall(text.lower())
        but_idx = tokens.index("but") if "but" in tokens else None
        total, hits = _score_chinese(text)
        positive_hits = 0
        negative_hits = 0
        for i, tok in enumerate(tokens):
            val = _LEXICON.get(tok)
            if val is None:
                continue
            hits += 1
            positive_hits += val > 0
            negative_hits += val < 0
            # look back up to 3 tokens for negators / intensifiers
            mult = 1.0
            negated = False
            for prev in tokens[max(0, i - 3) : i]:
                if prev in _NEGATORS or prev.endswith("n't"):
                    negated = True
                if prev in _INTENSIFIERS:
                    mult *= _INTENSIFIERS[prev]
                if prev in _DAMPENERS:
                    mult *= _DAMPENERS[prev]
            v = val * mult
            if negated:
                v = -v * 0.85  # negation flips and slightly dampens
            if but_idx is not None:
                v *= _CONTRAST_PRE if i < but_idx else _CONTRAST_POST
            total += v

        # fixed idioms that don't decompose into single lexicon tokens. A
        # negator DIRECTLY before the idiom ("no lack of", "never went silent")
        # inverts its meaning, so the penalty is suppressed. The negator must be
        # immediately adjacent (only whitespace between): a negator in a
        # neighbouring clause ("gave no warning and went silent") must not
        # cancel the idiom, or genuine churn signals would read neutral.
        lowered = text.lower()
        for phrase, val in _PHRASE_VALENCE.items():
            idx = lowered.find(phrase)
            if idx == -1:
                continue
            before = lowered[:idx]
            preceding = _TOKEN_RE.findall(before)
            prev = preceding[-1] if preceding else ""
            adjacent = bool(prev) and before.rstrip().endswith(prev)
            if adjacent and (prev in _NEGATORS or prev.endswith("n't")):
                continue
            total += val
            hits += 1

        # Explicitly distributed opinions describe a mixed population rather
        # than one author's strong stance ("some users like it, others hate it").
        if {"some", "others"}.issubset(tokens) and positive_hits and negative_hits:
            total *= 0.2

        # emoji contribute directly
        for ch in text:
            if ch in _POSITIVE_EMOJI:
                total += 2
                hits += 1
            elif ch in _NEGATIVE_EMOJI:
                total -= 2
                hits += 1

        if hits == 0:
            return SentimentResult(Sentiment.NEUTRAL, 0.0)

        # VADER-style normalisation: squash unbounded sum into (-1, 1)
        norm = total / (total * total + 4) ** 0.5

        if norm >= self.threshold:
            label = Sentiment.POSITIVE
        elif norm <= -self.threshold:
            label = Sentiment.NEGATIVE
        else:
            label = Sentiment.NEUTRAL
        return SentimentResult(label, round(norm, 4))
