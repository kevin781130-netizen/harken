"""Tests for the no-API-key lexicon sentiment analyzer."""

from harken.analyze.sentiment import LexiconSentiment
from harken.models import Sentiment


def make():
    return LexiconSentiment()


def test_clearly_positive():
    a = make()
    r = a.score("This tool is absolutely fantastic, I love it!")
    assert r.label is Sentiment.POSITIVE
    assert r.score > 0.2


def test_clearly_negative():
    a = make()
    r = a.score("Honestly terrible experience, buggy and frustrating. I hate it.")
    assert r.label is Sentiment.NEGATIVE
    assert r.score < -0.2


def test_neutral_factual():
    a = make()
    r = a.score("The release ships on Tuesday and supports SQLite.")
    assert r.label is Sentiment.NEUTRAL


def test_negation_flips_positive():
    a = make()
    pos = a.score("This is good.")
    neg = a.score("This is not good.")
    assert pos.score > 0
    assert neg.score < pos.score  # negation pulls it down / negative


def test_intensifier_amplifies():
    a = make()
    plain = a.score("good")
    strong = a.score("very good")
    assert strong.score > plain.score


def test_empty_is_neutral():
    a = make()
    r = a.score("")
    assert r.label is Sentiment.NEUTRAL
    assert r.score == 0.0


def test_emoji_positive():
    a = make()
    r = a.score("shipped it 🎉🚀")
    assert r.score > 0


def test_typographic_apostrophe_negates_like_ascii():
    a = make()
    ascii_quote = a.score("I don't like it")
    curly_quote = a.score("I don’t like it")
    assert ascii_quote.label is Sentiment.NEGATIVE
    assert curly_quote.label is Sentiment.NEGATIVE
    assert curly_quote.score == ascii_quote.score


def test_but_contrast_favors_the_second_clause():
    a = make()
    r = a.score("Quill is fine but overhyped. The sync is bad, the price is worse.")
    assert r.label is Sentiment.NEGATIVE


def test_churn_language_reads_negative():
    a = make()
    r = a.score("We switched off Acme after the third outage. Support never replied.")
    assert r.label is Sentiment.NEGATIVE


def test_price_hike_with_no_notice_reads_negative():
    a = make()
    r = a.score("Acme just raised prices 40% with no notice.")
    assert r.label is Sentiment.NEGATIVE


def test_less_negative_language_reads_positive():
    r = make().score("The UI is cleaner and way less bloated.")
    assert r.label is Sentiment.POSITIVE


def test_common_product_complaints_read_negative():
    samples = [
        "The price went up again and is too much for me.",
        "It keeps crashing and performance is rough.",
        "The lack of reliable sync is a non-starter.",
        "I don't trust it; that is a dealbreaker.",
    ]
    assert all(make().score(text).label is Sentiment.NEGATIVE for text in samples)


def test_no_complaints_reads_positive():
    assert make().score("No complaints from our team.").label is Sentiment.POSITIVE


def test_fixed_bug_reads_positive():
    assert (
        make().score("The bug was fixed and now everything works perfectly.").label
        is Sentiment.POSITIVE
    )


def test_explicitly_split_opinions_read_neutral():
    assert make().score("Some users like it and others hate it.").label is Sentiment.NEUTRAL


def test_stock_mild_phrases_stay_neutral():
    assert make().score("It works as described.").label is Sentiment.NEUTRAL
    assert make().score("It is fine, nothing special.").label is Sentiment.NEUTRAL


def test_variation_selector_emoji_do_not_leak_positive():
    # ❤️ is U+2764 U+FE0F; the trailing variation selector must not add a
    # second +2 and must not flip negative/neutral emoji.
    a = make()
    assert round(a.score("❤️").score, 4) == round(a.score("👍").score, 4)
    assert a.score("👎️").label is Sentiment.NEGATIVE  # thumbs-down + VS16
    assert a.score("writing ✍️ docs").label is Sentiment.NEUTRAL
    assert a.score("bare selector \ufe0f only").label is Sentiment.NEUTRAL


def test_contraction_negators_flip_positive():
    a = make()
    for text in (
        "I won't recommend this",
        "I wouldn't recommend this",
        "I couldn't recommend this",
        "I haven't enjoyed it",
        "It hasn't improved",
        "I wont recommend this",
    ):
        assert a.score(text).label is Sentiment.NEGATIVE, text


def test_negated_negative_phrase_is_not_negative():
    # "no lack of X" must not read as negative just because "lack of" appears.
    assert make().score("no lack of features here").label is not Sentiment.NEGATIVE


def test_phrase_negation_does_not_cross_clause_boundaries():
    # A negator in a NEIGHBOURING clause must not cancel a negative idiom —
    # otherwise genuine churn/silence signals would read neutral.
    a = make()
    for text in (
        "They gave no warning and went silent",
        "Got no reply, radio silence ever since",
        "no doubt they went silent for weeks",
    ):
        assert a.score(text).label is Sentiment.NEGATIVE, text


def test_traditional_chinese_positive_review_is_scored():
    result = make().score("這款商品很好用，客服親切，出貨很快，值得推薦")
    assert result.label is Sentiment.POSITIVE
    assert result.score > 0.2


def test_simplified_chinese_negative_review_is_scored():
    result = make().score("产品质量很差，客服不回复，退款困难，而且太贵")
    assert result.label is Sentiment.NEGATIVE
    assert result.score < -0.2


def test_chinese_negation_and_intensifier_are_applied():
    analyzer = make()
    plain = analyzer.score("好用")
    intensified = analyzer.score("非常好用")
    negated = analyzer.score("不太好用")
    assert intensified.score > plain.score
    assert negated.label is Sentiment.NEGATIVE
    assert negated.score < 0


def test_chinese_contrast_weights_the_clause_after_but():
    result = make().score("價格合理，但是客服很差")
    assert result.label is Sentiment.NEGATIVE


def test_chinese_neutral_text_stays_neutral():
    result = make().score("本次更新於星期三發布，支援 Windows 和 macOS")
    assert result.label is Sentiment.NEUTRAL


def test_chinese_notification_word_does_not_create_false_positive_sentiment():
    result = make().score("推播通知已更新，請查看系統設定")
    assert result.label is Sentiment.NEUTRAL
