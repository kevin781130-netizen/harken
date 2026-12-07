# Chinese-language analysis

Harken includes a small, transparent Chinese review lexicon for Traditional and Simplified Chinese. It is designed for first-pass social listening and pain-point triage, not as a benchmarked production sentiment model.

## Install the optional segmenter

The built-in Chinese phrase sentiment rules work without extra dependencies. Install the optional MIT-licensed Jieba segmenter to improve Chinese topic extraction:

    pip install -e ".[zh]"

When the optional Jieba extra is installed, the insights module imports it for Chinese word segmentation. Without it, Harken falls back to deterministic Chinese character bigrams; the English pipeline and existing data remain unchanged.

## What is normalized

Common cross-market Chinese pain-point aliases are grouped under shared theme labels:

- pricing: 價格、價錢、费用、收费、售价
- support: 客服、客戶服務、售後、售后
- shipping: 物流、配送、出貨、发货、快遞
- refunds: 退款、退費、退貨、退货
- quality: 品質、质量、品控、瑕疵、做工
- features: 功能、功能性
- compatibility: 相容、兼容、支援、支持
- documentation: 教學、教程、說明書、文檔
- account: 登入、登录、帳號、账号、驗證
- setup: 安裝、安装、設定、设置
- performance: 當機、当机、崩潰、崩溃、閃退、卡頓、卡顿、效能、性能

These aliases let the dashboard compare recurring issues across Traditional Chinese, Simplified Chinese, and English. They are intentionally conservative and do not imply that every regional synonym or slang term is covered.

## Sentiment behavior

The built-in phrase lexicon covers common review language such as 好用 / 不好用, 推薦 / 不推薦, 服務很好 / 服務很差, 價格合理 / 太貴, 退款困難, 物流很慢, 不會再買, and their Simplified Chinese counterparts. It applies basic negation, intensifier, and contrast weighting.

This remains a baseline lexicon. Sarcasm, dialect, context-dependent words, mixed opinions, and domain-specific slang can still be misclassified. Validate it against a manually labelled sample of your target market before using sentiment scores as business KPIs.

## Upstream and licensing

- Jieba (https://github.com/fxsjy/jieba) is MIT-licensed and is used as an optional runtime dependency. Harken does not vendor its implementation or dictionary files.
- Harken's Chinese sentiment phrases and cross-market theme aliases are maintained as a small Harken-specific ruleset.
- The much larger cntext package was not added because its broad scientific-analysis dependency stack is unnecessary for Harken's narrow ingest-and-triage path.
