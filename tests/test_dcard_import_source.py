"""Offline tests for the authorized local Dcard CSV/JSON import source."""

import json
from datetime import datetime, timezone

import pytest

from harken.config import Config
from harken.sources.dcard_import import DcardImportSource


def test_json_import_preserves_post_and_comment_as_separate_mentions(tmp_path):
    path = tmp_path / "dcard.json"
    path.write_text(
        json.dumps(
            {
                "posts": [
                    {
                        "id": "post-1",
                        "title": "請問 Harken 好用嗎？",
                        "content": "想知道大家使用 Harken 的心得。",
                        "author": "alice",
                        "created_at": "2026-12-07T10:00:00+08:00",
                        "url": "https://www.dcard.tw/f/software/p/post-1",
                        "like_count": 12,
                        "comments": [
                            {
                                "id": "comment-1",
                                "content": "客服回覆很慢",
                                "author": "bob",
                                "created_at": "2026-12-07T11:00:00+08:00",
                                "like_count": 3,
                            },
                            {
                                "id": "comment-2",
                                "content": "物流很快",
                                "author": "carol",
                            },
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    mentions = DcardImportSource(path=str(path)).fetch("Harken", limit=10)

    assert len(mentions) == 3
    post = next(item for item in mentions if item.title == "請問 Harken 好用嗎？")
    comment = next(item for item in mentions if item.author == "bob")
    assert post.source == "dcard_import"
    assert post.created_at == datetime(2026, 12, 7, 2, 0, tzinfo=timezone.utc)
    assert post.score == 12
    assert comment.title == "Comment on: 請問 Harken 好用嗎？"
    assert comment.text == "客服回覆很慢"
    assert comment.url.endswith("#comment-comment-1")
    assert comment.created_at == datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc)


def test_json_comment_only_match_imports_only_matching_comment(tmp_path):
    path = tmp_path / "dcard.json"
    path.write_text(
        json.dumps(
            [
                {
                    "title": "一般討論",
                    "content": "這是一篇沒有關鍵字的文章",
                    "created_at": "2026-12-07T10:00:00Z",
                    "url": "https://example.test/post/1",
                    "comments": [
                        {"id": "1", "text": "Harken 的客服很差"},
                        {"id": "2", "text": "其他無關留言"},
                    ],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    mentions = DcardImportSource(path=str(path)).fetch("Harken")

    assert len(mentions) == 1
    assert mentions[0].text == "Harken 的客服很差"
    assert mentions[0].url.endswith("#comment-1")


def test_csv_import_parses_utf8_bom_and_epoch_milliseconds(tmp_path):
    path = tmp_path / "dcard.csv"
    path.write_text(
        "\ufefftitle,content,author,created_at,url,like_count\n"
        "Harken 評價,品質很好,alice,1796637600000,https://example.test/post/2,8\n",
        encoding="utf-8",
    )

    mentions = DcardImportSource(path=str(path)).fetch("Harken")

    assert len(mentions) == 1
    assert mentions[0].text == "品質很好"
    assert mentions[0].score == 8
    assert mentions[0].created_at == datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)


def test_json_comments_in_csv_cell_are_decoded(tmp_path):
    path = tmp_path / "dcard.csv"
    path.write_text(
        'title,content,created_at,comments\n'
        'Harken,文章內容,2026-12-07T10:00:00Z,"[{""id"":""c1"",""text"":""客服很差""}]"\n',
        encoding="utf-8",
    )

    mentions = DcardImportSource(path=str(path)).fetch("Harken")

    assert len(mentions) == 2
    assert any(item.text == "客服很差" for item in mentions)


def test_since_filters_newer_posts_and_comments(tmp_path):
    path = tmp_path / "dcard.json"
    path.write_text(
        json.dumps(
            [
                {
                    "title": "Harken 舊文章",
                    "content": "Harken old",
                    "created_at": "2026-12-06T10:00:00Z",
                    "url": "https://example.test/old",
                },
                {
                    "title": "Harken 新文章",
                    "content": "Harken new",
                    "created_at": "2026-12-08T10:00:00Z",
                    "url": "https://example.test/new",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    page = DcardImportSource(path=str(path)).fetch_page(
        "Harken",
        since=datetime(2026, 12, 7, tzinfo=timezone.utc),
    )

    assert [item.title for item in page.mentions] == ["Harken 新文章"]
    assert page.next_cursor is None


def test_backfill_cursor_pages_are_stable_and_exhaust(tmp_path):
    path = tmp_path / "dcard.json"
    records = [
        {
            "title": f"Harken post {index}",
            "content": "Harken review",
            "created_at": f"2026-12-{index:02d}T10:00:00Z",
            "url": f"https://example.test/{index}",
        }
        for index in range(1, 5)
    ]
    path.write_text(json.dumps(records), encoding="utf-8")
    source = DcardImportSource(path=str(path))

    first = source.fetch_page("Harken", limit=2)
    second = source.fetch_page("Harken", limit=2, cursor=first.next_cursor)

    assert [item.title for item in first.mentions] == ["Harken post 4", "Harken post 3"]
    assert [item.title for item in second.mentions] == ["Harken post 2", "Harken post 1"]
    assert first.next_cursor == "2"
    assert second.next_cursor is None


def test_import_requires_a_configured_local_file():
    with pytest.raises(RuntimeError, match="HARKEN_DCARD_IMPORT_PATH"):
        DcardImportSource().fetch("Harken")


def test_import_rejects_unsupported_extensions_and_invalid_json(tmp_path):
    unsupported = tmp_path / "dcard.xlsx"
    unsupported.write_text("not supported", encoding="utf-8")
    with pytest.raises(ValueError, match="only .csv and .json"):
        DcardImportSource(path=str(unsupported)).fetch("Harken")

    malformed = tmp_path / "dcard.json"
    malformed.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid Dcard JSON"):
        DcardImportSource(path=str(malformed)).fetch("Harken")


def test_import_rejects_negative_cursor_and_empty_query(tmp_path):
    path = tmp_path / "dcard.json"
    path.write_text("[]", encoding="utf-8")
    source = DcardImportSource(path=str(path))
    with pytest.raises(ValueError, match="invalid Dcard import pagination cursor"):
        source.fetch_page("Harken", cursor="-1")
    with pytest.raises(ValueError, match="query must not be empty"):
        source.fetch(" ")


def test_dcard_import_config_is_registered():
    cfg = Config(dcard_import_path="/tmp/authorized-dcard.json")
    assert cfg.source_options("dcard_import") == {"path": "/tmp/authorized-dcard.json"}
