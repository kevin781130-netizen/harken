"""Offline tests for the optional Taiwan PTT source adapter."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from harken.config import Config
from harken.sources.ptt import PTTSource


def _fake_pyptt(monkeypatch, *, newest_index=10, listings=None, details=None):
    class FakeAPI:
        instances = []

        def __init__(self):
            self.login_args = None
            self.logged_out = False
            self.list_calls = []
            type(self).instances.append(self)

        def login(self, username, password):
            self.login_args = (username, password)

        def get_newest_index(self, index_type, *, board):
            assert index_type == "BOARD"
            return newest_index

        def get_post_list(self, *, board, limit, offset):
            self.list_calls.append((board, limit, offset))
            return list(listings or [])

        def get_post(self, *, board, index):
            return (details or {}).get(index)

        def logout(self):
            self.logged_out = True

    fields = SimpleNamespace(
        index="index",
        pass_format_check="pass_format_check",
        title="title",
        content="content",
        comments="comments",
        date="date",
        author="author",
        url="url",
        push_number="push_number",
    )
    comment_fields = SimpleNamespace(type="type", content="content")
    fake_module = SimpleNamespace(
        API=FakeAPI,
        NewIndex=SimpleNamespace(BOARD="BOARD"),
        PostField=fields,
        CommentField=comment_fields,
    )
    monkeypatch.setattr("harken.sources.ptt._load_pyptt", lambda: fake_module)
    return FakeAPI


def _post(index, *, title, content, date="Tue Dec 08 13:00:00 2026", comments=None):
    return {
        "index": index,
        "title": title,
        "content": content,
        "date": date,
        "author": "tester",
        "url": f"https://www.ptt.cc/bbs/Gossiping/M.test.{index}.A.html",
        "pass_format_check": True,
        "comments": comments or [],
    }


def test_ptt_requires_credentials_and_boards():
    with pytest.raises(RuntimeError, match="HARKEN_PTT_USERNAME"):
        PTTSource(boards=["Gossiping"]).fetch("品牌")
    with pytest.raises(RuntimeError, match="HARKEN_PTT_BOARDS"):
        PTTSource(username="id", password="secret").fetch("品牌")


def test_ptt_normalizes_post_body_comments_and_taiwan_time(monkeypatch):
    listings = [
        {"index": 9, "title": "品牌討論", "author": "tester"},
        {"index": 10, "title": "其他文章", "author": "tester"},
    ]
    details = {
        9: _post(
            9,
            title="品牌討論",
            content="這個品牌的品質不錯",
            comments=[
                {"type": "PUSH", "content": "值得推薦"},
                {"type": "BOO", "content": "價格太高"},
            ],
        ),
        10: _post(10, title="其他文章", content="正文提到品牌的售後服務"),
    }
    fake_api = _fake_pyptt(
        monkeypatch, newest_index=10, listings=listings, details=details
    )

    page = PTTSource(
        username="ptt-user", password="not-stored", boards=["Gossiping"]
    ).fetch_page("品牌", limit=2)

    assert len(page.mentions) == 2
    assert page.mentions[0].source == "ptt"
    assert page.mentions[0].author == "tester"
    assert "值得推薦" in page.mentions[0].text
    assert page.mentions[0].score == 0
    assert page.mentions[0].created_at == datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)
    assert page.mentions[1].url.endswith("10.A.html")
    assert page.next_cursor == '{"before": {"Gossiping": 8}, "v": 1}'
    api = fake_api.instances[-1]
    assert api.login_args == ("ptt-user", "not-stored")
    assert api.logged_out


def test_ptt_backfill_cursor_uses_absolute_index_when_new_posts_arrive(monkeypatch):
    listings = [{"index": 7}, {"index": 8}]
    fake_api = _fake_pyptt(monkeypatch, newest_index=12, listings=listings, details={})
    source = PTTSource(username="id", password="secret", boards=["Gossiping"])

    page = source.fetch_page(
        "品牌",
        limit=2,
        cursor='{"v": 1, "before": {"Gossiping": 8}}',
    )

    assert page.next_cursor is not None
    assert fake_api.instances[-1].list_calls == [("Gossiping", 2, 4)]


def test_ptt_incremental_scan_ignores_backfill_cursor_and_filters_since(monkeypatch):
    listings = [{"index": 9}, {"index": 10}]
    details = {
        9: _post(9, title="品牌舊討論", content="舊內容", date="Tue Dec 08 11:00:00 2026"),
        10: _post(10, title="品牌新討論", content="新內容", date="Tue Dec 08 13:00:00 2026"),
    }
    fake_api = _fake_pyptt(
        monkeypatch, newest_index=10, listings=listings, details=details
    )
    since = datetime(2026, 12, 8, 4, 0, tzinfo=timezone.utc)

    page = PTTSource(username="id", password="secret", boards=["Gossiping"]).fetch_page(
        "品牌",
        limit=2,
        cursor='{"v": 1, "before": {"Gossiping": 1}}',
        since=since,
    )

    assert [mention.title for mention in page.mentions] == ["品牌新討論"]
    assert page.next_cursor is None
    assert fake_api.instances[-1].list_calls == [("Gossiping", 2, 0)]


def test_ptt_rejects_malformed_cursor(monkeypatch):
    _fake_pyptt(monkeypatch, newest_index=10, listings=[], details={})
    source = PTTSource(username="id", password="secret", boards=["Gossiping"])
    with pytest.raises(ValueError, match="invalid PTT pagination cursor"):
        source.fetch_page("品牌", cursor="not-json")


def test_ptt_config_exposes_only_configured_source_options():
    cfg = Config(
        ptt_username="ptt-user",
        ptt_password="local-secret",
        ptt_boards=["Gossiping", "Lifeismoney"],
    )
    assert cfg.source_options("ptt") == {
        "username": "ptt-user",
        "password": "local-secret",
        "boards": ["Gossiping", "Lifeismoney"],
    }
    assert cfg.sources == ["hackernews", "bluesky"]
