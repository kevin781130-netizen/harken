"""Taiwan PTT source via the optional PyPtt SDK.

The adapter is deliberately opt-in: PTT requires a user account and blocks
many cloud-hosting IP ranges. Credentials are read from local configuration
and are never persisted by Harken.
"""

from __future__ import annotations

import importlib
import json
import re
from datetime import datetime, timedelta, timezone

from harken.models import Mention
from harken.sources.base import FetchPage, Source

_PTT_TZ = timezone(timedelta(hours=8))
_MAX_POSTS_PER_BOARD = 20
_MONTHS = {
    name: index
    for index, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}
_PTT_DATE = re.compile(
    r"^[A-Za-z]{3}\s+([A-Za-z]{3})\s+(\d{1,2})\s+"
    r"(\d{2}):(\d{2}):(\d{2})\s+(\d{4})$"
)


def _load_pyptt():
    """Import PyPtt only when this optional source is actually used."""
    try:
        return importlib.import_module("PyPtt")
    except ImportError as exc:
        raise RuntimeError(
            "PTT source requires the optional PyPtt dependency. "
            "Install it with pip install -e '.[ptt]' on Python 3.11+."
        ) from exc


def _field(record: dict, field, fallback: str):
    """Read both PyPtt enum-keyed dictionaries and their JSON string form."""
    if not isinstance(record, dict):
        return None
    candidates = (field, getattr(field, "value", None), fallback)
    for key in candidates:
        if key is not None and key in record:
            return record[key]
    return None


def _parse_ptt_datetime(value) -> datetime | None:
    """Parse PyPtt's English PTT timestamp as Taiwan local time, then UTC."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None

    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        parsed = None

    if parsed is None:
        match = _PTT_DATE.fullmatch(raw)
        if match:
            month_name, day, hour, minute, second, year = match.groups()
            month = _MONTHS.get(month_name.title())
            if month is None:
                return None
            try:
                parsed = datetime(
                    int(year),
                    month,
                    int(day),
                    int(hour),
                    int(minute),
                    int(second),
                    tzinfo=_PTT_TZ,
                )
            except ValueError:
                return None
        else:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
                try:
                    parsed = datetime.strptime(raw, fmt).replace(tzinfo=_PTT_TZ)
                    break
                except ValueError:
                    continue

    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_PTT_TZ)
    return parsed.astimezone(timezone.utc)


def _decode_cursor(cursor: str | None) -> dict[str, int | None]:
    if not cursor:
        return {}
    try:
        payload = json.loads(cursor)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid PTT pagination cursor") from exc
    before = payload.get("before") if isinstance(payload, dict) else None
    if not isinstance(payload, dict) or payload.get("v") != 1 or not isinstance(before, dict):
        raise ValueError("invalid PTT pagination cursor")
    for board, index in before.items():
        if not isinstance(board, str) or (
            index is not None and (isinstance(index, bool) or not isinstance(index, int) or index < 0)
        ):
            raise ValueError("invalid PTT pagination cursor")
    return before


def _encode_cursor(before: dict[str, int | None]) -> str | None:
    if not any(index is not None for index in before.values()):
        return None
    return json.dumps({"v": 1, "before": before}, ensure_ascii=False, sort_keys=True)


def _comment_score(comments: list, comment_type_field) -> int | None:
    if not comments:
        return None
    score = 0
    for comment in comments:
        kind = str(_field(comment, comment_type_field, "type") or "").casefold()
        if "push" in kind or kind in {"推", "推文"}:
            score += 1
        elif "boo" in kind or kind in {"噓", "噓文"}:
            score -= 1
    return score


def _integer_score(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    match = re.search(r"-?\d+", str(value or ""))
    return int(match.group(0)) if match else None


class PTTSource(Source):
    """Search configured PTT boards and normalize matching posts into Mentions."""

    name = "ptt"
    label = "PTT"
    needs_config = True

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        boards: list[str] | str | None = None,
        **options,
    ):
        super().__init__(**options)
        self.username = username
        self.password = password
        if isinstance(boards, str):
            boards = boards.split(",")
        self.boards = list(
            dict.fromkeys(
                board.strip()
                for board in (boards or [])
                if isinstance(board, str) and board.strip()
            )
        )

    def fetch(self, query: str, limit: int = 50) -> list[Mention]:
        return self.fetch_page(query, limit=limit).mentions

    def fetch_page(
        self,
        query: str,
        limit: int = 50,
        *,
        cursor: str | None = None,
        since: datetime | None = None,
    ) -> FetchPage:
        if not self.username or not self.password:
            raise RuntimeError(
                "PTT requires HARKEN_PTT_USERNAME and HARKEN_PTT_PASSWORD."
            )
        if not self.boards:
            raise RuntimeError("PTT requires at least one board in HARKEN_PTT_BOARDS.")

        ptt = _load_pyptt()
        api = ptt.API()
        logged_in = False
        try:
            api.login(self.username, self.password)
            logged_in = True

            # PTT board indices are stable; an absolute "before index" cursor
            # avoids skipping posts if new posts arrive between backfill pages.
            before = {} if since is not None else _decode_cursor(cursor)
            next_before: dict[str, int | None] = {}
            mentions: list[Mention] = []
            board_limit = min(max(int(limit), 1), _MAX_POSTS_PER_BOARD)
            query_folded = query.casefold()

            for board in self.boards:
                if since is not None:
                    end_index = None
                elif board in before and before[board] is None:
                    next_before[board] = None
                    continue
                else:
                    end_index = before.get(board)

                newest_index = int(api.get_newest_index(ptt.NewIndex.BOARD, board=board) or 0)
                if newest_index <= 0:
                    next_before[board] = None
                    continue

                end_index = min(newest_index, end_index) if end_index is not None else newest_index
                if end_index <= 0:
                    next_before[board] = None
                    continue

                offset = max(newest_index - end_index, 0)
                take = min(board_limit, end_index)
                listings = api.get_post_list(board=board, limit=take, offset=offset)
                indices: list[int] = []

                for listing in listings:
                    index = _field(listing, ptt.PostField.index, "index")
                    try:
                        index = int(index)
                    except (TypeError, ValueError):
                        continue
                    indices.append(index)

                    post = api.get_post(board=board, index=index)
                    if not isinstance(post, dict):
                        continue
                    format_ok = _field(
                        post, ptt.PostField.pass_format_check, "pass_format_check"
                    )
                    if format_ok is False:
                        continue

                    title = str(
                        _field(post, ptt.PostField.title, "title")
                        or _field(listing, ptt.PostField.title, "title")
                        or ""
                    ).strip()
                    body = str(_field(post, ptt.PostField.content, "content") or "").strip()
                    comments = _field(post, ptt.PostField.comments, "comments") or []
                    comment_texts = [
                        str(_field(comment, ptt.CommentField.content, "content") or "").strip()
                        for comment in comments
                    ]
                    comment_texts = [value for value in comment_texts if value]
                    searchable = "\n".join((title, body, *comment_texts))
                    if query_folded not in searchable.casefold():
                        continue

                    created_at = _parse_ptt_datetime(
                        _field(post, ptt.PostField.date, "date")
                    )
                    if created_at is None or (since is not None and created_at <= since):
                        continue

                    score = _comment_score(comments, ptt.CommentField.type)
                    if score is None:
                        score = _integer_score(
                            _field(post, ptt.PostField.push_number, "push_number")
                            or _field(listing, ptt.PostField.push_number, "push_number")
                        )

                    text = "\n".join(value for value in (body, *comment_texts) if value)
                    mentions.append(
                        Mention(
                            source=self.name,
                            query=query,
                            author=(
                                _field(post, ptt.PostField.author, "author")
                                or _field(listing, ptt.PostField.author, "author")
                            ),
                            title=title or None,
                            text=text,
                            url=_field(post, ptt.PostField.url, "url") or None,
                            created_at=created_at,
                            score=score,
                        )
                    )

                next_before[board] = min(indices) - 1 if indices and min(indices) > 1 else None

            next_cursor = None if since is not None else _encode_cursor(next_before)
            return FetchPage(mentions, next_cursor)
        finally:
            if logged_in:
                try:
                    api.logout()
                except Exception:
                    # Preserve the original fetch/login error; logout is cleanup only.
                    pass
