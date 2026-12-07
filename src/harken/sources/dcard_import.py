"""Import Dcard data from an operator-supplied, authorized CSV or JSON export.

This adapter performs no network requests, login, browser automation, or
collection from Dcard. It only reads a local file supplied by the operator.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harken.models import Mention
from harken.sources.base import FetchPage, Source

_MAX_IMPORT_BYTES = 25 * 1024 * 1024
_DATE_FIELDS = ("created_at", "createdAt", "published_at", "publishedAt", "timestamp", "date")
_TITLE_FIELDS = ("title", "post_title", "subject")
_BODY_FIELDS = ("content", "body", "text", "description", "excerpt")
_URL_FIELDS = ("url", "link", "permalink", "post_url")
_AUTHOR_FIELDS = ("author", "nickname", "user_name", "username")
_SCORE_FIELDS = ("like_count", "likeCount", "likes", "score", "upvotes")


def _first(record: dict[str, Any], fields: tuple[str, ...]) -> Any:
    for field in fields:
        value = record.get(field)
        if value is not None and value != "":
            return value
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return str(
            value.get("nickname")
            or value.get("name")
            or value.get("username")
            or value.get("display_name")
            or ""
        ).strip()
    return str(value).strip()


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _datetime(value: Any) -> datetime | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
        if abs(seconds) >= 100_000_000_000:
            seconds /= 1000
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        numeric = float(raw)
    except ValueError:
        numeric = None
    if numeric is not None:
        return _datetime(numeric)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
    if parsed is None:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                parsed = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _comments(value: Any) -> list[dict[str, Any]]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [{"text": value}] if value.strip() else []
    if not isinstance(value, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            normalized.append(item)
        elif isinstance(item, str) and item.strip():
            normalized.append({"text": item.strip()})
    return normalized


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise RuntimeError(f"Dcard import file does not exist or is not a file: {path}")
    size = path.stat().st_size
    if size > _MAX_IMPORT_BYTES:
        raise RuntimeError(
            f"Dcard import file exceeds the {_MAX_IMPORT_BYTES // (1024 * 1024)} MB limit"
        )
    suffix = path.suffix.casefold()
    if suffix not in {".csv", ".json"}:
        raise ValueError("Dcard import supports only .csv and .json files")

    raw = path.read_text(encoding="utf-8-sig")
    if suffix == ".csv":
        return [dict(row) for row in csv.DictReader(raw.splitlines())]

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid Dcard JSON export: {exc.msg}") from exc

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = payload.get("posts", payload.get("data"))
        if isinstance(records, dict):
            records = records.get("posts", records.get("items"))
        if records is None and any(key in payload for key in _TITLE_FIELDS + _BODY_FIELDS):
            records = [payload]
    else:
        records = None

    if not isinstance(records, list):
        raise ValueError("Dcard JSON must be an array or contain a posts/data array")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("each Dcard export post must be a JSON object")
    return records


def _post_mentions(record: dict[str, Any], query: str) -> list[Mention]:
    title = _text(_first(record, _TITLE_FIELDS))
    body = _text(_first(record, _BODY_FIELDS))
    post_url = _text(_first(record, _URL_FIELDS)) or None
    author = _text(_first(record, _AUTHOR_FIELDS)) or None
    created_at = _datetime(_first(record, _DATE_FIELDS))
    score = _integer(_first(record, _SCORE_FIELDS))
    comments = _comments(record.get("comments"))
    query_folded = query.casefold()
    post_matches = query_folded in f"{title}\n{body}".casefold()

    matching_comments = []
    for index, comment in enumerate(comments):
        comment_text = _text(_first(comment, ("content", "text", "body", "message")))
        if comment_text and query_folded in comment_text.casefold():
            matching_comments.append((index, comment, comment_text))

    if not post_matches and not matching_comments:
        return []

    mentions: list[Mention] = []
    if post_matches and created_at is not None:
        mentions.append(
            Mention(
                source="dcard_import",
                query=query,
                author=author,
                title=title or None,
                text=body,
                url=post_url,
                created_at=created_at,
                score=score,
            )
        )

    selected_comments = (
        list(enumerate(comments))
        if post_matches
        else [(index, comment) for index, comment, _ in matching_comments]
    )
    for index, comment in selected_comments:
        comment_text = _text(_first(comment, ("content", "text", "body", "message")))
        if not comment_text:
            continue
        comment_date = _datetime(_first(comment, _DATE_FIELDS)) or created_at
        if comment_date is None:
            continue
        comment_id = _text(_first(comment, ("id", "comment_id", "commentId"))) or str(index)
        comment_url = _text(_first(comment, _URL_FIELDS))
        if not comment_url and post_url:
            comment_url = f"{post_url}#comment-{comment_id}"
        comment_author = _text(_first(comment, _AUTHOR_FIELDS)) or author
        mentions.append(
            Mention(
                source="dcard_import",
                query=query,
                author=comment_author,
                title=f"Comment on: {title}" if title else None,
                text=comment_text,
                url=comment_url or None,
                created_at=comment_date,
                score=_integer(_first(comment, _SCORE_FIELDS)),
            )
        )
    return mentions


class DcardImportSource(Source):
    """Read an authorized local Dcard export and normalize posts/comments."""

    name = "dcard_import"
    label = "Dcard import"
    needs_config = True

    def __init__(self, path: str | None = None, **options):
        super().__init__(**options)
        self.path = path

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
        if not self.path:
            raise RuntimeError(
                "Dcard import requires HARKEN_DCARD_IMPORT_PATH pointing to an authorized local export."
            )
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit < 1:
            raise ValueError("limit must be at least 1")

        path = Path(self.path).expanduser()
        records = _load_records(path)
        mentions = [
            mention
            for record in records
            for mention in _post_mentions(record, query.strip())
        ]
        mentions.sort(key=lambda mention: (mention.created_at, mention.id), reverse=True)

        if since is not None:
            boundary = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
            mentions = [mention for mention in mentions if mention.created_at > boundary]
            offset = 0
        else:
            try:
                offset = int(cursor) if cursor is not None else 0
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid Dcard import pagination cursor") from exc
            if offset < 0:
                raise ValueError("invalid Dcard import pagination cursor")

        page = mentions[offset : offset + limit]
        end = offset + len(page)
        next_cursor = str(end) if since is None and end < len(mentions) else None
        return FetchPage(page, next_cursor)
