# Authorized Dcard file import

Harken's Dcard integration is a **local file importer**, not a Dcard crawler.

It does not log in to Dcard, call undocumented endpoints, automate a browser,
or collect content from the service. Supply a CSV or JSON export that you are
authorized to possess and process. You are responsible for the export's source,
permissions, retention, and compliance with Dcard's terms and applicable law.

## Configure

Set the path in the local, git-ignored .env file:

    HARKEN_SOURCES=hackernews,bluesky,dcard_import
    HARKEN_DCARD_IMPORT_PATH=/absolute/path/to/authorized-dcard-export.json

CSV is also supported:

    HARKEN_DCARD_IMPORT_PATH=/absolute/path/to/authorized-dcard-export.csv

No new database or service is created. Imported posts and comments enter the
existing Mention pipeline and are stored in the existing Harken SQLite file.

## JSON format

A top-level array, or an object containing posts or data, is accepted:

    {
      "posts": [
        {
          "id": "post-123",
          "title": "產品使用心得",
          "content": "文章正文",
          "author": "匿名使用者",
          "created_at": "2026-12-07T10:00:00+08:00",
          "url": "https://www.dcard.tw/f/example/p/post-123",
          "like_count": 12,
          "comments": [
            {
              "id": "comment-456",
              "content": "客服回覆很慢",
              "author": "留言者",
              "created_at": "2026-12-07T11:00:00+08:00",
              "like_count": 3
            }
          ]
        }
      ]
    }

The importer also accepts common aliases such as body/text,
published_at/timestamp, link/permalink, and likes/score.
CSV uses the same post columns; put a JSON array of comment objects in the
comments cell to retain individual comment records.

## Normalization and pagination

- A matching post becomes one Mention; when its post text matches the query,
  its comments are also preserved as individual mentions.
- If only a comment matches, that matching comment is imported separately.
- Comment URLs use the source URL plus a stable comment fragment when no direct
  comment URL is supplied.
- ISO timestamps and Unix epoch seconds/milliseconds are accepted and
  normalized to UTC. Rows without a usable timestamp are skipped.
- Backfill uses a numeric offset cursor. Keep the input file unchanged during
  a multi-page backfill so offsets remain stable.
- Incremental scans use the existing Harken since boundary.
- Files larger than 25 MB and formats other than UTF-8 CSV/JSON are rejected.

## Run

    harken track "你的品牌關鍵字"

Run the command from the directory containing the configured .env file.
The source is opt-in and is never added to Harken's zero-config defaults.
