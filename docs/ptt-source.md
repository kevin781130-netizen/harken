# PTT source

Harken's PTT adapter is opt-in and uses the third-party PyPtt SDK.

## Requirements and constraints

- Python 3.11 or newer (PyPtt requirement).
- A PTT account and locally supplied credentials.
- A non-cloud network connection: PTT blocks many cloud-hosting IP ranges.
- Only read operations are used. Harken does not post, reply, push, or modify PTT accounts.
- PyPtt is an optional LGPL-3.0 dependency; it is not copied into Harken's MIT-licensed source tree.

## Install

From the Harken repository:

    pip install -e ".[ptt]"

## Configure

Keep credentials in the local, git-ignored .env file. Never commit it.

    HARKEN_SOURCES=hackernews,bluesky,ptt
    HARKEN_PTT_USERNAME=your_ptt_id
    HARKEN_PTT_PASSWORD=your_ptt_password
    HARKEN_PTT_BOARDS=Gossiping,Lifeismoney,MobileComm

The adapter requires an explicit board allowlist. It scans at most 20 recent posts per board per page, fetches post bodies and push/boo comments, and keeps an absolute post-index cursor for resumable backfill. Incremental scans always start at the latest posts and apply Harken's stored time boundary.

PTT post timestamps are interpreted as Asia/Taipei time and normalized to UTC. The normalized mention text contains the post body and comment text; score is the net push-minus-boo count when comments are available.

## Limitations

- Board access and search coverage depend on the PTT account's permissions and network access.
- Each scan reads full post details, so keep the board list focused and avoid aggressive polling.
- The built-in Harken lexicon is English-oriented; Chinese sentiment and theme analysis are a separate follow-up task. Ingestion does not imply accurate Chinese sentiment classification.
