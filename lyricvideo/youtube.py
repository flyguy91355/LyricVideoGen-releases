"""Raw YouTube Data API v3 calls -- upload, comment listing, replying. Every
function takes an already-built API client as its first argument (same
"inject the client, fake it in tests" pattern imagery.py already uses for
anthropic_client/http_client), so nothing here ever makes a real network
call in tests. See docs/superpowers/specs/2026-09-10-youtube-upload-design.md."""

from __future__ import annotations

import http.client
import random
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# upload_video's own retry of a dropped/5xx resumable upload (issue #7 review, F082). Server errors worth another try;
# anything 4xx (quota, uploadLimitExceeded, invalidTitle...) is final and propagates at once.
_RETRYABLE_UPLOAD_STATUSES = frozenset({500, 502, 503, 504})
_UPLOAD_MAX_RETRIES = 8
_UPLOAD_MAX_BACKOFF_SECONDS = 64


@dataclass(frozen=True)
class Comment:
    comment_id: str
    video_id: str
    author: str
    text: str
    published_at: str
    author_channel_id: str = ""     # the commenter's channel ("" when YouTube omits it); the scan skips the channel's own
    parent_id: str = ""             # a REPLY's thread (top-level comment) id -- where a reply to it must be posted; "" = top-level
    context: str = ""               # a reply's conversation so far, for drafting an answer


def _publish_at_string(when: datetime) -> str:
    """YouTube's publishAt must be UTC ISO 8601. `when` may be naive (assumed
    already local) or timezone-aware; either way this converts to a real UTC
    instant before formatting, so the scheduled time is correct regardless
    of the machine's configured timezone."""
    aware = when if when.tzinfo is not None else when.astimezone()
    return aware.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.0Z")


def _is_retryable_upload_error(exc: BaseException) -> bool:
    """A failure a resumable upload can recover from by asking again on the SAME request: a 5xx, or the connection
    dropping/timing out (httplib2's 60 s socket timeout, Wi-Fi blip, TLS reset). Never a 4xx -- a quota stop, an
    uploadLimitExceeded or a bad title must propagate at once so the callers' quota handling still sees it -- and never
    a local file problem (the mp4 missing or unreadable)."""
    from googleapiclient.errors import HttpError

    if isinstance(exc, HttpError):
        return exc.status_code in _RETRYABLE_UPLOAD_STATUSES
    try:
        import httplib2
    except ImportError:  # pragma: no cover -- always installed with google-api-python-client
        httplib2 = None
    if httplib2 is not None and isinstance(exc, httplib2.HttpLib2Error):
        return True
    if isinstance(exc, (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError)):
        return False
    return isinstance(exc, (OSError, http.client.HTTPException))


def upload_video(
    youtube_client,
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    privacy: str,
    publish_at: datetime | None,
    category_id: str,
    made_for_kids: bool,
    *,
    synthetic_media: bool = False,
    max_retries: int = _UPLOAD_MAX_RETRIES,
    sleep=time.sleep,
) -> str:
    """Uploads the video and returns its new id. A dropped connection or a 5xx is retried on the SAME resumable
    request (issue #7 review, F082): googleapiclient then asks YouTube how much it already has (`bytes */N`) and
    either resumes from there or, when YouTube had already stored the whole file and only the reply was lost, returns
    the finished video -- instead of giving up, leaving an orphaned private-scheduled copy on the channel, and letting
    the next retry upload a duplicate. Gives up (re-raises the last error) after `max_retries` failed attempts, with
    exponential backoff between them; `sleep` is injectable so tests never really wait."""
    from googleapiclient.http import MediaFileUpload

    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": made_for_kids}
    if publish_at is not None:
        status["publishAt"] = _publish_at_string(publish_at)
    if synthetic_media:
        status["containsSyntheticMedia"] = True   # AI-generated music must be disclosed (ai_generated.py)
    body = {
        "snippet": {"title": title, "description": description, "tags": tags, "categoryId": category_id},
        "status": status,
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube_client.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    failures = 0
    while response is None:
        try:
            _status, response = request.next_chunk()
        except Exception as exc:
            if not _is_retryable_upload_error(exc) or failures >= max_retries:
                raise
            failures += 1
            delay = min(2 ** failures, _UPLOAD_MAX_BACKOFF_SECONDS) + random.random()
            print(
                f"WARNING: YouTube upload of {Path(video_path).name} interrupted ({type(exc).__name__}: {exc}); "
                f"asking YouTube where it got to in {delay:.0f}s (retry {failures} of {max_retries}).",
                file=sys.stderr,
            )
            sleep(delay)
    return response["id"]


def create_playlist(youtube_client, title: str, description: str) -> str:
    body = {"snippet": {"title": title, "description": description}, "status": {"privacyStatus": "public"}}
    response = youtube_client.playlists().insert(part="snippet,status", body=body).execute()
    return response["id"]


def find_own_playlist_by_title(youtube_client, title: str) -> str | None:
    """The id of one of the connected channel's OWN playlists whose title is exactly `title`, or None -- lets
    youtube_playlists.get_or_create_playlist() re-find a playlist that already exists when the local id cache is
    missing or was lost, instead of creating a second public copy of it (issue #7 review, F143/F144). Pages through
    playlists().list(mine=True) 50 at a time (1 quota unit per page, versus 50 for creating one)."""
    page_token = None
    while True:
        response = youtube_client.playlists().list(
            part="snippet", mine=True, maxResults=50, pageToken=page_token,
        ).execute()
        for item in response.get("items", []):
            if item.get("snippet", {}).get("title") == title:
                return item["id"]
        page_token = response.get("nextPageToken")
        if not page_token:
            return None


def list_own_playlists(youtube_client) -> list[dict]:
    """[{"id", "title", "count"}] for every one of the connected channel's own playlists (1 quota unit per 50)."""
    found, page_token = [], None
    while True:
        response = youtube_client.playlists().list(
            part="snippet,contentDetails", mine=True, maxResults=50, pageToken=page_token,
        ).execute()
        for item in response.get("items", []):
            found.append({"id": item["id"], "title": item.get("snippet", {}).get("title", ""),
                          "count": int(item.get("contentDetails", {}).get("itemCount", 0))})
        page_token = response.get("nextPageToken")
        if not page_token:
            return found


def delete_playlist(youtube_client, playlist_id: str) -> bool:
    """Deletes one of the channel's own playlists (50 quota units); the videos in it are untouched. False when it was
    already gone."""
    from googleapiclient.errors import HttpError

    try:
        youtube_client.playlists().delete(id=playlist_id).execute()
    except HttpError as e:
        if e.status_code == 404:
            return False
        raise
    return True


def get_playlist_description(youtube_client, playlist_id: str) -> str | None:
    """The playlist's current public description, or None when the playlist no longer exists."""
    response = youtube_client.playlists().list(part="snippet", id=playlist_id).execute()
    items = response.get("items", [])
    return items[0].get("snippet", {}).get("description", "") if items else None


def update_playlist_description(youtube_client, playlist_id: str, title: str, description: str) -> None:
    """Replaces a playlist's public description. playlists.update(part='snippet') replaces the whole snippet and
    requires snippet.title, so the title is sent too (unchanged). Changes public channel content -- only ever run on
    the owner's explicit request (scripts/backfill_channel_organization.py --fix-playlist-descriptions)."""
    body = {"id": playlist_id, "snippet": {"title": title, "description": description}}
    youtube_client.playlists().update(part="snippet", body=body).execute()


def find_playlist_by_id(youtube_client, playlist_id: str) -> bool:
    """Whether playlist_id is still real on the channel -- a locally cached
    id can go stale if the owner deletes the playlist directly in Studio,
    same self-heal role as video_exists() below."""
    response = youtube_client.playlists().list(part="id", id=playlist_id).execute()
    return bool(response.get("items"))


def is_video_in_playlist(youtube_client, playlist_id: str, video_id: str) -> bool:
    response = youtube_client.playlistItems().list(
        part="id", playlistId=playlist_id, videoId=video_id,
    ).execute()
    return bool(response.get("items"))


def add_video_to_playlist(youtube_client, playlist_id: str, video_id: str) -> None:
    """No-op if already a member, so a backfill re-run never duplicates an entry."""
    if is_video_in_playlist(youtube_client, playlist_id, video_id):
        return
    body = {"snippet": {"playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": video_id}}}
    youtube_client.playlistItems().insert(part="snippet", body=body).execute()


def remove_video_from_playlist(youtube_client, playlist_id: str, video_id: str) -> bool:
    """Removes video_id from playlist_id if present. Returns whether anything was actually removed (False if
    it wasn't a member to begin with) so a cleanup script can report real counts rather than assuming every
    attempt did something -- owner, 2026-09-23: cleaning up songs added to EASY CHORD under the old, wider
    is_easy_key rule before F/B were walked back to hard.

    A video deleted directly on YouTube makes this same list() call 404 as videoNotFound instead of 200ing
    with an empty items list (real incident, 2026-09-23, running the cleanup script live) -- a gone video is
    obviously not a member of anything either, so that's treated the same as "not a member," not an error."""
    from googleapiclient.errors import HttpError

    try:
        response = youtube_client.playlistItems().list(part="id", playlistId=playlist_id, videoId=video_id).execute()
    except HttpError as e:
        if e.status_code == 404:
            return False
        raise
    items = response.get("items", [])
    if not items:
        return False
    youtube_client.playlistItems().delete(id=items[0]["id"]).execute()
    return True


def _all_uploaded_video_ids(youtube_client) -> list[str]:
    """Every video id ever uploaded to the connected channel, oldest first,
    via its own uploads playlist (the standard way to enumerate a channel's
    full upload history) -- paginated 50 at a time, same page size the
    Data API caps list calls at."""
    channel = youtube_client.channels().list(part="contentDetails", mine=True).execute()
    uploads_playlist_id = channel["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    video_ids: list[str] = []
    page_token = None
    while True:
        response = youtube_client.playlistItems().list(
            part="contentDetails", playlistId=uploads_playlist_id, maxResults=50, pageToken=page_token,
        ).execute()
        video_ids.extend(item["contentDetails"]["videoId"] for item in response["items"])
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    return video_ids


def publish_moment(youtube_client, video_id: str) -> datetime | None:
    """When one video goes, or went, public, in local time. None when YouTube does not say."""
    try:
        items = youtube_client.videos().list(part="snippet,status", id=video_id).execute()["items"]
        when = items[0]["status"].get("publishAt") or items[0]["snippet"].get("publishedAt")
        return datetime.fromisoformat(when.replace("Z", "+00:00")).astimezone()
    except Exception as e:
        print(f"WARNING: could not read when {video_id} is published: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def reserved_publish_datetimes(youtube_client, known_video_ids: Iterable[str] = ()) -> list[datetime]:
    """Every LOCAL publish moment already claimed anywhere on this channel,
    down to the minute -- a still-scheduled private video's own publishAt,
    or an already-public video's real publishedAt, converted from
    YouTube's UTC into this machine's local time -- across every video
    ever uploaded. This is the real ground truth for placing the NEXT
    scheduled upload (see youtube_schedule.compute_next_publish_slot's
    gap-filling search), used instead of a local running counter that
    silently drifts the moment anything changes the channel out-of-band:
    the owner manually publishing an already-scheduled video early,
    editing a schedule directly in Studio, or even this app's own Apply
    Update touching local state. Real incident, 2026-09-13: a stale local
    counter -- inflated once by a since-reverted mid-batch settings change
    -- kept compounding that same 14-day gap onto every future upload
    instead of resuming a normal cadence, and had no way to notice several
    already-scheduled videos had since been published early by hand,
    which is exactly the kind of gap this function lets the scheduler
    fill back in with a new upload rather than just pushing further into
    the future. Minute-level (not just date-level, since 2026-09-17's
    multiple-times-a-day scheduling) so two configured times on the same
    day are tracked as distinct slots. One entry PER VIDEO, sorted (issue #7
    review, F023): a set collapsed several videos sharing one publish moment
    into a single claim, so a day holding a pile-up never looked full and
    kept attracting more. Returns an empty list for a channel with zero
    uploads.

    `known_video_ids` (this app's own youtube_state.json records) are read
    too: the uploads playlist is not a complete list (2026-11-01: it gave 238
    entries, 17 of them repeats, and left out 17 real videos -- 5 still
    scheduled), and every slot a missed video held looked free, so for a week
    each 9:00/16:00 slot published two videos. Ids are read once each."""
    claimed: list[datetime] = []
    video_ids = list(dict.fromkeys([*_all_uploaded_video_ids(youtube_client), *known_video_ids]))
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i:i + 50]
        response = youtube_client.videos().list(part="snippet,status", id=",".join(batch)).execute()
        for item in response["items"]:
            when = item["status"].get("publishAt") or item["snippet"].get("publishedAt")
            if not when:
                continue
            parsed = datetime.fromisoformat(when.replace("Z", "+00:00"))
            claimed.append(parsed.astimezone())
    return sorted(claimed)


def get_video_snippet(youtube_client, video_id: str) -> dict | None:
    """The video's current real snippet (title/description/tags/categoryId),
    straight from the API -- videos.update REPLACES the whole snippet part,
    so any edit must start from this, never a guessed/partial body. Returns
    None if the video no longer exists (deleted directly on YouTube)."""
    response = youtube_client.videos().list(part="snippet", id=video_id).execute()
    items = response.get("items", [])
    return items[0]["snippet"] if items else None


def update_video_description(youtube_client, video_id: str, description: str) -> None:
    """Changes ONLY the description, preserving every other snippet field
    (title, tags, categoryId, etc.) exactly as it is on YouTube right now --
    videos.update(part='snippet') replaces the ENTIRE snippet, the same real
    gotcha this project already hit with channels.update's brandingSettings.
    A no-op if the video no longer exists."""
    snippet = get_video_snippet(youtube_client, video_id)
    if snippet is None:
        return
    snippet["description"] = description
    youtube_client.videos().update(part="snippet", body={"id": video_id, "snippet": snippet}).execute()


def set_thumbnail(youtube_client, video_id: str, image_path: Path) -> None:
    """Sets the video's custom thumbnail (thumbnails.set, 50 quota units; needs a verified channel -- this one is). JPEG or
    PNG; raises on any API error, like every call here -- callers decide whether that matters."""
    from googleapiclient.http import MediaFileUpload

    mime = "image/png" if str(image_path).lower().endswith(".png") else "image/jpeg"
    media = MediaFileUpload(str(image_path), mimetype=mime)
    youtube_client.thumbnails().set(videoId=video_id, media_body=media).execute()


def is_quota_exceeded_error(exc: Exception) -> bool:
    """Whether exc is YouTube's daily API quota being exhausted (a 429
    RATE_LIMIT_EXCEEDED) -- distinct from any other HttpError, so callers
    can back off specifically for this one instead of treating every
    upload failure the same way. Real incident, 2026-09-17: creating
    playlists and adding videos both cost real quota, and organizing many
    songs at once (or, going forward, uploading several times a day) can
    exhaust the channel's daily cap. Also true for videos.insert's own
    HTTP 400 `uploadLimitExceeded` ("The user has exceeded the number of
    videos they may upload") -- a different status and a per-channel upload
    ceiling rather than API quota, but the right response is identical:
    stop and back off. Real incident, 2026-09-19: it went unrecognized, so
    no cooldown was ever recorded and every song in a Batch retried into it."""
    from googleapiclient.errors import HttpError

    if not isinstance(exc, HttpError):
        return False
    if exc.status_code == 429:
        return True
    details = [d for d in (exc.error_details or []) if isinstance(d, dict)]
    if exc.status_code == 403:
        # The daily quota running out is HTTP 403 reason quotaExceeded (YouTube's documented error; real incident,
        # 2026-09-26, when even plain reads were refused). Any OTHER 403 (comments disabled, forbidden...) is not a quota stop.
        return any(d.get("reason") == "quotaExceeded" for d in details)
    return exc.status_code == 400 and any(d.get("reason") == "uploadLimitExceeded" for d in details)


def video_exists(youtube_client, video_id: str) -> bool:
    """Whether video_id is still a real, live video on YouTube -- a locally
    saved video_id (youtube_state.json) can go stale if the owner deletes
    the video from YouTube Studio directly, and nothing else in this app
    would ever notice."""
    response = youtube_client.videos().list(part="id", id=video_id).execute()
    return bool(response.get("items"))


def is_video_public(youtube_client, video_id: str) -> bool:
    """Whether video_id is currently a real, fully public video -- a
    still-scheduled video (private with a future publishAt) or any other
    non-public status never accepts comment reads: YouTube returns a
    commentsDisabled HttpError for it, which is normal/expected, not a
    real failure. Callers should skip checking comments on anything this
    returns False for, rather than make (and then catch) that call.
    Returns False, not raises, for a deleted/nonexistent video too."""
    response = youtube_client.videos().list(part="status", id=video_id).execute()
    items = response.get("items", [])
    return bool(items) and items[0]["status"].get("privacyStatus") == "public"


def _author_channel_id(snippet: dict) -> str:
    channel = snippet.get("authorChannelId")
    return str(channel.get("value") or "") if isinstance(channel, dict) else ""


def _comment_from(item: dict, video_id: str, parent_id: str = "", context: str = "") -> Comment:
    snippet = item["snippet"]
    return Comment(
        comment_id=item["id"], video_id=video_id, author=snippet.get("authorDisplayName", ""),
        text=snippet.get("textDisplay", ""), published_at=snippet.get("publishedAt", ""),
        author_channel_id=_author_channel_id(snippet), parent_id=parent_id, context=context,
    )


def list_new_comments(
    youtube_client, video_id: str, seen_comment_ids: set[str], own_channel_id: str = "",
) -> list[Comment]:
    """The video's unseen comments: every new top-level comment, and -- given the channel's own id -- every new REPLY in a
    thread where the channel has already replied, posted after that reply (owner, 2026-10-16: "it doesnt see that someone
    commented from your response"). A reply carries its thread's top-level id (`parent_id`: YouTube only lets a reply go
    to the top-level comment) and the conversation so far (`context`). A thread whose replies YouTube did not all include
    costs one comments.list call (1 quota unit)."""
    response = youtube_client.commentThreads().list(
        part="snippet,replies", videoId=video_id, textFormat="plainText", maxResults=100,
    ).execute()
    comments: list[Comment] = []
    for item in response.get("items", []):
        top_level = item["snippet"]["topLevelComment"]
        thread_id = top_level["id"]
        if thread_id not in seen_comment_ids:
            comments.append(_comment_from(top_level, video_id))
        try:
            total = int(item["snippet"].get("totalReplyCount", 0) or 0)
        except (TypeError, ValueError):
            total = 0
        if not own_channel_id or total == 0:
            continue
        replies = (item.get("replies") or {}).get("comments") or []
        if len(replies) < total:
            replies = youtube_client.comments().list(
                part="snippet", parentId=thread_id, textFormat="plainText", maxResults=100,
            ).execute().get("items", [])
        last_own = None
        for reply in sorted(replies, key=lambda r: r["snippet"].get("publishedAt", "")):
            snippet = reply["snippet"]
            if _author_channel_id(snippet) == own_channel_id:
                last_own = snippet.get("textDisplay", "")
                continue
            if last_own is None or reply["id"] in seen_comment_ids:
                continue                      # not an answer to the channel, or already handled
            context = (f'Their original comment: "{top_level["snippet"].get("textDisplay", "")}"\n'
                       f'Your reply: "{last_own}"')
            comments.append(_comment_from(reply, video_id, parent_id=thread_id, context=context))
    return comments


def post_reply(youtube_client, comment_id: str, text: str) -> str:
    """Posts `text` as a reply under `comment_id` (a top-level comment); returns the new reply's own id ("" if YouTube
    gave none) -- kept so the reply can be edited later."""
    response = youtube_client.comments().insert(
        part="snippet", body={"snippet": {"parentId": comment_id, "textOriginal": text}},
    ).execute()
    return str((response or {}).get("id", "")) if isinstance(response, dict) else ""


def update_comment(youtube_client, comment_id: str, text: str) -> None:
    """Replaces the text of one of the channel's OWN comments or replies (comments.update, 50 quota units)."""
    youtube_client.comments().update(
        part="snippet", body={"id": comment_id, "snippet": {"textOriginal": text}},
    ).execute()


def post_top_level_comment(youtube_client, video_id: str, text: str) -> str:
    """A fresh standalone comment posted AS the channel, not a reply --
    commentThreads().insert, distinct from post_reply's comments().insert
    which can only reply to an existing comment. channelId is a required
    field (confirmed against the current API reference), so this resolves
    the connected channel's own id first -- channels().list(...) matches
    the resource-then-method pattern every other call in this file already
    uses (get_video_snippet, reserved_publish_datetimes), not a kwargs-taking
    channels(...) call."""
    channel_response = youtube_client.channels().list(part="id", mine=True).execute()
    channel_id = channel_response["items"][0]["id"]
    body = {
        "snippet": {
            "channelId": channel_id, "videoId": video_id,
            "topLevelComment": {"snippet": {"textOriginal": text}},
        }
    }
    response = youtube_client.commentThreads().insert(part="snippet", body=body).execute()
    return response["id"]
