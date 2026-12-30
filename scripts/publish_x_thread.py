"""Publish a thread exported by the 📱 X / Twitter Thread Studio tab.

    python scripts/publish_x_thread.py BAL_at_CIN_thread.zip                       # dry run (default): posts nothing
    python scripts/publish_x_thread.py BAL_at_CIN_thread.zip --video sim.mp4 --publish

    python scripts/publish_x_thread.py props_infographics.zip --publish            # up to 4 prop images in one post

The package is the exported .zip, or a folder / ``thread.json`` with its PNG next to it. The video is
``--video`` or, if omitted, ``{away}_at_{home}_sim.mp4`` / ``.webm`` (the replay's download name) next to
the package. ``--no-video`` publishes without one.

Credentials (only read with ``--publish``) come from the environment or ``.env``: ``X_API_KEY``,
``X_API_SECRET``, ``X_ACCESS_TOKEN``, ``X_ACCESS_TOKEN_SECRET``; the app needs read *and write* access.
Needs ``pip install tweepy``: it signs the requests and creates the posts; media goes through X's v2
chunked upload (``/2/media/upload/initialize`` ...), because tweepy's own ``media_upload`` still calls the
older v1.1 endpoint.

All media is uploaded before the first post. Every published id is saved to ``<package>.posted.json``, so
if X fails half-way, running the same command again continues the thread instead of duplicating it.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.social_studio import CARD_FILE, MAX_CHARS, PACKAGE_VERSION, THREAD_FILE, tweet_length  # noqa: E402

ENV_KEYS = ("X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_TOKEN_SECRET")
UPLOAD_URL = "https://api.x.com/2/media/upload"
CHUNK = 4 * 1024 * 1024                     # X accepts up to 8 MB per segment
VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm"}
MAX_IMAGES = 4                              # per post, and never mixed with a video
MAX_IMAGE_BYTES = 5 * 1024 * 1024
WARN_VIDEO_BYTES = 512 * 1024 * 1024        # X's documented limit for accounts without Premium
PROCESSING_TIMEOUT = 1800.0


class PublishError(RuntimeError):
    """Anything that must stop the run with a readable message."""


@dataclass
class Media:
    kind: str                               # box_score | video | prop
    name: str
    data: bytes | None = None               # small files (PNG) are held in memory
    path: Path | None = None                # videos are streamed from disk

    @property
    def size(self) -> int:
        return len(self.data) if self.data is not None else self.path.stat().st_size  # type: ignore[union-attr]

    @property
    def mime(self) -> str:
        return VIDEO_TYPES.get(Path(self.name).suffix.lower()) or mimetypes.guess_type(self.name)[0] or "image/png"

    def chunks(self, size: int = CHUNK):
        if self.data is not None:
            for i in range(0, len(self.data), size):
                yield self.data[i:i + size]
            return
        with open(self.path, "rb") as fh:  # type: ignore[arg-type]
            while block := fh.read(size):
                yield block


class XClient(Protocol):
    def upload(self, media: Media) -> str: ...
    def post(self, text: str, media_ids: list[str] | None, reply_to: str | None) -> str: ...


# ---------------------------------------------------------------------------------- package
def load_package(path: Path) -> tuple[dict[str, Any], bytes | None]:
    """(thread, PNG bytes or None) of an exported .zip, a folder or a thread .json."""
    path = Path(path)
    if not path.exists():
        raise PublishError(f"Package not found: {path}")
    try:
        if path.is_file() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                pkg = json.loads(z.read(THREAD_FILE).decode("utf-8"))
                png = z.read(CARD_FILE) if CARD_FILE in z.namelist() else None
        else:
            js = path / THREAD_FILE if path.is_dir() else path
            pkg = json.loads(js.read_text(encoding="utf-8"))
            card = js.with_name(CARD_FILE)
            png = card.read_bytes() if card.exists() else None
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise PublishError(f"Not a valid thread package: {path} ({exc})") from exc
    if not isinstance(pkg, dict) or pkg.get("version") != PACKAGE_VERSION:
        raise PublishError(f"Unsupported package version (expected {PACKAGE_VERSION})")
    return pkg, png


def load_images(path: Path, pkg: dict[str, Any]) -> dict[str, bytes]:
    """The prop infographics listed in ``media.props`` (file name -> PNG); a missing one is left out."""
    names = [Path(str(n)).name for n in (pkg.get("media") or {}).get("props") or []]
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            return {n: z.read(n) for n in names if n in z.namelist()}
    folder = path if path.is_dir() else path.parent
    return {n: (folder / n).read_bytes() for n in names if (folder / n).is_file()}


def _media_list(media: "Media | list[Media] | None") -> "list[Media]":
    return [] if media is None else media if isinstance(media, list) else [media]


def find_video(pkg: dict[str, Any], package_path: Path, video: Path | None) -> Path | None:
    if video is not None:
        if not video.is_file():
            raise PublishError(f"Video not found: {video}")
        if video.suffix.lower() not in VIDEO_TYPES:
            raise PublishError(f"Video must be {' or '.join(VIDEO_TYPES)}: {video.name}")
        return video
    folder = package_path if package_path.is_dir() else package_path.parent
    for name in (pkg.get("media") or {}).get("video") or []:
        p = folder / Path(str(name)).name
        if p.is_file() and p.suffix.lower() in VIDEO_TYPES:
            return p
    return None


def build_plan(pkg: dict[str, Any], png: bytes | None, video: Path | None, allow_no_video: bool = False,
               images: dict[str, bytes] | None = None) -> tuple[list[tuple[str, Media | list[Media] | None]], list[str]]:
    """([(text, media)], problems). ``media`` is a list for a post of prop infographics. Any problem blocks ``--publish``."""
    tweets = pkg.get("tweets") or []
    problems = [] if tweets else ["the package has no posts"]
    plan: list[tuple[str, Media | list[Media] | None]] = []
    for i, t in enumerate(tweets, 1):
        text, kind = str(t.get("text") or "").strip(), t.get("media")
        n, media = tweet_length(text), None
        if not text:
            problems.append(f"post {i} is empty")
        if n > MAX_CHARS:
            problems.append(f"post {i} has {n} characters (max {MAX_CHARS})")
        if kind == "box_score":
            if png is None:
                problems.append(f"post {i} needs {CARD_FILE}, missing from the package")
            elif len(png) > MAX_IMAGE_BYTES:
                problems.append(f"{CARD_FILE} is over X's 5 MB image limit")
            else:
                media = Media("box_score", CARD_FILE, data=png)
        elif kind == "video":
            if video is not None and video.stat().st_size > 0:
                media = Media("video", video.name, path=video)
            elif not allow_no_video:
                problems.append(f"post {i} needs the video: pass --video FILE (or --no-video to publish without it)")
        elif kind == "props":
            names = [Path(str(x)).name for x in (pkg.get("media") or {}).get("props") or []]
            if not 1 <= len(names) <= MAX_IMAGES:
                problems.append(f"post {i} needs 1 to {MAX_IMAGES} images, the package lists {len(names)}")
            for name in names:
                blob = (images or {}).get(name)
                if blob is None:
                    problems.append(f"post {i} needs {name}, missing from the package")
                elif len(blob) > MAX_IMAGE_BYTES:
                    problems.append(f"{name} is over X's 5 MB image limit")
            media = [Media("prop", x, data=images[x]) for x in names if x in (images or {})]
        elif kind:
            problems.append(f"post {i} has an unknown media type: {kind}")
        plan.append((text, media))
    return plan, problems


# ---------------------------------------------------------------------------------- X
def read_credentials() -> dict[str, str]:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    creds = {k: os.environ.get(k, "").strip() for k in ENV_KEYS}
    missing = [k for k, v in creds.items() if not v]
    if missing:
        raise PublishError(f"Missing in .env: {', '.join(missing)}")
    return creds


class TweepyX:
    """OAuth 1.0a user context: tweepy signs and posts, media uses the v2 chunked endpoints."""

    def __init__(self, creds: dict[str, str], sleep: Callable[[float], None] = time.sleep):
        try:
            import requests
            import tweepy
        except ImportError as exc:
            raise PublishError("tweepy is not installed: pip install tweepy") from exc
        keys = [creds[k] for k in ENV_KEYS]
        self.sleep, self.errors = sleep, (tweepy.TweepyException, requests.RequestException)
        self.client = tweepy.Client(consumer_key=keys[0], consumer_secret=keys[1], access_token=keys[2],
                                    access_token_secret=keys[3])
        self.http = requests.Session()
        self.http.auth = tweepy.OAuth1UserHandler(*keys).apply_auth()

    def _call(self, method: str, url: str, **kw: Any) -> dict[str, Any]:
        try:
            r = self.http.request(method, url, timeout=120, **kw)
        except self.errors as exc:
            raise PublishError(f"X media upload failed: {type(exc).__name__}") from exc
        if not r.ok:
            raise PublishError(f"X media upload failed: HTTP {r.status_code} {r.text[:300]}")
        return (r.json() if r.content else {}).get("data") or {}

    def upload(self, media: Media) -> str:
        start = self._call("POST", f"{UPLOAD_URL}/initialize", json={
            "media_type": media.mime, "total_bytes": media.size,
            "media_category": "tweet_video" if media.kind == "video" else "tweet_image"})
        mid = str(start.get("id") or "")
        if not mid:
            raise PublishError("X returned no media id")
        for i, block in enumerate(media.chunks()):
            self._call("POST", f"{UPLOAD_URL}/{mid}/append", data={"segment_index": str(i)},
                       files={"media": (media.name, block, "application/octet-stream")})
        info = self._call("POST", f"{UPLOAD_URL}/{mid}/finalize").get("processing_info")
        waited = 0.0
        while info and info.get("state") not in ("succeeded", None):
            if info["state"] == "failed":
                raise PublishError(f"X could not process {media.name}: {info.get('error')}")
            if waited >= PROCESSING_TIMEOUT:
                raise PublishError(f"X is still processing {media.name} after {waited:.0f} s")
            wait = float(max(1, info.get("check_after_secs") or 5))
            self.sleep(wait)
            waited += wait
            info = self._call("GET", UPLOAD_URL, params={"command": "STATUS", "media_id": mid}).get("processing_info")
        return mid

    def post(self, text: str, media_ids: list[str] | None, reply_to: str | None) -> str:
        try:
            r = self.client.create_tweet(text=text, media_ids=media_ids, in_reply_to_tweet_id=reply_to)
        except self.errors as exc:
            raise PublishError(f"X rejected the post: {exc}") from exc
        return str(r.data["id"])


# ---------------------------------------------------------------------------------- publish
def state_path(package_path: Path) -> Path:
    return package_path.with_name(package_path.name + ".posted.json")


def publish(plan: Sequence[tuple[str, Media | list[Media] | None]], client: XClient, state: Path,
            log: Callable[[str], None] = print) -> list[str]:
    """Upload the media still needed, then post the chain. Resumes from ``state`` after a failure."""
    texts = [t for t, _ in plan]
    done: list[str] = []
    if state.exists():
        saved = json.loads(state.read_text(encoding="utf-8"))
        done = [str(x) for x in saved["ids"]]
        if saved["texts"][:len(done)] != texts[:len(done)]:
            raise PublishError(f"{state.name} belongs to a thread with other texts; delete it to start a new one")
        if len(done) >= len(plan):
            raise PublishError(f"This package was already published: https://x.com/i/status/{done[0]} (see {state.name})")
        log(f"Resuming: {len(done)} of {len(plan)} posts already published")
    media_ids: dict[int, list[str]] = {}
    for i, (_, attached) in enumerate(plan):
        for media in _media_list(attached) if i >= len(done) else []:
            log(f"Uploading {media.name} ({media.size / 1e6:.1f} MB)")
            media_ids.setdefault(i, []).append(client.upload(media))
    for i in range(len(done), len(plan)):
        done.append(client.post(texts[i], media_ids.get(i), done[-1] if done else None))
        state.write_text(json.dumps({"ids": done, "texts": texts[:len(done)]}, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Post {i + 1}/{len(plan)} published")
    return done


def describe(plan: Sequence[tuple[str, Media | list[Media] | None]]) -> str:
    parts = []
    for i, (text, media) in enumerate(plan, 1):
        extra = "".join(f"  + {m.name} ({m.size / 1e6:.1f} MB)" for m in _media_list(media))
        parts.append(f"--- {i}/{len(plan)} [{tweet_length(text)}/{MAX_CHARS}]{extra}\n{text}")
    return "\n\n".join(parts)


def main(argv: Sequence[str] | None = None, client_factory: Callable[[], XClient] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("package", type=Path, help="Exported .zip, folder or thread.json")
    p.add_argument("--video", type=Path, help="Replay video (.mp4 / .webm) for post 1")
    p.add_argument("--no-video", action="store_true", help="Publish post 1 without a video")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Show what would be posted (default)")
    mode.add_argument("--publish", action="store_true", help="Really post the thread on X")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):          # emoji on a Windows cp1252 console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        pkg, png = load_package(args.package)
        video = None if args.no_video else find_video(pkg, args.package, args.video)
        plan, problems = build_plan(pkg, png, video, allow_no_video=args.no_video, images=load_images(args.package, pkg))
        print(describe(plan))
        if video is not None and video.stat().st_size > WARN_VIDEO_BYTES:
            print(f"\nWarning: {video.name} is over 512 MB; X may require a Premium account for it.")
        for x in problems:
            print(f"\nProblem: {x}", file=sys.stderr)
        if not args.publish:
            print("\nDry run: nothing was posted. Add --publish to post it.")
            return 1 if problems else 0
        if problems:
            return 1
        client = client_factory() if client_factory else TweepyX(read_credentials())
        ids = publish(plan, client, state_path(args.package))
    except PublishError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"\nThread published: https://x.com/i/status/{ids[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
