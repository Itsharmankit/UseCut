"""Auto-clipping new uploads from a creator's own channels.

A creator with "Clip new uploads" on is looked at every few hours (their own choice, 1 to 24):
- YouTube: the newest videos on their channel (the same public page anyone can open; Shorts are left out, they are
  already short).
- Instagram: the newest reels on an Instagram account connected in Connected apps, read through Instagram's official
  API with that account's own sign-in.

Anything new becomes a video in UseCut and is clipped like a pasted link, with the creator's settings, and, when the
creator has auto-post on, posted at the creator's posting times. The first look only notes what is already there, so
turning this on never clips a whole back catalogue."""
import json
import shutil
import threading
import time

import httpx

from . import accounts, auth, config, creators, ctx, jobs, media

LOOK_EVERY = 300          # how often the loop wakes up to see whose turn it is
KEEP_SEEN = 300           # how many seen ids are remembered per creator
NEWEST = 5                # how many of the newest uploads are looked at each time


def _state_file(cid):
    return creators.root(cid) / "sources.json"


def _state(cid) -> dict:
    try:
        return json.loads(_state_file(cid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(cid, st):
    f = _state_file(cid)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st), encoding="utf-8")
    tmp.replace(f)


def youtube_recent(channel_url: str) -> list:
    """[(video id, link, title)] for the newest long-form videos on a YouTube channel."""
    import yt_dlp
    base = channel_url.rstrip("/")
    for tail in ("/videos", "/streams", "/shorts", "/featured", "/live"):
        if base.lower().endswith(tail):
            base = base[: -len(tail)]
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "logger": media._Quiet(), "extract_flat": "in_playlist",
                           "playlistend": NEWEST, "skip_download": True, "socket_timeout": 20}) as y:
        info = y.extract_info(base + "/videos", download=False)
    out = []
    for e in (info or {}).get("entries") or []:
        vid = e.get("id")
        if vid and len(vid) == 11:
            out.append((vid, f"https://www.youtube.com/watch?v={vid}", e.get("title") or ""))
    return out


def _start_link(c, url, title):
    job = jobs.create({"type": "url", "url": url, "name": title or url}, {}, creator=c["id"])
    return job


def _start_file(c, media_url, name):
    """Instagram hands over a temporary file address: fetch it into the video's own folder, then clip it."""
    updir = config.TMP_DIR / "uploads"
    updir.mkdir(parents=True, exist_ok=True)
    tmp = updir / f"ig-{int(time.time() * 1000)}.mp4"
    with httpx.stream("GET", media_url, timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1024 * 1024):
                f.write(chunk)
    try:
        job = jobs.create({"type": "file", "path": str(tmp), "name": name}, {}, enqueue=False, creator=c["id"])
        dest = jobs.job_dir(job["id"]) / "source.mp4"
        shutil.move(str(tmp), dest)
    finally:
        tmp.unlink(missing_ok=True)
    job["source"]["path"] = str(dest)
    jobs.enqueue(job)
    return job


def check(c, force=False) -> int:
    """Look at one creator's channels now. Returns how many new uploads were sent for clipping."""
    st = _state(c["id"])
    if not force and time.time() - st.get("checked", 0) < c.get("upload_every_h", 3) * 3600 - 60:
        return 0
    seen = set(st.get("seen", []))
    first = not st.get("checked")
    found = []           # (key, starter)
    problems = []
    yt = (c.get("channels") or {}).get("youtube")
    if yt:
        try:
            for vid, url, title in youtube_recent(yt):
                found.append((f"yt:{vid}", lambda u=url, t=title: _start_link(c, u, t), title))
        except Exception as e:  # noqa: BLE001
            problems.append(f"YouTube: {str(e)[-120:]}")
    acc = accounts.get(c.get("ig_source")) if c.get("ig_source") else None
    if acc and acc.get("platform") == "instagram":
        try:
            for mid, murl, _link, _when, caption in accounts.instagram_recent_videos(acc, NEWEST):
                name = (caption.splitlines() or [""])[0][:80] or f"Instagram reel {mid}"
                found.append((f"ig:{mid}", lambda u=murl, n=name: _start_file(c, u, n), name))
        except Exception as e:  # noqa: BLE001
            problems.append(f"Instagram: {str(e)[-120:]}")
    started = 0
    for key, start, title in found:
        if key in seen:
            continue
        seen.add(key)
        if first:
            continue           # the first look only notes what is already there
        try:
            start()
            started += 1
            creators.log(c["id"], f"New upload found, clipping it: {title[:80]}")
        except Exception as e:  # noqa: BLE001
            creators.log(c["id"], f"Couldn't start clipping a new upload ({title[:60]}): {str(e)[-120:]}")
    for p in problems:
        creators.log(c["id"], f"Checking for new uploads failed. {p}")
    if first and found:
        creators.log(c["id"], f"Watching for new uploads. {len(found)} existing ones were noted and will not be clipped.")
    _save_state(c["id"], {"checked": time.time(), "seen": list(seen)[-KEEP_SEEN:]})
    ctx.bump()
    return started


def check_now(cid):
    """'Check now' in the creator's setup, on a thread."""
    uid = ctx.uid()

    def run():
        with ctx.as_user(uid):
            c = creators.get(cid)
            if c:
                check(c, force=True)
    threading.Thread(target=run, daemon=True).start()


def _loop():
    time.sleep(45)
    while True:
        for uid in auth.user_ids():
            with ctx.as_user(uid):
                try:
                    todo = [c for c in creators.all_creators() if c.get("auto_uploads")]
                except Exception:  # noqa: BLE001
                    continue
                for c in todo:
                    try:
                        check(c)
                    except Exception as e:  # noqa: BLE001
                        creators.log(c["id"], f"Checking for new uploads failed: {str(e)[-150:]}")
        time.sleep(LOOK_EVERY)


def start():
    threading.Thread(target=_loop, daemon=True, name="sources").start()
