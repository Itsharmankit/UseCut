"""A clip's words for posting: its title, description and hashtags, and the post text for each platform.

The AI writes them from what is said in the clip ("Write with AI"), and the person can change any of it. Whatever is
saved here is what gets posted (see posting._smart_text)."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import brain, creators, ctx, jobs

PLATFORMS = ("youtube", "instagram", "tiktok", "x")
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]+")       # keeps line breaks: captions may have several lines


def spoken(job, clip) -> str:
    """The words said in the clip, as plain text."""
    words = clip.get("fixed_words")
    if not words:
        try:
            allw = json.loads((Path(job["dir"]) / "words.json").read_text(encoding="utf-8"))
            allw = allw.get("words", allw) if isinstance(allw, dict) else allw
            words = [w for w in allw if clip["start"] - 0.5 <= w.get("s", -1) <= clip["end"] + 0.5]
        except (OSError, ValueError, TypeError):
            words = []
    return " ".join(str(w.get("w", "")) for w in words if isinstance(w, dict))[:3000]


def _tags(v) -> list:
    if isinstance(v, str):
        v = re.split(r"[\s,]+", v)
    out = []
    for t in v if isinstance(v, list) else []:
        t = re.sub(r"[^\w]", "", str(t).lstrip("#"))[:40]
        if t and t.lower() not in (x.lower() for x in out):
            out.append(t)
    return out[:15]


def _txt(v, n) -> str:
    return _CTRL.sub(" ", str(v or "")).strip()[:n]


def write(job, clip) -> dict:
    """Ask the AI for the description and every platform's post text, all at once. Raises when the AI is not set up
    or every answer failed."""
    c = creators.get(job.get("creator")) if job.get("creator") else None
    who, said = (c or {}).get("name", ""), spoken(job, clip)
    targets = ("general",) + PLATFORMS
    with ThreadPoolExecutor(max_workers=2) as pool:      # gently: free AI keys allow only a few requests a minute
        futs = {p: pool.submit(ctx.bind(brain.post_text), clip, p, who, said) for p in targets}
    got, last = {}, None
    for p, f in futs.items():
        try:
            got[p] = f.result()
        except Exception as e:  # noqa: BLE001
            last = e
    if not got:
        raise RuntimeError(str(last) if last else "The AI did not answer.")
    if "general" in got:
        g = got.pop("general")
        clip.update(title=g["title"], description=g["caption"], hashtags=g["hashtags"])
    clip["post_text"] = {**(clip.get("post_text") or {}), **got}
    clip["text_by"] = "ai"
    jobs.save(job)
    return clip


def save(job, clip, body: dict) -> dict:
    """The person's own edits."""
    if "title" in body:
        clip["title"] = _txt(body["title"], 100)
    if "description" in body:
        clip["description"] = _txt(body["description"], 2000)
    if "hashtags" in body:
        clip["hashtags"] = _tags(body["hashtags"])
    pt = body.get("post_text")
    if isinstance(pt, dict):
        made = dict(clip.get("post_text") or {})
        for p in PLATFORMS:
            v = pt.get(p)
            if isinstance(v, dict):
                got = {"title": _txt(v.get("title"), 280), "caption": _txt(v.get("caption"), 2200), "hashtags": _tags(v.get("hashtags"))}
                if got["title"] or got["caption"]:
                    made[p] = got
                else:
                    # Left empty: that platform uses the title and description above, as the page says.
                    # (Saving it empty used to post a blank title.)
                    made.pop(p, None)
        clip["post_text"] = made
    clip["text_by"] = "you"
    jobs.save(job)
    return clip
