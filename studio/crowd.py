"""Where the audience reacted, second by second, for a finished YouTube video.

Two public signals, both read with yt-dlp:
- Chat replay: the chat of a stream that was live, with each message's time in the video. Counted as people, not
  messages (ten people typing "LMAO" is a reaction, one person typing it ten times is not), and laughs, shock and
  "clip it" count extra.
- Most replayed: the graph YouTube shows over the progress bar, where viewers watched again.

Twitch keeps the chat of a past broadcast only behind its private API, so it is not read here. Twitch chat is
still used while a stream is recorded live (see live.py).

Everything here is best effort: a video with neither signal is clipped the usual way."""
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from . import media

HYPE = re.compile(r"(?i)\b(lmao+|lol+|kekw|omegalul|lul|haha+|xd+|omg+|wtf|no way|nah+|bro+|clip (it|that)|"
                  r"w+|l+|holy|insane|crazy|wow+)\b|[\U0001F602\U0001F923\U0001F480\U0001F631\U0001F62D\U0001F525]")
# Chat answering the streamer ("on", "off", "yes", "1") or saying hello is busy but is not a reaction.
ANSWER = re.compile(r"(?i)^\s*(on+|off+|yes+|yeah|no+|ha+n|nahi|y|n|ok+|\d{1,2}|[a-d]|hi+|hello+|hey+|gm|gn|first)\s*[.!?]*\s*$")
MAX_CHAT_BYTES = 200_000_000          # a huge stream's chat; anything beyond is not read


def _chat_per_second(path: Path, seconds: int) -> np.ndarray:
    """People chatting in each second; a person laughing or shocked counts one and a half. Answers to the streamer
    and greetings are left out, and one person counts once a second however much they type."""
    people = [set() for _ in range(seconds)]
    hyped = [set() for _ in range(seconds)]
    read = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            read += len(line)
            if read > MAX_CHAT_BYTES:
                break
            try:
                row = json.loads(line)
            except ValueError:
                continue
            act = row.get("replayChatItemAction") or {}
            try:
                t = int(int(act.get("videoOffsetTimeMsec") or 0) / 1000)
            except (TypeError, ValueError):
                continue
            if not 0 <= t < seconds:
                continue
            for a in act.get("actions") or []:
                item = ((a.get("addChatItemAction") or {}).get("item") or {})
                msg = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                if not msg:
                    continue
                who = msg.get("authorExternalChannelId") or (msg.get("authorName") or {}).get("simpleText") or ""
                text = "".join(r.get("text") or (r.get("emoji") or {}).get("emojiId", "")
                               for r in (msg.get("message") or {}).get("runs") or [])
                if ANSWER.match(text):
                    continue
                people[t].add(who)
                if HYPE.search(text):
                    hyped[t].add(who)
    return np.array([len(p) + 0.5 * len(h) for p, h in zip(people, hyped)], dtype=float)


def _chat_strength(per_second: np.ndarray) -> np.ndarray:
    """0 to 1: how far chat burst above its usual pace. Counted over 10 seconds against the last 5 minutes, so a
    chat that slowly gets busier over hours does not count, and only a real burst does: at least 6 people in
    those 10 seconds and over 1.6 times the usual rate. 3.5 times the usual rate is full strength (measured on
    real streams: their biggest bursts reach 3 to 4 times their usual pace)."""
    if not len(per_second) or per_second.max() <= 0:
        return np.zeros(len(per_second))
    burst = np.convolve(per_second, np.ones(10), mode="same")           # people in the 10 seconds around
    usual = np.convolve(burst, np.ones(300) / 300, mode="same") if len(burst) >= 300 else np.full(len(burst), burst.mean())
    ratio = burst / (usual + 1.0)
    return np.where(burst >= 6, np.clip((ratio - 1.6) / 1.9, 0, 1), 0.0)


def _replayed_per_second(heatmap: list, seconds: int) -> np.ndarray:
    out = np.zeros(seconds)
    for p in heatmap or []:
        try:
            a, b, v = int(p["start_time"]), int(np.ceil(p["end_time"])), float(p["value"])
        except (KeyError, TypeError, ValueError):
            continue
        out[max(0, a):max(0, min(seconds, b))] = v
    # Nearly everyone watches the first seconds, so the start of every video looks "replayed". Not a reaction.
    out[: max(10, seconds // 33)] = 0
    return out



def signals(url: str, duration: float) -> dict:
    """{"crowd": per-second 0..1 strength of the audience reacting, "sources": what it was read from}.
    Empty when the video is not on YouTube or has neither chat replay nor a Most replayed graph."""
    seconds = int(duration) + 1
    if not media.is_youtube(url) or seconds < 30:
        return {}
    with media._youtube_guard(url), media._ydl({}) as ydl:
        info = ydl.extract_info(url, download=False)
    parts, sources = [], []
    if info.get("heatmap"):
        # YouTube scales the graph so the most replayed part is 1. Above half of that starts to count.
        parts.append(np.clip((_replayed_per_second(info["heatmap"], seconds) - 0.5) / 0.4, 0, 1))
        sources.append("most replayed")
    if "live_chat" in (info.get("subtitles") or {}):
        with tempfile.TemporaryDirectory() as tmp:
            with media._youtube_guard(url), media._ydl({"skip_download": True, "writesubtitles": True,
                                                       "subtitleslangs": ["live_chat"],
                                                       "outtmpl": str(Path(tmp) / "chat.%(ext)s")}) as ydl:
                ydl.download([url])
            got = next(Path(tmp).glob("chat*.json"), None)
            if got:
                # Chat lags the moment by a few seconds (people react after they see it): shifted back 4 seconds.
                chat = _chat_strength(_chat_per_second(got, seconds))
                parts.append(np.concatenate([chat[4:], np.zeros(4)]))
                sources.append("chat replay")
    if not parts:
        return {}
    return {"crowd": np.max(np.vstack(parts), axis=0), "sources": sources}
