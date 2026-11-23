"""Where the audience went wild (chat replay, most replayed) decides which moments become clips.

Runs against the code directly, with its own empty data folder and no network: the chat is written here."""
import json, os, sys, tempfile
os.environ["USECUT_DATA"] = tempfile.mkdtemp(prefix="pc-crowd-")
sys.path.insert(0, ".")
import numpy as np
from studio import brain, crowd
fails = []
def check(n, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"   got {got!r}")); ok or fails.append(n)


def chat_file(rows):
    """A chat replay file like the one YouTube gives: one action per line. rows: (second, person, text)."""
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    for t, who, text in rows:
        item = {"liveChatTextMessageRenderer": {"message": {"runs": [{"text": text}]}, "authorExternalChannelId": who}}
        f.write(json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": str(t * 1000),
                                                     "actions": [{"addChatItemAction": {"item": item}}]}}) + "\n")
    f.close()
    return f.name


SECONDS = 1800
calm = [(t, f"u{t % 7}", "nice") for t in range(0, SECONDS, 3)]             # one message every 3 seconds
burst = [(900 + i % 8, f"fan{i}", "LMAO no way") for i in range(60)]          # 60 people at 15:00
poll = [(1400 + i % 8, f"v{i}", "off") for i in range(60)]                  # 60 people answering at 23:20
strength = crowd._chat_strength(crowd._chat_per_second(chat_file(calm + burst + poll), SECONDS))

check("a burst of laughing people is a reaction", strength[900:910].max() >= 0.6, True)
check("chat answering the streamer is not", strength[1400:1410].max() < 0.6, True)
check("ordinary chat is not", strength[300:600].max(), 0.0)
small = crowd._chat_strength(crowd._chat_per_second(chat_file([(t, "a", "lol") for t in range(0, SECONDS, 9)]), SECONDS))
check("a tiny chat never looks like a crowd", small.max(), 0.0)
check("one person spamming is not a crowd",
      crowd._chat_strength(crowd._chat_per_second(chat_file(calm + [(900, "bot", "LMAO")] * 80), SECONDS))[895:915].max() < 0.6, True)

# ---- most replayed: the very start is ignored, a replayed part counts
heat = [{"start_time": t, "end_time": t + 18, "value": 1.0 if t == 0 else 0.95 if t == 1080 else 0.2} for t in range(0, SECONDS, 18)]
rep = np.clip((crowd._replayed_per_second(heat, SECONDS) - 0.5) / 0.4, 0, 1)
check("the start of a video is not a reaction", rep[:18].max(), 0.0)
check("the most replayed part is", rep[1085] >= 0.6, True)

# ---- the clips: the crowd's moment is made and scores higher, even when the AI misses it
words = [{"w": w, "s": t + i * 0.4, "e": t + i * 0.4 + 0.35} for t in range(0, SECONDS - 10, 6)
         for i, w in enumerate("so we keep going down the road here.".split())]
db = np.full(SECONDS, -30.0)
cr = np.zeros(SECONDS); cr[900:912] = 1.0
real_ai = brain.ask_ai
brain.ask_ai = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("off"))
clips, _ = brain.find_clips(words, db, SECONDS, "a stream", "someone", max_clips=3, min_len=15, max_len=45, log=lambda m: None, crowd=cr)
check("without the AI, the crowd's moment becomes a clip", any(c["start"] <= 900 <= c["end"] for c in clips), True)
top = max(clips, key=lambda c: c["score"])
check("and it has the highest viral chance", top["start"] <= 900 <= top["end"], True)

brain.ask_ai = lambda *a, **k: ([{"start": 120, "end": 160, "score": 70, "hook": "X", "title": "t", "description": "d",
                                   "hashtags": [], "reason": "r"}], "model", 10)
clips, _ = brain.find_clips(words, db, SECONDS, "a stream", "someone", max_clips=3, min_len=15, max_len=45, log=lambda m: None, crowd=cr)
check("the AI's pick is kept", any(c["start"] <= 130 <= c["end"] for c in clips), True)
check("the crowd's moment is added when the AI missed it", any(c["start"] <= 900 <= c["end"] for c in clips), True)
ai_clip = next(c for c in clips if c["start"] <= 130 <= c["end"])
check("a clip away from the crowd gets no bonus", ai_clip["score"], 70)
brain.ask_ai = real_ai

check("lines the crowd reacted to are marked for the AI",
      "(CROWD)" in brain._fmt([{"s": 900, "e": 905, "text": "hi", "loud": False, "crowd": True}]), True)
check("a video that is not on YouTube has no crowd signal", crowd.signals("https://kick.com/someone", 600), {})

print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
