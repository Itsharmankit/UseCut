"""A clip's description and post text: written by the AI from what is said, edited by hand, and what gets posted.
Runs against the code directly, with its own empty data folder; the AI is replaced, so no key or network is used."""
import os
import sys
import tempfile

os.environ["USECUT_DATA"] = tempfile.mkdtemp(prefix="uc-text-")
os.environ.update(DATABASE_URL="", USECUT_ACCOUNTS="0", USECUT_AI_PROVIDER="gemini", USECUT_AI_MODELS="test-model",
                  USECUT_AI_KEY="", USECUT_AI_KEY_FILE="", USECUT_PUBLIC_URL="http://127.0.0.1:8765", USECUT_FETCH_MODEL="0")
sys.path.insert(0, ".")
from fastapi.testclient import TestClient  # noqa: E402

from studio import auth, brain, config, ctx, db, jobs, posting, server  # noqa: E402

db.init()
fails = []
BASE = "http://127.0.0.1:8765"
ORIGIN = {"Origin": BASE}
c = TestClient(server.app, base_url=BASE, follow_redirects=False)


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {got!r}"))
    ok or fails.append(name)


c.get("/app")
uid = auth.local_user().id
with ctx.as_user(uid):
    job = jobs.create({"type": "url", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa", "name": "Test"}, {}, enqueue=False)
    job["clips"].append({"id": "clip01", "start": 10.0, "end": 30.0, "status": "done", "file": "clip01.mp4", "hook": "NO WAY",
                         "title": "Old title", "description": "", "hashtags": [], "score": 80,
                         "fixed_words": [{"w": "he", "s": 11, "e": 11.2}, {"w": "jumped", "s": 11.3, "e": 11.6}, {"w": "the", "s": 11.7, "e": 11.8},
                                         {"w": "gap", "s": 11.9, "e": 12.3}]})
    jobs.save(job)
jid = job["id"]

# ---- no AI key: it says so, nothing changes
r = c.post(f"/api/jobs/{jid}/clips/clip01/write", headers=ORIGIN)
check("without an AI key, Write with AI says to add one", (r.status_code, "AI key" in r.json().get("detail", "")), (400, True))

# ---- the AI writes the description and every platform from what is said
seen = []


def fake_ai(prompt, schema=None, purpose="", timeout=None):
    seen.append(prompt)
    which = purpose.replace("Post text for ", "")
    return {"title": f"{which} title https://spam.example", "caption": f"{which} caption", "hashtags": ["#gap", "jump jump", "gap"]}, "m", 10


brain.ask_ai = fake_ai
config.ai_ready = lambda: True
r = c.post(f"/api/jobs/{jid}/clips/clip01/write", headers=ORIGIN)
clip = next(x for x in r.json()["clips"] if x["id"] == "clip01")
check("Write with AI works", r.status_code, 200)
check("the AI is shown what is said in the clip", any("he jumped the gap" in p for p in seen))
check("the description is written", (clip["title"], clip["description"]), ("any short-video platform title", "any short-video platform caption"))
check("every platform gets its own text", sorted(clip["post_text"]), ["instagram", "tiktok", "x", "youtube"])
check("links never get into the text", "spam.example" not in str(clip))
check("hashtags are cleaned", clip["hashtags"], lambda h: "gap" in h and all(" " not in t and "#" not in t for t in h))
check("it says the AI wrote it", clip["text_by"], "ai")

# ---- edited by hand: saved, cleaned, and marked as yours
r = c.put(f"/api/jobs/{jid}/clips/clip01/text", headers=ORIGIN, json={
    "title": "My title", "description": "Line one\nLine two", "hashtags": "#one, two #one",
    "post_text": {"x": {"title": "My X line", "caption": "", "hashtags": ["#x1"]}, "nope": {"title": "ignored"}}})
clip = next(x for x in r.json()["clips"] if x["id"] == "clip01")
check("the edits are saved", (clip["title"], clip["description"], clip["hashtags"]), ("My title", "Line one\nLine two", ["one", "two"]))
check("a platform's own text can be edited", clip["post_text"]["x"], {"title": "My X line", "caption": "", "hashtags": ["x1"]})
check("unknown platforms are ignored", "nope" not in clip["post_text"])
check("it says you edited it", clip["text_by"], "you")

# ---- what is saved is what gets posted, even with automatic post text switched off
with ctx.as_user(uid):
    from studio import accounts
    accounts.save_settings({"smart_captions": False})
    j = jobs.get(jid)
    got = posting._smart_text(j, j["clips"][0], "x", {"name": ""})
check("edited text is posted even when automatic post text is off", got["title"], "My X line")

r = c.put(f"/api/jobs/{jid}/clips/nope/text", headers=ORIGIN, json={"title": "x"})
check("an unknown clip is not found", r.status_code, 404)

import shutil  # noqa: E402
db.engine.dispose()
shutil.rmtree(os.environ["USECUT_DATA"], ignore_errors=True)
print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
