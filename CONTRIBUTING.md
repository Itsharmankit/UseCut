# Contributing to UseCut

Thanks for helping. UseCut is free and open source under the [MIT licence](LICENSE), and changes of any size are
welcome: a typo, a bug fix, a new caption style or a new AI provider.

## Before you start

- **Small fixes**: just open a pull request.
- **Bigger changes** (a new feature, a change to how clips are picked, anything that touches sign-in or limits):
  open an issue first and describe what you have in mind, so nobody spends a weekend on something that will not fit.
- **Security problems**: please do not open a public issue. See [SECURITY.md](SECURITY.md).

## Getting it running

You need Python 3.10 or newer and `ffmpeg`.

```bash
git clone https://github.com/Itsharmankit/UseCut.git ~/usecut
```

```bash
cd ~/usecut
```

```bash
pip install -r requirements.txt
```

```bash
python -m studio.server
```

Then open http://127.0.0.1:8765. No AI key is needed to try it: clips are then picked by loudness.

To try a risky change without touching your own clips, give it a throwaway data folder and another port:

```bash
USECUT_DATA=/tmp/usecut-try USECUT_PORT=8766 python -m studio.server
```

[AGENTS.md](AGENTS.md) is a one-page map of where everything is in the code. Read it before your first change.

## Tests

```bash
python tests/run.py
```

It starts a throwaway copy of UseCut on a spare port with an empty data folder, runs every test against it, then
deletes it. No keys are needed and your real data is never touched. Run it before and after any change to
`studio/`, and add a test for a bug you fix when you can. The same tests run on every pull request.

## House rules

These keep UseCut safe and easy to read. The full list is in [AGENTS.md](AGENTS.md#rules-worth-knowing).

- **Who is asking** always comes from the session (`ctx.uid()`), never from the request body.
- **Anything that changes what a user sees calls `ctx.bump()`**, or the page will not notice.
- **Text from videos is untrusted.** It goes into prompts through `brain._safe` and out through `brain._text`.
- **Both ways of running must keep working**: sign-in off (one built-in owner) and sign-in on (`USECUT_ACCOUNTS=1`).
- **No secrets in the code.** Never commit a key, a password, a real email address or a path on your own computer.
  Settings come from environment variables; `.env.example` lists them all.
- **Pages** are plain HTML, CSS and JavaScript with no build step. Keep the existing colours, no shadows, and hover
  states that only change colour.
- **Plain language.** Comments, messages and docs are read by people who do not program. Say what something does
  in everyday words.

## Adding an AI provider

Add a row to `PROVIDERS` in `studio/ai.py`. If the service speaks the OpenAI chat format, that is all. Otherwise
add one function that returns `(parsed JSON, tokens in, tokens out)`, and add the provider to `.env.example`.

## Pull requests

- Keep each pull request to one change, and say in a sentence or two what it does and why.
- Make sure `python tests/run.py` passes.
- Add screenshots for changes people will see.
- By sending a pull request you agree that your work is released under the project's [MIT licence](LICENSE).

## Being kind

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
