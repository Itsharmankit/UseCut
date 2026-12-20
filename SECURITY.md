# Security

## Reporting a problem

If you find a security problem in UseCut, please **do not open a public issue**. Report it privately instead:

1. Go to the repository's **Security** tab.
2. Choose **Report a vulnerability**.
3. Describe what you found, how to reproduce it, and what someone could do with it.

You will get an answer as soon as possible. Once a fix is out, you will be credited in the advisory if you like.

## What counts

Things like:

- one person reaching another person's videos, clips, keys or settings;
- getting around sign-in, admin checks or limits;
- making the server fetch or open something it should not;
- text inside a video or a stream making the AI, the server or the page do something it should not;
- a key or password ending up somewhere it can be read.

Running UseCut with sign-in off on a machine the internet can reach is not a bug in UseCut: turn accounts on
(`USECUT_ACCOUNTS=1`) for any server other people can reach. See [DEPLOY.md](DEPLOY.md).

## Supported versions

Only the latest version on the `main` branch gets fixes. UseCut tells you in the dashboard when a newer version
is out.
