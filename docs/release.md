# Listener release checks

[Русская версия](release_RUS.md) · [Install or upgrade](../INSTALL.md)

## Release contents

- Check `git status --short` and `git diff --cached --check`. Review
  `git diff --cached --stat`. Keep model weights, audio, CLI logs, private
  viewer links, local tokens, personal test reports, runtime files in `state/`
  except `.gitkeep`, and backups outside the commit.
- Compare [config/config.json](../config/config.json) with both language
  versions of the README, installation guide and references. Check the
  provider, assistant names, pause settings and Python profiles.
- Compare the release with its preceding tag. For upgrades from Whisper,
  document the GigaAM snapshot, OpenClaw compatibility for older configurations
  and explicit provider selection for new installations.

## Automated checks

From the root of a clean checkout with a Python 3.12 CPU environment, run
these checks without starting microphone capture.

```bash
.venv/bin/python -m utils.doctor --system
.venv/bin/python -m pip install -r requirements.txt -r requirements-test.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

[GitHub Actions](../.github/workflows/tests.yml) checks pull requests and
pushes to `main` in Ubuntu 24.04 and 26.04 containers. Both use the CPU
profile without `faster-whisper`, `ctranslate2` or `openai-whisper`. For CUDA
or VoxCPM2 changes, repeat the checks in the matching separate
[environment](../INSTALL.md#2-python-312-and-runtime-profiles).
Record which checks exercised real audio output and which used test doubles.

## Checks on a host with a microphone

1. Prepare the models and run `.venv/bin/python -m utils.gigaam_model --check`
   and `.venv/bin/python -m utils.doctor`. Verify both exit successfully.
2. With Listener stopped, run the [local pause test](audio.md#testing-pauses).
   Confirm a short pause stays within one phrase and no segments are dropped.
   Close the test before starting the main process.
3. Exercise the selected route. With `local`, verify that no assistant request
   is sent. With `codex`, use [two related questions](codex.md#first-conversation)
   with non-sensitive test text. Verify the answer, playback and browser
   updates. Say “Кодекс, стоп” to interrupt a reply and check the next turn.
4. Check status from a second terminal. Confirm readiness in `ready --json`
   and the presence of `codex_input` for the `codex` provider.

   ```bash
   .venv/bin/python utils/listenerctl.py health
   .venv/bin/python utils/listenerctl.py ready --json
   .venv/bin/python utils/listenerctl.py status
   .venv/bin/python utils/listenerctl.py speaker status
   ```

5. Restart Listener, start a new Codex conversation and check that the
   previous one remains accessible. Restore the original mode and playback.
6. Where available, verify the [service](service.md), [WAV rendering](neural-tts.md)
   and [OpenClaw](openclaw.md) with a live gateway. Record untested integrations.
   Gateway unit tests run without an OpenClaw installation.

## Publishing

Check the validated commit and agreed version in
[speaker/__init__.py](../speaker/__init__.py). Inspect existing tags with
`git tag --sort=-v:refname`. Once the release is approved, set `TAG` to a new
tag name and `COMMIT` to the full hash of the validated commit.
Publish only the selected tag.

```bash
git tag -a "${TAG:?}" "${COMMIT:?}" -m "Listener $TAG" &&
  git push origin "refs/tags/$TAG"
```
