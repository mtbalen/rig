# rig

A small coding agent for local models, in the spirit of [Pi](https://github.com/earendil-works/pi). One file, one
dependency (prompt_toolkit), four tools: read, bash, edit, write. It talks to any OpenAI-compatible
`/v1/chat/completions` server that streams and supports tool calls.

    rig                          # interactive, in the current directory
    rig "fix the failing test"   # interactive, with a first message
    git diff | rig -p "review"   # answer once; -q for the answer only, --json for events
    rig --save                   # keep this conversation on disk (off by default)
    rig -c                       # continue the latest saved session here; -r lists, -r 2 opens
    rig -m gemma --think low     # pick a model by part of its name
    rig --url http://other-host:8081/v1    # another server (key in RIG_API_KEY)

`/help` lists commands and keys.

It is new and experimental. It has been run live with llama-server and briefly with mlx_lm.server; Ollama and LM Studio
support follows their documentation and is only tested against a fake server. It was developed on macOS.

Needs [uv](https://docs.astral.sh/uv/), which fetches Python and prompt_toolkit by itself:

    ln -s "$PWD/rig.py" ~/.local/bin/rig

## Approval is not a sandbox

In the default `guard` mode rig asks before commands that look dangerous (sudo, recursive or forced deletes, disk
writes, git push / reset --hard / restore / clean, piping downloads to a shell, recursive chmod/chown, kill, shutdown,
stopping model servers) and before write or edit outside the working directory. **This is pattern matching on the
command text. It catches accidents, not determined or unusual commands**: a Python one-liner or a script can do
anything you can, and bash may write anywhere. Use a container or a separate account if that matters.
`--ask` asks before every command and change, `--yolo` never asks, and `-p` refuses whatever would have asked.

## Servers

Without `--url`, rig tries ports 8080, 1234 and 11434 on this machine, skips embedding models and prefers a model that
is already loaded. What it can learn differs:

| Server | Context length | Vision |
|---|---|---|
| llama-server | `/props`, for the running slot | `/props` |
| mlx_lm.server | not reported; taken from the model's config.json on this Mac | not supported by the server |
| Ollama | `/api/ps`, after loading the model | `/api/show` |
| LM Studio | `/api/v1/models`, loaded instances | same |
| TabbyAPI | `/v1/model`, for the loaded model | same |
| Basalt | `/v1/models` and `/props` | same |
| anything else | assumes 32768; set `context` in config.json | assumed absent |

Ollama may load a model with a small context and cut prompts silently; rig warns below 16K. Set
`OLLAMA_CONTEXT_LENGTH` before starting it. mlx_lm.server lists every downloaded model, not the loaded one, so rig uses
the one it was started with.

Thinking levels depend on the model's template. Gemma 4 turns thinking on and off but ignores the effort. Muse Glimmer
follows the effort but cannot be turned off, so `off` also sends effort `low`.

## Customising

In `~/.config/rig/` (or `$RIG_CONFIG`):

- `config.json`: any of `ports`, `url`, `model`, `context`, `max_tokens`, `think`, `approval`, `show_thinking`,
  `save`, `read_timeout`, `guard_extra` (regexes that also make guard ask)
- `AGENTS.md`: instructions for every project. `AGENTS.md` or `CLAUDE.md` in the working directory and its parents are
  read too. `SYSTEM.md` replaces the built-in system prompt.
- `prompts/name.md` becomes `/name`, with `$1`, `$2` and `$ARGUMENTS`
- `skills/name/SKILL.md` with `name` and `description` front matter; the model reads it when relevant, `/name` forces
  it (`/skill:name` if a command or prompt has the same name)
- `extensions/*.py`, loaded only from here and never from a project:

```python
def setup(rig):
    rig.tool("today", "Current date", {}, lambda: __import__("datetime").date.today().isoformat())
    rig.command("hello", lambda args: f"hello {args}", "say hello")
    rig.on("tool_call", lambda e: {"block": "not here"} if "secret" in str(e["args"]) else None)
    # tool_result: return a string to replace the result; turn_end: called when the model stops
```

A project can add `.rig/prompts` and `.rig/skills`.

Conversations are not saved unless you start rig with `--save` or set `"save": true` in `config.json`. The history of
typed messages follows the same setting. Reopening a saved session with `-c`, `-r` or `/resume` goes on adding to it;
`--no-session` prevents that for `-c` and `-r`. Bash output too long to show is still written to a temporary log.

Saved sessions are append-only JSONL trees in `~/.local/share/rig/sessions/` (or `$RIG_DATA`), readable only by you.
`/fork` and `/tree` move around the conversation; they do not revert files.

## Tests

`./test_rig.py`, or name classes to run some of them: `./test_rig.py Guard Edit`. No model is needed.

## Licence

MIT, see [LICENSE](LICENSE).
