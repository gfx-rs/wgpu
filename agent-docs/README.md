# agent-docs

Downloads the specs and API docs that wgpu depends on, and turns them into text files that agents can
search and cite. You need [uv](https://docs.astral.sh/uv/). Run these in this folder:

```sh
uv run agent-docs                         # list the docs
uv run agent-docs webgpu-spec wgsl-spec   # get these, and print where they are
uv run agent-docs --all                   # get everything: about 2 minutes and 130 MB
uv run agent-docs --refresh webgpu-spec   # check for a new version now
```

A doc that was checked in the last 7 days is used as it is. After that, it's downloaded again only if it
changed.

The docs go to `.agent-docs/docs` in your main checkout. All its worktrees share them, and you can run
the command as often and in as many places as you like: if two runs want the same doc, one downloads it
and the other waits. To start over, or to clear out docs that are no
longer in the list, delete `.agent-docs`.

To add a doc, edit `src/agent_docs/docs.toml`. If you change a doc there, or the code that converts it,
run it with `--refresh` to see the result. Agents learn how to use all this from the skill in
`.agents/skills/agent-docs`.

Please don't publish the files. Some of the licenses don't allow it, which is why everyone downloads
their own copy.

## As a library

`fetch.build(root, config.load())` updates the docs in a folder of your choice, and `fetch.stored(root)`
says what's in it. [agent-triage](https://github.com/gfx-rs/agent-triage) uses it like this.

## Development

```sh
uv run pytest
uv run ruff check
uv run ruff format
```

The tests don't use the network.
