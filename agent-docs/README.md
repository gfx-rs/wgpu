# agent-docs

Fetches the specs and API docs that wgpu depends on, and writes them as text files for agents to
`docs/` in this folder, which git ignores. It keeps what a text has to say and where it is in the
original, so that an agent can search it and cite it with a link.

```sh
uv run agent-docs                         # all docs; only what changed the next time
uv run agent-docs webgpu-spec wgsl-spec   # only these
```

`src/agent_docs/docs.toml` lists the docs. The skill `.agents/skills/agent-docs` tells an agent how to
use the files.

Each user fetches the docs from their original sites. Do not publish the files: the licenses of some
docs do not permit it.

## Development

```sh
uv run pytest
uv run ruff check
uv run ruff format
```

The tests use no network.
