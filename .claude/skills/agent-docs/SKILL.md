---
name: agent-docs
description: Look up and cite the specs and API docs that wgpu depends on - WebGPU, WGSL, Vulkan (with VUIDs), SPIR-V, D3D12, D3D11, DXGI, HLSL, DXC, DXIL, Metal, MSL, OpenGL, GLSL, EGL, WebGL, Web IDL and the HTML canvas - and read the source of spirv-val, the WebGPU CTS, Firefox's use of wgpu, and Dawn and Tint. Use it to check what a spec, a validation rule, a limit, a format or a driver API requires, before you rely on it or state it, or to see what a test expects or how a browser handles a case.
allowed-tools: "Bash(uv run -q --project agent-docs agent-docs:*)"
---

The docs are plain text files in `agent-docs/docs/`, one directory for each doc. Each checkout has its
own. `agent-docs/docs/INDEX.md` says what each doc has and how to search it: read it first.

`webgpu-cts`, `spirv-val`, `firefox-webgpu` and `dawn` are source code, not specs: do not cite them for
what a spec requires. `dawn` is another implementation: do not copy its code into wgpu.

## Get the docs

Run this from the root of the repository if `INDEX.md` or a doc is missing, or if the `Checked` date
of a doc that you need is more than a month old. It needs [uv](https://docs.astral.sh/uv/) and the
network.

```sh
uv run -q --project agent-docs agent-docs                         # all docs: 2 minutes, 150 MB
uv run -q --project agent-docs agent-docs webgpu-spec wgsl-spec   # only these: seconds
```

Give the run of all docs a timeout of 10 minutes. It fetches only what changed, and a doc that fails
keeps its old files. The names of all docs are in `agent-docs/src/agent_docs/docs.toml`.

## Search

Use your usual tools for files, and name the directory: git ignores it, so a search of the whole
repository skips it. Some files are large (`vulkan-spec` has 16 MB), so search first, and then read
the lines around a match.

```sh
rg -n 'VUID-vkCmdDraw-None-08606' agent-docs/docs/vulkan-vuids
rg -in '^#.*buffer' agent-docs/docs/webgpu-spec      # an outline
rg -n 'newBufferWithLength' agent-docs/docs/metal-docs
```

A line has at most 300 characters, so a paragraph can go on in the next lines: search for a short
phrase.

## Cite

When a doc supports what you say, give the user a link to the original. The link is the URL of the
line `Source: <URL>`, plus the place:

| In the text                                   | Add to the URL           |
| --------------------------------------------- | ------------------------ |
| A `Source:` URL that ends in `#L`             | The line number, no slug |
| A VUID in `vulkan-vuids`                      | `#<VUID>`                |
| `[page 12]`, the start of a PDF page          | `#page=12`               |
| `{#slug}`, at the end of a line or on its own | `#slug`                  |

- `rg -n '^Source: ' <file>` finds the source: the first line of a converted file, the last line of
  other files. A file of `metal-docs` has one for each member of a type: use the last one above.
- Use the slug on the line, or the last one above it. If a heading with no slug or a `Source:` line
  comes between, or the slug names another subject, give the URL alone and name the heading.
- The links of `firefox-webgpu` go to the `main` branch, where a line can move: also name the function.
- `metal-api` has no source: name the header, or cite the page of `metal-docs`.

For example, `createBuffer(descriptor)  {#dom-gpudevice-createbuffer}` in `webgpu-spec` is
<https://gpuweb.github.io/gpuweb/index.html#dom-gpudevice-createbuffer>.
