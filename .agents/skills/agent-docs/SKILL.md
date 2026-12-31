---
name: agent-docs
description: Look up and cite the specs and API docs that wgpu depends on - WebGPU, WGSL, Vulkan (with VUIDs), SPIR-V, D3D12, D3D11, DXGI, HLSL, DXC, DXIL, Metal, MSL, OpenGL, GLSL, EGL, WebGL, Web IDL and the HTML canvas - and read the source of spirv-val, the WebGPU CTS, Firefox's use of wgpu, and Dawn and Tint. Use it to check what a spec, a validation rule, a limit, a format or a driver API requires, before you rely on it or state it, or to see what a test expects or how a browser handles a case.
allowed-tools: "Bash(uv run -q --project agent-docs agent-docs:*)"
---

Don't answer spec questions from memory. This tool gives you the real text as plain files, so you can
search it and link to the original.

## Get a doc

Run this from the root of the repository. If `uv` isn't installed, stop and tell the user.

```sh
uv run -q --project agent-docs agent-docs                         # what's there?
uv run -q --project agent-docs agent-docs webgpu-spec wgsl-spec   # get these
```

The second command downloads what's missing, and updates what it hasn't checked in the last 7 days. Then
it prints the path of each doc, with tips on how to search it. Read the tips. If there's nothing to
update it's instant, so just run it whenever you need a path.

- Get only the docs you need. Most take seconds, but `metal` and `metal-docs` take about a minute and
  `gl` about two, so give those a timeout of 5 minutes.
- All worktrees share one copy, and any number of agents can run this at once. If another run is already
  getting your doc, yours waits for it.
- If an update fails, you get a warning and the old copy. `Checked` is the last time a check worked.

`webgpu-cts`, `spirv-val`, `firefox-webgpu` and `dawn` are source code: tests, a validator and two
browsers. Don't cite them for what a spec requires, and don't copy code from `dawn` into wgpu.

## Search it

Use the path that the command printed. Git ignores it, so a search of the whole repo won't find it.

```sh
rg -n 'VUID-vkCmdDraw-None-08606' <path of vulkan-vuids>
rg -in '^#.*buffer' <path of webgpu-spec>   # an outline, for docs that were HTML or Markdown
```

Some files are huge, so search first and read around the match. Lines wrap at 480 characters, so search
for short phrases, and add `-A 3` to see the rest of a long rule.

## Cite it

Link to the original when a doc backs you up. Take the URL from the `Source: <URL>` line, and add the
place:

| What you see                                  | Add to the URL                          |
| --------------------------------------------- | --------------------------------------- |
| A `Source:` URL that ends in `#L`             | The line number, no slug                |
| A VUID in `vulkan-vuids` or `vulkan-spec`     | `#<VUID>`                               |
| `[page 12]`, the last one above your line     | `#page=12`, not the printed page number |
| `{#slug}`, at the end of a line or on its own | `#slug`                                 |

So `createBuffer(descriptor)  {#dom-gpudevice-createbuffer}` in `webgpu-spec` becomes
<https://gpuweb.github.io/gpuweb/index.html#dom-gpudevice-createbuffer>.

- `rg -n '^Source: ' <file>` finds the source. It's the first line of a converted file and the last line
  of any other. Files in `metal-docs` have one for each member, so use the last one above your line.
- Use the slug on your line, or the closest one above it that's about your text. That's often the slug of
  the heading. If the heading has no slug, or a `Source:` line comes in between, link the plain URL and
  name the heading.
- If a source file's URL has no `#L`, its line numbers here are off. Link the plain URL and name the
  section or symbol.
- If the tips for a doc say how to cite it, do that.
- `firefox-webgpu` links go to `main`, where lines move, so name the function too.
- `metal-api` and `metal-stdlib` have no URL. Name the header. For `metal-api`, you can also cite the
  page in `metal-docs`.
