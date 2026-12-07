# Changelog fragments

To help eliminate merge conflicts between PRs, each changelog entry gets its own file in this folder. Pick a unique and non-conflicting name for the file. Do not add unreleased changes to the CHANGELOG; these are going to be merged into the changelog on release.

## Add a fragment

1. Run `cargo xtask changelog new`. It prompts for the category, area, slug, and entry.
   You can also give the arguments: `cargo xtask changelog new --category added --area metal --slug vertex-format --entry "Added a vertex format."`
2. To write more than one line, edit the file or run `cargo xtask changelog edit <slug>` to open in `$EDITOR`.
3. Run `cargo xtask changelog preview <slug>` to show what the entry will look like.
4. Add the fragment to your PR. You don't need to add the PR numbers or the author unless you need to refer to multiple PRs or unrelated authors.

## Format

A fragment starts with TOML [front matter](https://gohugo.io/content-management/front-matter/) between `+++` lines. The entry follows.

| Key        | Required                | Value                                                                                                               |
| ---------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `category` | Yes                     | The top-level section of the changelog. See the list below.                                                         |
| `area`     | Yes, except for `major` | The part of wgpu that the change affects. See the list below.                                                       |
| `pr`       | No                      | A PR number, such as `123`, or an array, such as `[123, 456]`. Default: the PR that added the fragment to trunk.    |
| `author`   | No                      | A GitHub username without `@`, such as `"cwfitzgerald"`, or an array of usernames. Default: the authors of the PRs. |

Categories:

- `major`
- `added`
- `changes`
- `bug-fixes`
- `performance`
- `documentation`
- `dependency-updates`
- `deno-webgpu`
- `examples`
- `testing`

Areas:

- `general`
- `naga`
- `validation`
- `dx12`
- `vulkan`
- `metal`
- `gles`. Also use this for WebGL.
- `webgpu`
- `emscripten`
- `hal`

### Normal change

Most fragments are one line.

```markdown
+++
category = "added"
area = "metal"
+++

Added the `snorm10-10-10-2` vertex format on Metal.
```

### Major change

A `major` entry has no `area` and must start with a `####` heading. Explain how users migrate their code.

````markdown
+++
category = "major"
+++

#### `Device::create_buffer` returns a `Result`

Buffer creation now reports errors to the caller.

```diff
- let buffer = device.create_buffer(&desc);
+ let buffer = device.create_buffer(&desc)?;
```
````

### Complex change

An entry can have more than one paragraph. Set `pr` when the entry describes a different PR or more than one PR. Set `author` to credit different or more people who aren't credited by the PR itself. If you set it, it replaces the entire list.

````markdown
+++
category = "changes"
area = "general"
pr = [123, 456]
author = ["first-contributor", "second-contributor"]
+++

`Widget::frobnicate` now takes a `FrobnicateDescriptor`.

Put the old arguments in the descriptor:

```rust
widget.frobnicate(&FrobnicateDescriptor { count: 2, ..Default::default() });
```
````

Do not add a list bullet or attribution to the entry. The tool adds them.

Run `cargo xtask changelog --help` for all commands.
