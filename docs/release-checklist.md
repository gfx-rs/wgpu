This is an overview of how to run wgpu releases.

## Structure

We do a major breaking release every 12 weeks. This happens no matter the status of various in-flight projects.

We do a patch releases as needed in the weeks between major releases. Once a new major release is cut, we stop doing patch releases for the previous major release unless there is a critical bug or a compilation issue.

## People

Anyone in the @gfx-rs/wgpu team can perform these steps.

## Major Release Process

Approx 1 Week Before:

- Determine if `glow` (@groves), `rspirv` (@gfx-rs/wgpu) or any other dependant crates will need a release. If so, coordinate with their maintainers.
- Run `cargo xtask changelog preview --slugs` and fix the fragments on trunk:
  - Re-categorize miscategorized items.
  - Edit major changes so a user can easily understand what they need to do.
  - Add fragments for missing major changes.
  - Copy-edit the entries for clarity.

Day of Release:

- Update the version number in the root `Cargo.toml` to the new version, this will update all crates to the new version.
- Bump the wgpu dependency numbers in the following places:
  - `Cargo.toml`
  - `examples/standalone/*`
- Grep for the previous version to ensure various documentation links are updated.
  - For example, if the previous version was v24.0.0, grep for `v24` and `24.0`
- Ensure `glow` and `rspirv` are updated to the latest version if needed.
- Run `cargo xtask changelog release vX.Y.Z`. It needs a current local `trunk` ref and an authenticated `gh`. If your trunk ref has a different name, add `--trunk <ref>`.
- Copy-edit the new release section in `CHANGELOG.md`.
- Create a PR with all of the version changes and changelog updates.
  - Add the `changelog: released entry changed` label.
- While waiting on the PR, do a dry run of publishing.
  ```bash
    cargo publish --dry-run --workspace --all-features --exclude deno_webgpu
  ```
- Once the PR is CI clean and publish worked, (force) merge it.
- Checkout `trunk` with the merged PR.
- Publish! These commands can be pasted directly into your terminal in a single command, and they will publish everything.
  ```bash
    cargo publish --workspace --all-features --exclude deno_webgpu
  ```
- If there were any newly published crates, ensure `github:gfx-rs:wgpu` is added as an owner of that crate.
- Create a new signed tag called `vX.Y.Z` and push it to the repo.
  - For each crate being released (viz., every `publish`-able crate that is not `deno*`), create a new tag of the form `{crate_name}-vX.Y.Z`.
  - Push at most 25 tags in one push. A repository setting rejects a push that updates more.
- Create a new release on the `wgpu` repo with the changelog from this version, targeting that tag
- Create a branch with the new version `vX` and push it to the repo.
  - On this branch, remove the [!NOTE] at the top of [examples/README.md].
- Complete the release's milestone on GitHub.
- Create a new milestone for the next release, in 12 weeks time.
- Update the release checklist with any needed changes.
- Publish the link to the github release in the following places.
  - [r/rust](https://www.reddit.com/r/rust/).
    - Add an AMA comment.
  - Crosspost to [r/rust_gamedev](https://www.reddit.com/r/rust_gamedev/).
    - Add an AMA comment.
  - Include the r/rust post shortlink in the following posts as well:
  - [wgpu matrix](https://matrix.to/#/#wgpu:matrix.org)
  - [Rust Gamedev Discord](https://discord.gg/X3MYBNXUMJ) in the #crates and #wgpu channel
  - [Bevy Discord](https://discord.com/invite/bevy) in the #rendering-dev channel
  - [Graphics Programming Discord](https://discord.gg/6mgNGk7) in the #webgpu channel
  - [Rust Community Discord](https://discord.gg/rust-lang-community) in the #games-and-graphics channel

## Patch Release Process

- Enumerate all PRs that haven't been backported yet. These use the `PR: needs back-porting` label. [GH Link](https://github.com/gfx-rs/wgpu/pulls?q=sort%3Aupdated-desc+is%3Apr+label%3A%22PR%3A+needs+back-porting%22)
- Review the open PRs that target the release branch, then include the approved ones. A fragment that is not on trunk must set `prs`.
- On _your own branch_ based on the latest release branch, cherry-pick the PRs that need to be backported. Keep the original author of each commit.
- Remove the `PR: needs back-porting` label from the PRs.
- Run `cargo xtask changelog release vX.Y.Z`.
  - Copy-edit only the release section in `CHANGELOG.md`. Do not edit fragments on the release branch, because the edits cause conflicts on trunk.
  - Commit the release section and the deleted fragments in their own commit, without version changes.
- Update the version number in the root `Cargo.toml` to the new version. Do not change the versions of the workspace dependencies, so that users can roll back a single crate.
- Create a PR with all of the version changes and changelog updates into the release branch.
  - Add the `changelog: released entry changed` label.
  - If CI on the release branch fails for causes that are not related to the release, such as retired runner images, fix it in this PR.
- While waiting on the PR, do a dry run of publishing.
  ```bash
    cargo publish --dry-run --workspace --all-features --exclude deno_webgpu
  ```
- Once the PR is CI clean and publish worked, fast-forward the release branch to it manually.
- Checkout the version branch with the merged PR.
- Publish! These commands can be pasted directly into your terminal in a single command, and they will publish everything.
  ```bash
    cargo publish --workspace --all-features --exclude deno_webgpu
  ```
- Create a new release on the `wgpu` repo with the relevant changelog included, based on a new tag called `vX.Y.Z` in the release branch.
  - For each crate released, also create a tag `{crate_name}-vX.Y.Z`.
  - Push at most 25 tags in one push. A repository setting rejects a push that updates more.
- Close the PRs into the release branch that the release PR replaced.
- After publication, cherry-pick the release section commit to `trunk`. This deletes the released fragments from trunk.
  - Add the `changelog: released entry changed` label to that PR.
- Forward port any release checklist changes to `trunk`.
- Update the release checklist with any needed changes.
