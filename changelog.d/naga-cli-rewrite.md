+++
category = "added"
area = "naga"
+++

Rewrote `naga-cli`: migrated to `clap`, added `--config`/`--config-json` for full option coverage, `--print-config-schema`, `--format json` (structured diagnostics + reflection), and external tool hooks (`--spirv-val`, `--spirv-opt`, `--dxc`). The `.spirv` output extension now writes SPIR-V.
