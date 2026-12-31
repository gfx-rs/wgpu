+++
category = "added"
area = "naga"
+++

Rewrote `naga-cli`: migrated to `clap`, added `--config`/`--config-json` for full option coverage, `--print-config-schema`, `--format json` (versioned structured diagnostics + reflection from `naga::reflect`, with `--print-output-schema`), and external tool hooks (`--spirv-val`, `--spirv-opt`, `--dxc`). The `.spirv` output extension now writes SPIR-V. Also added `--color`, `--json-out`, tool path overrides (`--dxc-path` etc.), `--metallib`, SPIR-V assembly input and output (`.spvasm`), optional statically linked DXC and SPIRV-Tools (`static-tools` feature), tool hooks with stdout output, and flags for previously unexposed backend options. Language versions are now checked at parse time: `--profile` is now `--glsl-version` and `--shader-model` is now `--hlsl-shader-model` (old names still work).
