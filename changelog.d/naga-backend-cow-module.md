+++
category = "added"
area = "naga"
+++

The SPIR-V, HLSL, MSL and GLSL backends' `write` functions (and `spv::write_vec`, `msl::write_string`) now take the module as a `Cow<'_, Module>`, so the `Cow` returned by `process_overrides` can be passed directly, and they can run IR passes on it before writing. If a pass changed the module, the backend compacts and revalidates it; otherwise the module and `ModuleInfo` passed in are used as is.
