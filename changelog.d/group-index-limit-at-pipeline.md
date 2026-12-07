+++
category = "bug-fixes"
area = "validation"
+++

`Device::create_shader_module` no longer rejects a `@group` index at or above `max_bind_groups`. As the WebGPU spec requires, the limit is checked when a pipeline is created; that error now names the limit. `CreateShaderModuleError::InvalidGroupIndex` is removed.
