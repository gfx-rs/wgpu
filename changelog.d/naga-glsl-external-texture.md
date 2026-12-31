+++
category = "changes"
area = "naga"
+++

Updated `naga::back::glsl::BindingMap` to map `ResourceBinding` to `BindTarget` (with an optional `params` UBO binding for external textures) instead of `u8`, and added `external_texture_params` to `naga::back::glsl::ReflectionInfo`.
