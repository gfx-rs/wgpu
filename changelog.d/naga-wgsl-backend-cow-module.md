+++
category = "added"
area = "naga"
+++

The WGSL backend's `Writer::write` and `write_string` take the module as a `Cow<'_, Module>`, like the other backends, and run IR passes on it before writing. `Writer::new` and `write_string` take a new `naga::back::wgsl::Options` instead of `WriterFlags`.
