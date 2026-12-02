+++
category = "added"
area = "naga"
+++

Added `naga::back::wgsl::Options::unrestricted_pointer_parameters`, on by default. If turned off, the WGSL backend inlines the calls that need the `unrestricted_pointer_parameters` language extension, so the output is valid for consumers without it. `naga-cli` has the matching `--no-unrestricted-pointer-parameters` flag. `Options::passes` is the `PassOptions` the other backends have.
