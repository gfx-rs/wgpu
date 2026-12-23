+++
category = "performance"
area = "metal"
+++

Render and compute passes that need no preparatory GPU work now share the encoder's current `MTLCommandBuffer` instead of each getting one of its own, which cost about 2.3 MiB of driver memory per pass until the submission completed and limited an encoder to 4096 passes. Passes that load a texture discarded earlier in the same encoder, use indirect multi-draws, use indirect draws with indirect validation enabled, or execute render bundles still get their own.
