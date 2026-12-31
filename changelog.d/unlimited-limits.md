+++
category = "changes"
area = "general"
+++

`Limits::unlimited()`, which the noop backend uses by default, no longer exceeds the fixed maximums of `wgpu-core`: 32768 for each texture dimension, 8 bind groups, 16 vertex buffers, 24 of both together, 8 color attachments, and 256 bytes of immediates. The noop backend is not available if `NoopBackendOptions::limits` exceeds one of these maximums. Adapters no longer report texture dimensions over 32768.
