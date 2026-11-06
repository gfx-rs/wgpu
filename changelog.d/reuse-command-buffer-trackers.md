+++
category = "performance"
area = "general"
+++

Reuse the resource trackers of completed command buffers and of finished compute and ray tracing passes, so a new command encoder or pass no longer allocates them again.
