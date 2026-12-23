+++
category = "performance"
area = "general"
+++

`Queue::submit` no longer records an empty internal command buffer before each submitted command buffer that needs no initialization or barriers.
