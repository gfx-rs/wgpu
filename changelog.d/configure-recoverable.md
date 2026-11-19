+++
category = "bug-fixes"
area = "general"
+++

`Surface::configure` no longer raises a validation error when the backend fails to create the swapchain. `get_current_texture` returns `Outdated` or `Lost` instead, and applications recover by configuring again.
