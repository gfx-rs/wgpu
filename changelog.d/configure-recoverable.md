+++
category = "bug-fixes"
area = "general"
+++

`Surface::configure` no longer raises a validation error when swapchain creation fails because the surface is outdated or lost. `get_current_texture` returns `Outdated` or `Lost` instead. Applications recover by configuring outdated surfaces again and recreating lost ones.
