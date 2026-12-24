+++
category = "performance"
area = "general"
+++

`Surface::configure` no longer unconfigures the surface first when the device and alpha mode stay the same, so backends can reuse the swapchain when resizing.
