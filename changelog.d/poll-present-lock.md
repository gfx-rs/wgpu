+++
category = "performance"
area = "general"
+++

Presents and surface configuration can block in the driver for several milliseconds. `Device::poll` on other threads usually no longer waits for them, but it still can while another thread submits.
