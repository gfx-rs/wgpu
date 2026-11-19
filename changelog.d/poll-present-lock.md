+++
category = "performance"
area = "general"
+++

`Device::poll` no longer waits for presents or surface configuration in progress on other threads, which could take several milliseconds due to the driver blocking.
