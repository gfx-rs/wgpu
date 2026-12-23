+++
category = "performance"
area = "general"
+++

`Device::poll` with `PollType::Wait` no longer blocks presents and resource destruction on other threads while it waits.
