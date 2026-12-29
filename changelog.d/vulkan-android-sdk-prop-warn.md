+++
category = "changes"
area = "vulkan"
+++

On Android, `wgpu-hal`'s Vulkan backend now logs a warning instead of an error when the `ro.build.version.sdk` system property is unavailable and `android_sdk_version` falls back to `0`.
