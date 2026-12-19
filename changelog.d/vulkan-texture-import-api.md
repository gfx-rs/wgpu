+++
category = "changes"
area = "vulkan"
+++

Texture import APIs (i.e. `texture_from_dmabuf_fd`) have changed.

- A new function `texture_from_dmabuf_fds` supports importing multi-planar textures, including when the planes are in multiple DMA-bufs (as an image with disjoint storage).
- Imports now return a `vulkan::ImportTextureError` with specific error information, instead of always reporting `DeviceError::Unexpected`. In most cases they no longer log errors to the console; the caller should do so if desired.
- Imports perform additional validation of the image format against device support beyond what `texture_from_dmabuf_fd` did previously.
- Imports now require Vulkan 1.1. Previously, `texture_from_dmabuf_fd` did not, although it also did not handle extensions properly for an import on 1.0.
- `vulkan::TextureMemory::Dedicated` is replaced by `DeviceMemory`, which holds a `Vec<vk::DeviceMemory>`.
