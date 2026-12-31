+++
category = "added"
area = "general"
+++

Added `SurfaceTexture::as_hal`, and `wgpu_hal::metal::SurfaceTexture::drawable`, so an application can reach the backend's surface texture before presenting it, for example to install a Metal presented handler and learn when a frame reached the screen.
