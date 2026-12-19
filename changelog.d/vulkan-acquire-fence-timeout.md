+++
category = "bug-fixes"
area = "vulkan"
pr = 11000
author = "mayocream"
+++

On Windows, a surface acquire whose fence wait times out now returns `CurrentSurfaceTexture::Timeout` and keeps the acquired image for the next acquire, instead of losing the device with "Unexpected error variant".
