+++
category = "bug-fixes"
area = "general"
+++

Textures imported with `Device::create_texture_from_hal` can now be lazily cleared. Before, using an uninitialized import, or one made uninitialized by `StoreOp::Discard`, failed submission and lost the device.
