+++
category = "bug-fixes"
area = "vulkan"
pr = 11227
author = "SmurfCat1234"
+++

Query descriptor indexing features on Vulkan 1.2+ devices that do not list `VK_EXT_descriptor_indexing`, such as the Android emulator, so that `TEXTURE_BINDING_ARRAY` and the other descriptor indexing features are reported there.
