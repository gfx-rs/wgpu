+++
category = "bug-fixes"
area = "general"
+++

`TextureFormat::guaranteed_format_features` no longer includes `TEXTURE_BINDING` for `R64Uint`, which Metal and some Vulkan drivers can't sample. Use `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` to sample it where supported.
