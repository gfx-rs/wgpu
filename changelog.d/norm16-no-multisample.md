+++
category = "bug-fixes"
area = "general"
+++

`TextureFormat::guaranteed_format_features` no longer reports multisample support for 16-bit normalized formats, which can't be render attachments.
