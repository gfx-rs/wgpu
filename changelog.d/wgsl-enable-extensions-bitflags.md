+++
category = "changes"
area = "naga"
+++

WGSL enable-extensions are now a single `bitflags` set, `naga::front::wgsl::EnableExtensions`, which replaces `EnableExtension`, `ImplementedEnableExtension`, and `UnimplementedEnableExtension`.
