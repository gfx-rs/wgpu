+++
category = "bug-fixes"
area = "gles"
pr = 11205
author = "Ericky14"
+++

Fix multisampled render passes resolving only the area inside the last scissor rect, which left the rest of the resolve target with stale contents.
