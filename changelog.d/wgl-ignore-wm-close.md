+++
category = "bug-fixes"
area = "gles"
+++

Ignore `WM_CLOSE` on the hidden window that holds the WGL context, so another process that closes every top-level window no longer causes a panic when the instance is used or dropped.
