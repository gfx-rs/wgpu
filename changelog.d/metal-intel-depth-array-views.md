+++
category = "bug-fixes"
area = "metal"
+++

On Intel GPUs, fix shaders reading layer 0 in place of the other layers of a depth array texture, when the view bound covers the whole texture.
