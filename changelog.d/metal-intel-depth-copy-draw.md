+++
category = "bug-fixes"
area = "metal"
+++

On Intel GPUs, fix depth tests and shaders not seeing depth that `copy_texture_to_texture`, `copy_buffer_to_texture` or `write_texture` wrote to a mip level or array layer other than the first.
