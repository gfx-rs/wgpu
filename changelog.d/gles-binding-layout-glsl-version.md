+++
category = "bug-fixes"
area = "gles"
+++

On a GL context whose GLSL version is below 4.20 but which advertises `GL_ARB_compute_shader` (such as Mesa softpipe), every texture sampled from unit 0 and every uniform block used binding 0: naga wrote no `binding=` qualifiers for that GLSL version, and the post-link remap was skipped. The remap now runs whenever the GLSL version can't express the bindings.
