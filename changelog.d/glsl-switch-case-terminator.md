+++
category = "bug-fixes"
area = "naga"
+++

The GLSL front end no longer marks a `switch` case as falling through when it ends with a `return` or `discard`, or with a block such as `case 0: { ... break; }`. Converting such shaders to WGSL failed with "fall-through switch case block".
