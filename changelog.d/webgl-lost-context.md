+++
category = "bug-fixes"
area = "gles"
+++

Creating a WebGL2 surface from a canvas whose context is already lost now returns an error, and `enumerate_adapters` exposes no adapter for a surface whose context has since been lost. Both used to panic in glow while reading the lost context's extensions.
