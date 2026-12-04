+++
category = "bug-fixes"
area = "metal"
+++

Metal shaders are now compiled in a math mode that keeps infinities and NaNs, instead of fast math. This can change shader performance.
