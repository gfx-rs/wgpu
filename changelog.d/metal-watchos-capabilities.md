+++
category = "bug-fixes"
area = "metal"
pr = 10860
author = "matthargett"
+++

Add watchOS to the Metal capability checks. watchOS 10 and later select MSL 3.1, 3.2, or 4.0 by release instead of always falling back to MSL 1.0, and query GPU family, argument buffer, read-write texture, and counter sampling support. Indirect drawing is enabled on Apple5 and later watch GPUs running watchOS 11 and later.
