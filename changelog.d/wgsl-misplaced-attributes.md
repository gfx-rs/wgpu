+++
category = "bug-fixes"
area = "naga"
+++

The WGSL front end now rejects `@id` on declarations other than `override`, shader stage attributes such as `@vertex` on declarations other than functions, and `@workgroup_size` on functions that are not compute, task or mesh shader entry points. These attributes used to be ignored.
