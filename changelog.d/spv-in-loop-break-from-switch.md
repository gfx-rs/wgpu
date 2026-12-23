+++
category = "bug-fixes"
area = "naga"
+++

Fix the SPIR-V front end translating a branch from inside an `OpSwitch` construct to an enclosing loop's merge block as a switch-only `break`, propagating the loop exit across enclosing switches instead.
