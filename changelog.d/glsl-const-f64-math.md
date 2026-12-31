+++
category = "bug-fixes"
area = "naga"
+++

The GLSL front end no longer fails with "Cannot apply math function to type" when a math function is called with constant `double` arguments. The call is now emitted as a run-time expression.
