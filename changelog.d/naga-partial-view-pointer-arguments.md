+++
category = "bug-fixes"
area = "naga"
+++

Reject function calls that pass a pointer to a struct member or array element during Naga validation, as WGSL requires without `unrestricted_pointer_parameters`, instead of letting them reach and panic in the SPIR-V backend. The MSL, HLSL, GLSL and WGSL backends keep accepting these partial memory views through the new `naga::valid::Capabilities::UNRESTRICTED_POINTER_PARAMETERS`, which does not cover the extension's other address spaces.
