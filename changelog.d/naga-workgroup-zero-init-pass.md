+++
category = "performance"
area = "naga"
+++

Workgroup memory is now zero initialized by all invocations of a workgroup instead of only the first, on every backend. Arrays are flattened and their elements are spread over the invocations, which also avoids large aggregate assignments that DXC is slow to optimize. This is done by a shared IR pass that the SPIR-V, HLSL, MSL and GLSL backends run before writing. Atomics are zeroed with plain stores where the target allows it, using the new `naga::ir::Statement::NonAtomicStore`.
