+++
category = "performance"
area = "naga"
+++

Initialize workgroup arrays with loops distributed across workgroup invocations in SPIR-V, when workgroup memory zero initialization is polyfilled, working around a Qualcomm shader compiler bug. On an Adreno 540 (Oculus Quest 1, Xiaomi, and HTC phones), creating a pipeline with typical workgroup use cases went from 328+ seconds to 0.06 seconds.
