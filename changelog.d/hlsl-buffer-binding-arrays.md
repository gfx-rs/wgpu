+++
category = "added"
area = "naga"
author = "finalpantasy"
+++

The HLSL backend supports `binding_array`s of storage and uniform buffers. Loads, stores, atomics and `arrayLength` through a storage buffer array index the array, using `NonUniformResourceIndex` for non-uniform indices, and uniform buffer arrays are declared as `ConstantBuffer<T> name[N]`. The backend reports `BUFFER_BINDING_ARRAY`, `STORAGE_BUFFER_BINDING_ARRAY` and `BUFFER_BINDING_ARRAY_NON_UNIFORM_INDEXING`.
