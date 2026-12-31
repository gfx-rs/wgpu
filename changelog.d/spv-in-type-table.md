+++
category = "bug-fixes"
area = "naga"
+++

Fixed `spv-in` applying the wrong `RowMajor` transposition, or the wrong address space and `StorageAccess` for legacy `BufferBlock` structs, when structurally identical SPIR-V structs differ only in decorations or nested struct types. Malformed nested `RowMajor` decorations now return an error instead of panicking in debug builds.
