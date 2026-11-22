## --metal-version

```console
$ naga --metal-version 2.0 tests/in/tri.wgsl - --output-kind metal
// language: metal2.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct vs_mainInput {
};
struct vs_mainOutput {
    metal::float4 member [[position]];
};
vertex vs_mainOutput vs_main(
  uint i [[vertex_id]]
) {
    return vs_mainOutput { metal::float4(static_cast<float>(i), 0.0, 0.0, 1.0) };
}


struct fs_mainOutput {
    metal::float4 member_1 [[color(0)]];
};
fragment fs_mainOutput fs_main(
  constant metal::float4& tint [[user(fake0)]]
) {
    metal::float4 _e1 = tint;
    return fs_mainOutput { _e1 };
}

$ naga --metal-version 9.9 tests/in/tri.wgsl - --output-kind metal
? 2
error: invalid value '9.9' for '--metal-version <METAL_VERSION>'
  [possible values: 1.0, 1.1, 1.2, 2.0, 2.1, 2.2, 2.3, 2.4, 3.0, 3.1, 3.2, 4.0]

For more information, try '--help'.

```

## --override

```console
$ naga tests/in/override.wgsl - --output-kind metal
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

constant float k = 1.0;

struct main_Output {
    metal::float4 member [[color(0)]];
};
fragment main_Output main_(
) {
    return main_Output { metal::float4(1.0, 0.0, 0.0, 1.0) };
}

$ naga --override k=5.0 tests/in/override.wgsl - --output-kind metal
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

constant float k = 5.0;

struct main_Output {
    metal::float4 member [[color(0)]];
};
fragment main_Output main_(
) {
    return main_Output { metal::float4(5.0, 0.0, 0.0, 1.0) };
}

```

## --msl-force-point-size

```console
$ naga --msl-force-point-size tests/in/tri.wgsl - --output-kind metal
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct vs_mainInput {
};
struct vs_mainOutput {
    metal::float4 member [[position]];
    float _point_size [[point_size]];
};
vertex vs_mainOutput vs_main(
  uint i [[vertex_id]]
) {
    return vs_mainOutput { metal::float4(static_cast<float>(i), 0.0, 0.0, 1.0), 1.0 };
}


struct fs_mainOutput {
    metal::float4 member_1 [[color(0)]];
};
fragment fs_mainOutput fs_main(
  constant metal::float4& tint [[user(fake0)]]
) {
    metal::float4 _e1 = tint;
    return fs_mainOutput { _e1 };
}

$ naga tests/in/tri.wgsl - --config-json '{"output_kind": "metal", "msl_pipeline": {"allow_and_force_point_size": true}}'
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct vs_mainInput {
};
struct vs_mainOutput {
    metal::float4 member [[position]];
    float _point_size [[point_size]];
};
vertex vs_mainOutput vs_main(
  uint i [[vertex_id]]
) {
    return vs_mainOutput { metal::float4(static_cast<float>(i), 0.0, 0.0, 1.0), 1.0 };
}


struct fs_mainOutput {
    metal::float4 member_1 [[color(0)]];
};
fragment fs_mainOutput fs_main(
  constant metal::float4& tint [[user(fake0)]]
) {
    metal::float4 _e1 = tint;
    return fs_mainOutput { _e1 };
}

```

## Vertex pulling

```console
$ naga tests/in/vertex-pulling.wgsl - --output-kind metal
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct vs_mainInput {
    metal::float4 p [[attribute(0)]];
};
struct vs_mainOutput {
    metal::float4 member [[position]];
};
vertex vs_mainOutput vs_main(
  vs_mainInput varyings [[stage_in]]
) {
    const auto p = varyings.p;
    return vs_mainOutput { p };
}

$ naga tests/in/vertex-pulling.wgsl - --config-json '{"output_kind": "metal", "msl_pipeline": {"vertex_pulling_transform": true, "vertex_buffer_mappings": [{"id": 0, "stride": 16, "step_mode": "ByVertex", "attributes": [{"offset": 0, "shader_location": 0, "format": "float32x4"}]}]}}'
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint buffer_size0;
};

metal::float4 unpackFloat32x4_(uint b0, uint b1, uint b2, uint b3, uint b4, uint b5, uint b6, uint b7, uint b8, uint b9, uint b10, uint b11, uint b12, uint b13, uint b14, uint b15) {
    return metal::float4(as_type<float>(b3 << 24 | b2 << 16 | b1 << 8 | b0), as_type<float>(b7 << 24 | b6 << 16 | b5 << 8 | b4), as_type<float>(b11 << 24 | b10 << 16 | b9 << 8 | b8), as_type<float>(b15 << 24 | b14 << 16 | b13 << 8 | b12));
}

struct vs_mainOutput {
    metal::float4 member [[position]];
};
struct vb_0_type { metal::uchar data[16]; };
vertex vs_mainOutput vs_main(
  uint v_id [[vertex_id]]
, const device vb_0_type* vb_0_in [[buffer(0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    metal::float4 p = {};
    if (v_id < (_buffer_sizes.buffer_size0 / 16)) {
        const vb_0_type vb_0_elem = vb_0_in[v_id];
        p = unpackFloat32x4_(vb_0_elem.data[0], vb_0_elem.data[1], vb_0_elem.data[2], vb_0_elem.data[3], vb_0_elem.data[4], vb_0_elem.data[5], vb_0_elem.data[6], vb_0_elem.data[7], vb_0_elem.data[8], vb_0_elem.data[9], vb_0_elem.data[10], vb_0_elem.data[11], vb_0_elem.data[12], vb_0_elem.data[13], vb_0_elem.data[14], vb_0_elem.data[15]);
    }
    return vs_mainOutput { p };
}

```

## Binding array length map

```console
$ naga tests/in/binding-array-length.wgsl - --config-json '{"output_kind": "metal", "msl": {"lang_version": [3, 0]}}'
// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0[1];
};

typedef int type_1[1];
struct Foo {
    type_1 far;
};
template <typename T>
struct NagaArgumentBufferWrapper {
    T inner;
};

[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  device NagaArgumentBufferWrapper<device Foo*>* arr [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    uint phony = 1 + (_buffer_sizes.size0[0u] - 0 - 4) / 4;
    return;
}

$ naga tests/in/binding-array-length.wgsl - --config-json '{"output_kind": "metal", "msl": {"lang_version": [3, 0]}, "msl_pipeline": {"binding_array_length_map": [{"resource_binding": {"group": 0, "binding": 0}, "count": 10}]}}'
// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0[10];
};

typedef int type_1[1];
struct Foo {
    type_1 far;
};
template <typename T>
struct NagaArgumentBufferWrapper {
    T inner;
};

[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  device NagaArgumentBufferWrapper<device Foo*>* arr [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    uint phony = 1 + (_buffer_sizes.size0[0u] - 0 - 4) / 4;
    return;
}

```
