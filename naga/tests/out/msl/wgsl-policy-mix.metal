// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;
struct DefaultConstructible {
    template<typename T>
    operator T() && {
        return T {};
    }
};

struct type_2 {
    metal::float4 inner[10];
};
struct InStorage {
    type_2 a;
};
struct type_3 {
    metal::float4 inner[20];
};
struct InUniform {
    type_3 a;
};
struct type_5 {
    float inner[30];
};
struct type_6 {
    float inner[40];
};
struct type_9 {
    metal::float4 inner[2];
};

struct main_Input {
};
kernel void main_(
  uint local_invocation_index [[thread_index_in_threadgroup]]
, device InStorage const& in_storage [[user(fake0)]]
, constant InUniform& in_uniform [[user(fake0)]]
, metal::texture2d_array<float, metal::access::sample> image_2d_array [[user(fake0)]]
, threadgroup type_5& in_workgroup
) {
    type_6 in_private = {};
    metal::int2 c = {};
    int i = {};
    int l = {};
    type_9 in_function = {};
    metal::float4 local = {};
    uint zero_init_index = {};
    zero_init_index = local_invocation_index;
    while(true) {
        uint _e54 = zero_init_index;
        if (_e54 >= 30u) {
            break;
        }
        in_workgroup.inner[metal::min(unsigned(_e54), 29u)] = 0.0;
        zero_init_index = _e54 + 1u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    c = metal::int2(1, 2);
    metal::int2 _e6 = c;
    i = 3;
    int _e8 = i;
    l = 4;
    int _e10 = l;
    in_function = type_9 {{metal::float4(0.707, 0.0, 0.0, 1.0), metal::float4(0.0, 0.707, 0.0, 1.0)}};
    metal::float4 _e23 = in_storage.a.inner[_e8];
    metal::float4 _e27 = in_uniform.a.inner[_e8];
    metal::float4 _e30 = (uint(_e10) < image_2d_array.get_num_mip_levels() && uint(_e8) < image_2d_array.get_array_size() && metal::all(metal::uint2(_e6) < metal::uint2(image_2d_array.get_width(_e10), image_2d_array.get_height(_e10))) ? image_2d_array.read(metal::uint2(_e6), _e8, _e10): DefaultConstructible());
    float _e34 = in_workgroup.inner[metal::min(unsigned(_e8), 29u)];
    float _e39 = in_private.inner[metal::min(unsigned(_e8), 39u)];
    metal::float4 _e43 = in_function.inner[metal::min(unsigned(_e8), 1u)];
    local = ((((_e23 + _e27) + _e30) + metal::float4(_e34)) + metal::float4(_e39)) + _e43;
    return;
}
