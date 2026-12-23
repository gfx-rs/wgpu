// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size5;
};

struct type_4 {
    uint inner[4];
};
typedef uint type_5[1];

uint read_scalar(
    threadgroup uint& scalar
) {
    threadgroup uint* volatile scalar_ptr = &scalar;
    uint _e1 = (*scalar_ptr);
    return _e1;
}
uint naga_f2u32(float value) {
    return static_cast<uint>(metal::clamp(value, 0.0, 4294967000.0));
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(16)]] kernel void main_(
  uint index [[thread_index_in_threadgroup]]
, threadgroup uint& scalar
, threadgroup metal::uint3& vector
, threadgroup metal::float2x3& matrix_
, threadgroup metal::atomic_uint& counter
, threadgroup type_4& values
, device type_5& output [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    threadgroup uint* volatile scalar_ptr_1 = &scalar;
    threadgroup metal::uint3* volatile vector_ptr = &vector;
    threadgroup metal::float2x3* volatile matrix_ptr = &matrix_;
    threadgroup metal::atomic_uint* volatile counter_ptr = &counter;
    threadgroup type_4* volatile values_ptr = &values;
    if (index == 0u) {
        scalar = {};
        vector = {};
        matrix_ = {};
        metal::atomic_store_explicit(&counter, 0, metal::memory_order_relaxed);
        values = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint _e2 = (*scalar_ptr_1);
    uint _e5 = (*vector_ptr).x;
    float _e10 = (*matrix_ptr)[0].x;
    uint _e15 = (*values_ptr).inner[2];
    uint before = ((_e2 + _e5) + naga_f2u32(_e10)) + _e15;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (index == 0u) {
        (*scalar_ptr_1) = 42u;
        (*vector_ptr) = metal::uint3(42u);
        (*matrix_ptr) = metal::float2x3(metal::float3(42.0), metal::float3(42.0));
        (*values_ptr).inner[2] = 42u;
    }
    uint _e35 = metal::atomic_fetch_add_explicit(&(*counter_ptr), 1u, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint _e38 = read_scalar(scalar);
    uint _e42 = (*vector_ptr).x;
    float _e47 = (*matrix_ptr)[0].x;
    uint _e52 = (*values_ptr).inner[2];
    uint _e55 = metal::atomic_load_explicit(&(*counter_ptr), metal::memory_order_relaxed);
    output[index] = ((((before + _e38) + _e42) + naga_f2u32(_e47)) + _e52) + _e55;
    return;
}
