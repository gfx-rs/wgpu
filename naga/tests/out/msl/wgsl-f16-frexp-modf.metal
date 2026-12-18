// language: metal2.1
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

typedef half type_1[1];
typedef int type_3[1];
struct _frexp_result_f16_ {
    half fract;
    char _pad1[2];
    int exp;
};
struct _frexp_result_vec2_f16_ {
    metal::half2 fract;
    char _pad1[4];
    metal::int2 exp;
};
struct _frexp_result_vec3_f16_ {
    metal::half3 fract;
    char _pad1[8];
    metal::int3 exp;
};
struct _frexp_result_vec4_f16_ {
    metal::half4 fract;
    char _pad1[8];
    metal::int4 exp;
};
struct _modf_result_f16_ {
    half fract;
    half whole;
};
struct _modf_result_vec2_f16_ {
    metal::half2 fract;
    metal::half2 whole;
};
struct _modf_result_vec3_f16_ {
    metal::packed_half3 fract;
    metal::packed_half3 whole;
};
struct _modf_result_vec4_f16_ {
    metal::half4 fract;
    metal::half4 whole;
};

_frexp_result_f16_ naga_frexp(half arg) {
    int other;
    half fract = metal::frexp(arg, other);
    return _frexp_result_f16_{ fract, {0, 0}, other };
}

_frexp_result_vec2_f16_ naga_frexp(metal::half2 arg) {
    int2 other;
    metal::half2 fract = metal::frexp(arg, other);
    return _frexp_result_vec2_f16_{ fract, {0, 0, 0, 0}, other };
}

_frexp_result_vec3_f16_ naga_frexp(metal::half3 arg) {
    int3 other;
    metal::half3 fract = metal::frexp(arg, other);
    return _frexp_result_vec3_f16_{ fract, {0, 0, 0, 0, 0, 0, 0, 0}, other };
}

_frexp_result_vec4_f16_ naga_frexp(metal::half4 arg) {
    int4 other;
    metal::half4 fract = metal::frexp(arg, other);
    return _frexp_result_vec4_f16_{ fract, {0, 0, 0, 0, 0, 0, 0, 0}, other };
}

_modf_result_f16_ naga_modf(half arg) {
    half other;
    half fract = metal::modf(arg, other);
    return _modf_result_f16_{ fract, other };
}

_modf_result_vec2_f16_ naga_modf(metal::half2 arg) {
    metal::half2 other;
    metal::half2 fract = metal::modf(arg, other);
    return _modf_result_vec2_f16_{ fract, other };
}

_modf_result_vec3_f16_ naga_modf(metal::half3 arg) {
    metal::half3 other;
    metal::half3 fract = metal::modf(arg, other);
    return _modf_result_vec3_f16_{ fract, other };
}

_modf_result_vec4_f16_ naga_modf(metal::half4 arg) {
    metal::half4 other;
    metal::half4 fract = metal::modf(arg, other);
    return _modf_result_vec4_f16_{ fract, other };
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  uint i [[thread_index_in_threadgroup]]
, device type_1& out_f16_ [[user(fake0)]]
, device type_3& out_i32_ [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    half x = static_cast<half>(i) + 1.5h;
    _frexp_result_f16_ a = naga_frexp(x);
    _frexp_result_vec2_f16_ b = naga_frexp(metal::half2(x, 2.0h));
    _frexp_result_vec3_f16_ c = naga_frexp(metal::half3(x, 2.0h, 3.0h));
    _frexp_result_vec4_f16_ d = naga_frexp(metal::half4(x, 2.0h, 3.0h, 4.0h));
    out_f16_[0] = ((a.fract + b.fract.x) + c.fract.y) + d.fract.z;
    out_i32_[0] = as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(a.exp) + as_type<uint>(b.exp.x))) + as_type<uint>(c.exp.y))) + as_type<uint>(d.exp.z));
    _modf_result_f16_ e = naga_modf(x);
    _modf_result_vec2_f16_ f = naga_modf(metal::half2(x, 2.5h));
    _modf_result_vec3_f16_ g = naga_modf(metal::half3(x, 2.5h, 3.5h));
    _modf_result_vec4_f16_ h = naga_modf(metal::half4(x, 2.5h, 3.5h, 4.5h));
    out_f16_[1] = ((e.fract + f.whole.x) + g.fract[1]) + h.whole.z;
    return;
}
