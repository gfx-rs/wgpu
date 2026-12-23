struct _frexp_result_f16_ {
    half fract;
    int exp_;
};

struct _frexp_result_vec2_f16_ {
    half2 fract;
    int _pad1_0;
    int2 exp_;
};

struct _frexp_result_vec3_f16_ {
    half3 fract;
    int _pad1_0;
    int _pad1_1;
    int3 exp_;
    int _end_pad_0;
};

struct _frexp_result_vec4_f16_ {
    half4 fract;
    int _pad1_0;
    int _pad1_1;
    int4 exp_;
};

struct _modf_result_f16_ {
    half fract;
    half whole;
};

struct _modf_result_vec2_f16_ {
    half2 fract;
    half2 whole;
};

struct _modf_result_vec3_f16_ {
    half3 fract;
    half3 whole;
};

struct _modf_result_vec4_f16_ {
    half4 fract;
    half4 whole;
};

_frexp_result_f16_ naga_frexp(half arg) {
    half other;
    _frexp_result_f16_ result;
    result.fract = sign(arg) * frexp(arg, other);
    result.exp_ = other;
    return result;
}

_frexp_result_vec2_f16_ naga_frexp(half2 arg) {
    half2 other;
    _frexp_result_vec2_f16_ result;
    result.fract = sign(arg) * frexp(arg, other);
    result.exp_ = other;
    return result;
}

_frexp_result_vec3_f16_ naga_frexp(half3 arg) {
    half3 other;
    _frexp_result_vec3_f16_ result;
    result.fract = sign(arg) * frexp(arg, other);
    result.exp_ = other;
    return result;
}

_frexp_result_vec4_f16_ naga_frexp(half4 arg) {
    half4 other;
    _frexp_result_vec4_f16_ result;
    result.fract = sign(arg) * frexp(arg, other);
    result.exp_ = other;
    return result;
}

_modf_result_f16_ naga_modf(half arg) {
    half other;
    _modf_result_f16_ result;
    result.fract = modf(arg, other);
    result.whole = other;
    return result;
}

_modf_result_vec2_f16_ naga_modf(half2 arg) {
    half2 other;
    _modf_result_vec2_f16_ result;
    result.fract = modf(arg, other);
    result.whole = other;
    return result;
}

_modf_result_vec3_f16_ naga_modf(half3 arg) {
    half3 other;
    _modf_result_vec3_f16_ result;
    result.fract = modf(arg, other);
    result.whole = other;
    return result;
}

_modf_result_vec4_f16_ naga_modf(half4 arg) {
    half4 other;
    _modf_result_vec4_f16_ result;
    result.fract = modf(arg, other);
    result.whole = other;
    return result;
}

RWByteAddressBuffer out_f16_ : register(u0);
RWByteAddressBuffer out_i32_ : register(u1);

[numthreads(1, 1, 1)]
void main(uint i : SV_GroupIndex)
{
    half x = (half(i) + 1.5h);
    _frexp_result_f16_ a = naga_frexp(x);
    _frexp_result_vec2_f16_ b = naga_frexp(half2(x, 2.0h));
    _frexp_result_vec3_f16_ c = naga_frexp(half3(x, 2.0h, 3.0h));
    _frexp_result_vec4_f16_ d = naga_frexp(half4(x, 2.0h, 3.0h, 4.0h));
    out_f16_.Store(0, (((a.fract + b.fract.x) + c.fract.y) + d.fract.z));
    out_i32_.Store(0, asuint(asint(asuint(asint(asuint(asint(asuint(a.exp_) + asuint(b.exp_.x))) + asuint(c.exp_.y))) + asuint(d.exp_.z))));
    _modf_result_f16_ e = naga_modf(x);
    _modf_result_vec2_f16_ f = naga_modf(half2(x, 2.5h));
    _modf_result_vec3_f16_ g = naga_modf(half3(x, 2.5h, 3.5h));
    _modf_result_vec4_f16_ h = naga_modf(half4(x, 2.5h, 3.5h, 4.5h));
    out_f16_.Store(2, (((e.fract + f.whole.x) + g.fract.y) + h.whole.z));
    return;
}
