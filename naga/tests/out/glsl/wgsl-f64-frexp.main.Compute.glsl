#version 420 core
#extension GL_ARB_compute_shader : require
#extension GL_ARB_shader_storage_buffer_object : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _frexp_result_f64_ {
    double fract_;
    int exp_;
};
struct _frexp_result_vec2_f64_ {
    dvec2 fract_;
    ivec2 exp_;
};
struct _frexp_result_vec3_f64_ {
    dvec3 fract_;
    ivec3 exp_;
};
struct _frexp_result_vec4_f64_ {
    dvec4 fract_;
    ivec4 exp_;
};

_frexp_result_f64_ naga_frexp(double arg) {
    int other;
    double fract = frexp(arg, other);
    return _frexp_result_f64_(fract, other);
}

_frexp_result_vec2_f64_ naga_frexp(dvec2 arg) {
    ivec2 other;
    dvec2 fract = frexp(arg, other);
    return _frexp_result_vec2_f64_(fract, other);
}

_frexp_result_vec3_f64_ naga_frexp(dvec3 arg) {
    ivec3 other;
    dvec3 fract = frexp(arg, other);
    return _frexp_result_vec3_f64_(fract, other);
}

_frexp_result_vec4_f64_ naga_frexp(dvec4 arg) {
    ivec4 other;
    dvec4 fract = frexp(arg, other);
    return _frexp_result_vec4_f64_(fract, other);
}
layout(std430) buffer type_1_block_0Compute { double _group_0_binding_0_cs[4]; };

layout(std430) buffer type_3_block_1Compute { int _group_0_binding_1_cs[4]; };


void main() {
    double x = _group_0_binding_0_cs[0];
    _frexp_result_f64_ a = naga_frexp(x);
    _frexp_result_vec2_f64_ b = naga_frexp(dvec2(x));
    _frexp_result_vec3_f64_ c = naga_frexp(dvec3(x));
    _frexp_result_vec4_f64_ d = naga_frexp(dvec4(x));
    _group_0_binding_0_cs[0] = a.fract_;
    _group_0_binding_0_cs[1] = b.fract_.x;
    _group_0_binding_0_cs[2] = c.fract_.y;
    _group_0_binding_0_cs[3] = d.fract_.z;
    _group_0_binding_1_cs[0] = a.exp_;
    _group_0_binding_1_cs[1] = b.exp_.x;
    _group_0_binding_1_cs[2] = c.exp_.y;
    _group_0_binding_1_cs[3] = d.exp_.z;
    return;
}

