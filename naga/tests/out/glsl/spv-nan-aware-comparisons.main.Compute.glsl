#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct B {
    float a;
    float b;
    vec4 va;
    vec4 vb;
    uvec4 scalar_out[7];
    uvec4 vector_out[7];
};
layout(std430) buffer B_block_0Compute { B _group_0_binding_0_cs; };


void main_1() {
    float _e11 = _group_0_binding_0_cs.a;
    float _e13 = _group_0_binding_0_cs.b;
    vec4 _e15 = _group_0_binding_0_cs.va;
    vec4 _e17 = _group_0_binding_0_cs.vb;
    _group_0_binding_0_cs.scalar_out[0u][0u] = (!(((_e11 < _e13) || (_e11 > _e13))) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[0u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), not(bvec4(lessThan(_e15, _e17).x || greaterThan(_e15, _e17).x, lessThan(_e15, _e17).y || greaterThan(_e15, _e17).y, lessThan(_e15, _e17).z || greaterThan(_e15, _e17).z, lessThan(_e15, _e17).w || greaterThan(_e15, _e17).w)));
    _group_0_binding_0_cs.scalar_out[1u][0u] = (!((_e11 == _e13)) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[1u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), not(equal(_e15, _e17)));
    _group_0_binding_0_cs.scalar_out[2u][0u] = (!((_e11 >= _e13)) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[2u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), not(greaterThanEqual(_e15, _e17)));
    _group_0_binding_0_cs.scalar_out[3u][0u] = (!((_e11 <= _e13)) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[3u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), not(lessThanEqual(_e15, _e17)));
    _group_0_binding_0_cs.scalar_out[4u][0u] = (!((_e11 > _e13)) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[4u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), not(greaterThan(_e15, _e17)));
    _group_0_binding_0_cs.scalar_out[5u][0u] = (!((_e11 < _e13)) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[5u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), not(lessThan(_e15, _e17)));
    _group_0_binding_0_cs.scalar_out[6u][0u] = (((_e11 < _e13) || (_e11 > _e13)) ? 1u : 0u);
    _group_0_binding_0_cs.vector_out[6u] = mix(uvec4(0u, 0u, 0u, 0u), uvec4(1u, 1u, 1u, 1u), bvec4(lessThan(_e15, _e17).x || greaterThan(_e15, _e17).x, lessThan(_e15, _e17).y || greaterThan(_e15, _e17).y, lessThan(_e15, _e17).z || greaterThan(_e15, _e17).z, lessThan(_e15, _e17).w || greaterThan(_e15, _e17).w));
    return;
}

void main() {
    main_1();
}

