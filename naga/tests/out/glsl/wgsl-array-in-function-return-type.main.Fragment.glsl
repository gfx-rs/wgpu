#version 310 es

precision highp float;
precision highp int;

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    float local[2] = float[2](0.0, 0.0);
    float local_1[2] = float[2](0.0, 0.0);
    float local_2[2] = float[2](0.0, 0.0);
    float local_3[3][2] = float[3][2](float[2](0.0, 0.0), float[2](0.0, 0.0), float[2](0.0, 0.0));
    local = float[2](0.0, 0.0);
    local_1 = float[2](0.0, 0.0);
    local_2 = float[2](0.0, 0.0);
    local = float[2](1.0, 2.0);
    float _e4[2] = local;
    local_1 = float[2](1.0, 2.0);
    float _e9[2] = local_1;
    local_2 = float[2](1.0, 2.0);
    float _e14[2] = local_2;
    local_3 = float[3][2](_e4, _e9, _e14);
    float a[3][2] = local_3;
    _fs2p_location0 = vec4(a[0][0], a[0][1], 0.0, 1.0);
    return;
}

