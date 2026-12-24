#version 450 core
#extension GL_ARB_shader_clock : require
layout(location = 0) out uvec2 _fs2p_location0;

uint elapsed(uvec2 start, uvec2 end) {
    return (end.x - start.x);
}

void main() {
    uvec2 _e0 = clock2x32ARB();
    uvec2 _e1 = clock2x32ARB();
    _fs2p_location0 = _e1;
    return;
}

