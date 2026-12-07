#version 420 core
#extension GL_ARB_compute_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

const double k = 2.0LF;


void main() {
    double x = 0.0;
    double z = 0.0;
    double w = 0.0;
    double local = 0.0;
    x = 6.0LF;
    double _e2 = x;
    z = 0.0;
    w = -1.0LF;
    double _e5 = (30.0LF + 400.0LF);
    z = (_e5 + 5.0LF);
    local = (((_e2 + _e5) + k) + 5.0LF);
    return;
}

