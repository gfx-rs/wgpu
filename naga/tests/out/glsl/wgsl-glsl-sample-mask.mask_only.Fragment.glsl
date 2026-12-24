#version 310 es
#extension GL_OES_sample_variables : require

precision highp float;
precision highp int;

struct FragmentOutput {
    uint sample_mask;
    vec4 color;
};

void main() {
    uint sample_mask_1 = uint(gl_SampleMaskIn[0]);
    gl_SampleMask[0] = int((sample_mask_1 & 4294967294u));
    return;
}

