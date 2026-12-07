#version 430 core
#extension GL_ARB_shader_texture_image_samples : require
uniform usampler2DArray _group_0_binding_0_fs;

uniform sampler3D _group_0_binding_1_fs;

uniform sampler2DMS _group_0_binding_2_fs;

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    ivec2 coords = ivec2(0);
    int index = 0;
    uint level = 0u;
    uvec4 local = uvec4(0u);
    ivec3 coords_1 = ivec3(0);
    uint level_1 = 0u;
    vec4 local_1 = vec4(0.0);
    ivec2 coords_2 = ivec2(0);
    uint _sample = 0u;
    vec4 local_2 = vec4(0.0);
    coords = ivec2(0);
    ivec2 _e13 = coords;
    index = 0;
    int _e15 = index;
    level = 0u;
    uint _e17 = level;
    int _e19_clamped_lod = clamp(int(_e17), 0, textureQueryLevels(_group_0_binding_0_fs) - 1);
    uvec4 _e19 = texelFetch(_group_0_binding_0_fs, clamp(ivec3(_e13, _e15), ivec3(0), textureSize(_group_0_binding_0_fs, _e19_clamped_lod) - ivec3(1)), _e19_clamped_lod);
    local = _e19;
    coords_1 = ivec3(0);
    ivec3 _e22 = coords_1;
    level_1 = 0u;
    uint _e24 = level_1;
    int _e26_clamped_lod = clamp(int(_e24), 0, textureQueryLevels(_group_0_binding_1_fs) - 1);
    vec4 _e26 = texelFetch(_group_0_binding_1_fs, clamp(_e22, ivec3(0), textureSize(_group_0_binding_1_fs, _e26_clamped_lod) - ivec3(1)), _e26_clamped_lod);
    local_1 = _e26;
    coords_2 = ivec2(0);
    ivec2 _e29 = coords_2;
    _sample = 0u;
    uint _e31 = _sample;
    vec4 _e33 = texelFetch(_group_0_binding_2_fs, clamp(_e29, ivec2(0), textureSize(_group_0_binding_2_fs) - ivec2(1)), clamp(int(_e31), 0, textureSamples(_group_0_binding_2_fs) - 1)
);
    local_2 = _e33;
    _fs2p_location0 = vec4(0.0, 0.0, 0.0, 0.0);
    return;
}

