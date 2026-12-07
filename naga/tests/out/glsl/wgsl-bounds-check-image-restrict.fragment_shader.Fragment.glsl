#version 430 core
#extension GL_ARB_shader_texture_image_samples : require
uniform sampler1D _group_0_binding_0_fs;

uniform sampler2D _group_0_binding_1_fs;

uniform sampler2DArray _group_0_binding_2_fs;

uniform sampler3D _group_0_binding_3_fs;

uniform sampler2DMS _group_0_binding_4_fs;

layout(rgba8) writeonly uniform image1D _group_0_binding_5_fs;

layout(rgba8) writeonly uniform image2D _group_0_binding_6_fs;

layout(rgba8) writeonly uniform image2DArray _group_0_binding_7_fs;

layout(rgba8) writeonly uniform image3D _group_0_binding_8_fs;

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    int coords = 0;
    int level = 0;
    vec4 local = vec4(0.0);
    ivec2 coords_1 = ivec2(0);
    int level_1 = 0;
    vec4 local_1 = vec4(0.0);
    ivec2 coords_2 = ivec2(0);
    uint index = 0u;
    int level_2 = 0;
    vec4 local_2 = vec4(0.0);
    ivec2 coords_3 = ivec2(0);
    int index_1 = 0;
    int level_3 = 0;
    vec4 local_3 = vec4(0.0);
    ivec3 coords_4 = ivec3(0);
    int level_4 = 0;
    vec4 local_4 = vec4(0.0);
    ivec2 coords_5 = ivec2(0);
    int _sample = 0;
    vec4 local_5 = vec4(0.0);
    int coords_6 = 0;
    vec4 value = vec4(0.0);
    ivec2 coords_7 = ivec2(0);
    vec4 value_1 = vec4(0.0);
    ivec2 coords_8 = ivec2(0);
    uint array_index = 0u;
    vec4 value_2 = vec4(0.0);
    ivec2 coords_9 = ivec2(0);
    int array_index_1 = 0;
    vec4 value_3 = vec4(0.0);
    ivec3 coords_10 = ivec3(0);
    vec4 value_4 = vec4(0.0);
    coords = 0;
    int _e32 = coords;
    level = 0;
    int _e34 = level;
    int _e36_clamped_lod = clamp(_e34, 0, textureQueryLevels(_group_0_binding_0_fs) - 1);
    vec4 _e36 = texelFetch(_group_0_binding_0_fs, clamp(_e32, 0, textureSize(_group_0_binding_0_fs, _e36_clamped_lod) - 1), _e36_clamped_lod);
    local = _e36;
    coords_1 = ivec2(0);
    ivec2 _e39 = coords_1;
    level_1 = 0;
    int _e41 = level_1;
    int _e43_clamped_lod = clamp(_e41, 0, textureQueryLevels(_group_0_binding_1_fs) - 1);
    vec4 _e43 = texelFetch(_group_0_binding_1_fs, clamp(_e39, ivec2(0), textureSize(_group_0_binding_1_fs, _e43_clamped_lod) - ivec2(1)), _e43_clamped_lod);
    local_1 = _e43;
    coords_2 = ivec2(0);
    ivec2 _e46 = coords_2;
    index = 0u;
    uint _e48 = index;
    level_2 = 0;
    int _e50 = level_2;
    int _e52_clamped_lod = clamp(_e50, 0, textureQueryLevels(_group_0_binding_2_fs) - 1);
    vec4 _e52 = texelFetch(_group_0_binding_2_fs, clamp(ivec3(_e46, _e48), ivec3(0), textureSize(_group_0_binding_2_fs, _e52_clamped_lod) - ivec3(1)), _e52_clamped_lod);
    local_2 = _e52;
    coords_3 = ivec2(0);
    ivec2 _e55 = coords_3;
    index_1 = 0;
    int _e57 = index_1;
    level_3 = 0;
    int _e59 = level_3;
    int _e61_clamped_lod = clamp(_e59, 0, textureQueryLevels(_group_0_binding_2_fs) - 1);
    vec4 _e61 = texelFetch(_group_0_binding_2_fs, clamp(ivec3(_e55, _e57), ivec3(0), textureSize(_group_0_binding_2_fs, _e61_clamped_lod) - ivec3(1)), _e61_clamped_lod);
    local_3 = _e61;
    coords_4 = ivec3(0);
    ivec3 _e64 = coords_4;
    level_4 = 0;
    int _e66 = level_4;
    int _e68_clamped_lod = clamp(_e66, 0, textureQueryLevels(_group_0_binding_3_fs) - 1);
    vec4 _e68 = texelFetch(_group_0_binding_3_fs, clamp(_e64, ivec3(0), textureSize(_group_0_binding_3_fs, _e68_clamped_lod) - ivec3(1)), _e68_clamped_lod);
    local_4 = _e68;
    coords_5 = ivec2(0);
    ivec2 _e71 = coords_5;
    _sample = 0;
    int _e73 = _sample;
    vec4 _e75 = texelFetch(_group_0_binding_4_fs, clamp(_e71, ivec2(0), textureSize(_group_0_binding_4_fs) - ivec2(1)), clamp(_e73, 0, textureSamples(_group_0_binding_4_fs) - 1)
);
    local_5 = _e75;
    coords_6 = 0;
    int _e78 = coords_6;
    value = vec4(0.0);
    vec4 _e80 = value;
    imageStore(_group_0_binding_5_fs, _e78, _e80);
    coords_7 = ivec2(0);
    ivec2 _e83 = coords_7;
    value_1 = vec4(0.0);
    vec4 _e85 = value_1;
    imageStore(_group_0_binding_6_fs, _e83, _e85);
    coords_8 = ivec2(0);
    ivec2 _e88 = coords_8;
    array_index = 0u;
    uint _e90 = array_index;
    value_2 = vec4(0.0);
    vec4 _e92 = value_2;
    imageStore(_group_0_binding_7_fs, ivec3(_e88, _e90), _e92);
    coords_9 = ivec2(0);
    ivec2 _e95 = coords_9;
    array_index_1 = 0;
    int _e97 = array_index_1;
    value_3 = vec4(0.0);
    vec4 _e99 = value_3;
    imageStore(_group_0_binding_7_fs, ivec3(_e95, _e97), _e99);
    coords_10 = ivec3(0);
    ivec3 _e102 = coords_10;
    value_4 = vec4(0.0);
    vec4 _e104 = value_4;
    imageStore(_group_0_binding_8_fs, _e102, _e104);
    _fs2p_location0 = vec4(0.0, 0.0, 0.0, 0.0);
    return;
}

