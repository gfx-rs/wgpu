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
    vec4 _e36 = (_e34 < textureQueryLevels(_group_0_binding_0_fs) && _e32 < textureSize(_group_0_binding_0_fs, _e34) ? texelFetch(_group_0_binding_0_fs, _e32, _e34) : vec4(0.0));
    local = _e36;
    coords_1 = ivec2(0);
    ivec2 _e39 = coords_1;
    level_1 = 0;
    int _e41 = level_1;
    vec4 _e43 = (_e41 < textureQueryLevels(_group_0_binding_1_fs) && all(lessThan(_e39, textureSize(_group_0_binding_1_fs, _e41))) ? texelFetch(_group_0_binding_1_fs, _e39, _e41) : vec4(0.0));
    local_1 = _e43;
    coords_2 = ivec2(0);
    ivec2 _e46 = coords_2;
    index = 0u;
    uint _e48 = index;
    level_2 = 0;
    int _e50 = level_2;
    vec4 _e52 = (_e50 < textureQueryLevels(_group_0_binding_2_fs) && all(lessThan(ivec3(_e46, _e48), textureSize(_group_0_binding_2_fs, _e50))) ? texelFetch(_group_0_binding_2_fs, ivec3(_e46, _e48), _e50) : vec4(0.0));
    local_2 = _e52;
    coords_3 = ivec2(0);
    ivec2 _e55 = coords_3;
    index_1 = 0;
    int _e57 = index_1;
    level_3 = 0;
    int _e59 = level_3;
    vec4 _e61 = (_e59 < textureQueryLevels(_group_0_binding_2_fs) && all(lessThan(ivec3(_e55, _e57), textureSize(_group_0_binding_2_fs, _e59))) ? texelFetch(_group_0_binding_2_fs, ivec3(_e55, _e57), _e59) : vec4(0.0));
    local_3 = _e61;
    coords_4 = ivec3(0);
    ivec3 _e64 = coords_4;
    level_4 = 0;
    int _e66 = level_4;
    vec4 _e68 = (_e66 < textureQueryLevels(_group_0_binding_3_fs) && all(lessThan(_e64, textureSize(_group_0_binding_3_fs, _e66))) ? texelFetch(_group_0_binding_3_fs, _e64, _e66) : vec4(0.0));
    local_4 = _e68;
    coords_5 = ivec2(0);
    ivec2 _e71 = coords_5;
    _sample = 0;
    int _e73 = _sample;
    vec4 _e75 = (_e73 < textureSamples(_group_0_binding_4_fs) && all(lessThan(_e71, textureSize(_group_0_binding_4_fs))) ? texelFetch(_group_0_binding_4_fs, _e71, _e73) : vec4(0.0));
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

