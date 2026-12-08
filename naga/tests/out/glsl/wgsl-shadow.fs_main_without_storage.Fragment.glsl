#version 310 es

precision highp float;
precision highp int;

struct Globals {
    mat4x4 view_proj;
    uvec4 num_lights;
};
struct Entity {
    mat4x4 world;
    vec4 color;
};
struct VertexOutput {
    vec4 proj_position;
    vec3 world_normal;
    vec4 world_position;
};
struct Light {
    mat4x4 proj;
    vec4 pos;
    vec4 color;
};
const vec3 c_ambient = vec3(0.05, 0.05, 0.05);
const uint c_max_lights = 10u;

layout(std140) uniform Globals_block_0Fragment { Globals _group_0_binding_0_fs; };

layout(std140) uniform Entity_block_1Fragment { Entity _group_1_binding_0_fs; };

layout(std140) uniform type_9_block_2Fragment { Light _group_0_binding_1_fs[10]; };

uniform highp sampler2DArrayShadow _group_0_binding_2_fs;

layout(location = 0) smooth in vec3 _vs2fs_location0;
layout(location = 1) smooth in vec4 _vs2fs_location1;
layout(location = 0) out vec4 _fs2p_location0;

void main() {
    VertexOutput in_1 = VertexOutput(gl_FragCoord, _vs2fs_location0, _vs2fs_location1);
    vec3 color_1 = c_ambient;
    uint i_1 = 0u;
    uint light_id_1 = 0u;
    vec4 homogeneous_coords_1 = vec4(0.0);
    float local_1 = 0.0;
    vec3 normal_1 = normalize(in_1.world_normal);
    bool loop_init = true;
    while(true) {
        if (!loop_init) {
            uint _e65 = i_1;
            i_1 = (_e65 + 1u);
        }
        loop_init = false;
        uint _e4 = i_1;
        uint _e8 = _group_0_binding_0_fs.num_lights.x;
        if ((_e4 < min(_e8, c_max_lights))) {
        } else {
            break;
        }
        {
            uint _e13 = i_1;
            Light light = _group_0_binding_1_fs[_e13];
            uint _e16 = i_1;
            light_id_1 = _e16;
            uint _e21 = light_id_1;
            homogeneous_coords_1 = (light.proj * in_1.world_position);
            vec4 _e23 = homogeneous_coords_1;
            bool should_continue = false;
            do {
                if ((_e23.w <= 0.0)) {
                    local_1 = 1.0;
                    break;
                }
                float _e32 = (1.0 / _e23.w);
                float _e45 = textureGrad(_group_0_binding_2_fs, vec4((((_e23.xy * vec2(0.5, -0.5)) * _e32) + vec2(0.5, 0.5)), int(_e21), (_e23.z * _e32)), vec2(0.0), vec2(0.0));
                local_1 = _e45;
            } while(false);
            float shadow = local_1;
            vec3 light_dir = normalize((light.pos.xyz - in_1.world_position.xyz));
            float diffuse = max(0.0, dot(normal_1, light_dir));
            vec3 _e58 = color_1;
            color_1 = (_e58 + ((shadow * diffuse) * light.color.xyz));
        }
    }
    vec3 _e67 = color_1;
    vec4 _e72 = _group_1_binding_0_fs.color;
    _fs2p_location0 = (vec4(_e67, 1.0) * _e72);
    return;
}

