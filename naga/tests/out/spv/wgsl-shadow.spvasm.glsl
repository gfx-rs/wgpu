///////////////////////////////////
// Entry point: "vs_main" (vert) //
///////////////////////////////////
#version 460

struct Globals
{
    mat4 view_proj;
    uvec4 num_lights;
};

struct Entity
{
    mat4 world;
    vec4 color;
};

struct VertexOutput
{
    vec4 proj_position;
    vec3 world_normal;
    vec4 world_position;
};

struct Light
{
    mat4 proj;
    vec4 pos;
    vec4 color;
};

layout(set = 0, binding = 0, std140) uniform u_globals
{
    Globals _m0;
} u_globals_1;

layout(set = 1, binding = 0, std140) uniform u_entity
{
    Entity _m0;
} u_entity_1;

layout(set = 0, binding = 1, std430) readonly buffer s_lights
{
    Light _m0[];
} s_lights_1;

layout(set = 0, binding = 1, std140) uniform u_lights
{
    Light _m0[10];
} u_lights_1;

layout(set = 0, binding = 2) uniform texture2DArray t_shadow;
layout(set = 0, binding = 3) uniform sampler sampler_shadow;

layout(location = 0) in ivec4 position;
layout(location = 1) in ivec4 normal;
layout(location = 0) out vec3 world_normal;
layout(location = 1) out vec4 world_position;

void main()
{
    VertexOutput _out = VertexOutput(vec4(0.0), vec3(0.0), vec4(0.0));
    vec4 _70 = u_entity_1._m0.world * vec4(position);
    _out.world_normal = mat3(u_entity_1._m0.world[0].xyz, u_entity_1._m0.world[1].xyz, u_entity_1._m0.world[2].xyz) * vec3(normal.xyz);
    _out.world_position = _70;
    _out.proj_position = u_globals_1._m0.view_proj * _70;
    gl_Position = _out.proj_position;
    gl_Position.y = -gl_Position.y;
    world_normal = _out.world_normal;
    world_position = _out.world_position;
}


///////////////////////////////////
// Entry point: "fs_main" (frag) //
///////////////////////////////////
#version 460

struct Globals
{
    mat4 view_proj;
    uvec4 num_lights;
};

struct Entity
{
    mat4 world;
    vec4 color;
};

struct VertexOutput
{
    vec4 proj_position;
    vec3 world_normal;
    vec4 world_position;
};

struct Light
{
    mat4 proj;
    vec4 pos;
    vec4 color;
};

layout(set = 0, binding = 0, std140) uniform u_globals
{
    Globals _m0;
} u_globals_1;

layout(set = 1, binding = 0, std140) uniform u_entity
{
    Entity _m0;
} u_entity_1;

layout(set = 0, binding = 1, std430) readonly buffer s_lights
{
    Light _m0[];
} s_lights_1;

layout(set = 0, binding = 1, std140) uniform u_lights
{
    Light _m0[10];
} u_lights_1;

layout(set = 0, binding = 2) uniform texture2DArray t_shadow;
layout(set = 0, binding = 3) uniform samplerShadow sampler_shadow;

layout(location = 0) in vec3 world_normal;
layout(location = 1) in vec4 world_position;
layout(location = 0) out vec4 _110;

void main()
{
    float _135 = 0.0;
    uint i = 0u;
    vec4 homogeneous_coords = vec4(0.0);
    vec3 color = vec3(0.0500000007450580596923828125);
    uvec2 loop_bound = uvec2(4294967295u);
    uint light_id = 0u;
    VertexOutput _101 = VertexOutput(gl_FragCoord, world_normal, world_position);
    vec3 _142 = normalize(_101.world_normal);
    for (;;)
    {
        uvec2 _149 = loop_bound;
        loop_bound = _149 - uvec2(uint(_149.y == 0u), 1u);
        if (all(equal(_149, uvec2(0u))))
        {
            break;
        }
        if (!(i < min(u_globals_1._m0.num_lights.x, 10u)))
        {
            break;
        }
        light_id = i;
        homogeneous_coords = s_lights_1._m0[i].proj * _101.world_position;
        do
        {
            if (homogeneous_coords.w <= 0.0)
            {
                _135 = 1.0;
                break;
            }
            float _189 = 1.0 / homogeneous_coords.w;
            _135 = textureGrad(sampler2DArrayShadow(t_shadow, sampler_shadow), vec4(vec3(((homogeneous_coords.xy * vec2(0.5, -0.5)) * _189) + vec2(0.5), float(int(light_id))), homogeneous_coords.z * _189), vec2(0.0), vec2(0.0));
            break;
        } while(false);
        color += (s_lights_1._m0[i].color.xyz * (_135 * max(0.0, dot(_142, normalize(s_lights_1._m0[i].pos.xyz - _101.world_position.xyz)))));
        i++;
        continue;
    }
    _110 = vec4(color, 1.0) * u_entity_1._m0.color;
}


///////////////////////////////////////////////////
// Entry point: "fs_main_without_storage" (frag) //
///////////////////////////////////////////////////
#version 460

struct Globals
{
    mat4 view_proj;
    uvec4 num_lights;
};

struct Entity
{
    mat4 world;
    vec4 color;
};

struct VertexOutput
{
    vec4 proj_position;
    vec3 world_normal;
    vec4 world_position;
};

struct Light
{
    mat4 proj;
    vec4 pos;
    vec4 color;
};

layout(set = 0, binding = 0, std140) uniform u_globals
{
    Globals _m0;
} u_globals_1;

layout(set = 1, binding = 0, std140) uniform u_entity
{
    Entity _m0;
} u_entity_1;

layout(set = 0, binding = 1, std430) readonly buffer s_lights
{
    Light _m0[];
} s_lights_1;

layout(set = 0, binding = 1, std140) uniform u_lights
{
    Light _m0[10];
} u_lights_1;

layout(set = 0, binding = 2) uniform texture2DArray t_shadow;
layout(set = 0, binding = 3) uniform samplerShadow sampler_shadow;

layout(location = 0) in vec3 world_normal;
layout(location = 1) in vec4 world_position;
layout(location = 0) out vec4 _233;

void main()
{
    float _247 = 0.0;
    uint i = 0u;
    vec4 homogeneous_coords = vec4(0.0);
    vec3 color = vec3(0.0500000007450580596923828125);
    uvec2 loop_bound = uvec2(4294967295u);
    uint light_id = 0u;
    VertexOutput _226 = VertexOutput(gl_FragCoord, world_normal, world_position);
    vec3 _252 = normalize(_226.world_normal);
    for (;;)
    {
        uvec2 _259 = loop_bound;
        loop_bound = _259 - uvec2(uint(_259.y == 0u), 1u);
        if (all(equal(_259, uvec2(0u))))
        {
            break;
        }
        if (!(i < min(u_globals_1._m0.num_lights.x, 10u)))
        {
            break;
        }
        light_id = i;
        homogeneous_coords = u_lights_1._m0[i].proj * _226.world_position;
        do
        {
            if (homogeneous_coords.w <= 0.0)
            {
                _247 = 1.0;
                break;
            }
            float _295 = 1.0 / homogeneous_coords.w;
            _247 = textureGrad(sampler2DArrayShadow(t_shadow, sampler_shadow), vec4(vec3(((homogeneous_coords.xy * vec2(0.5, -0.5)) * _295) + vec2(0.5), float(int(light_id))), homogeneous_coords.z * _295), vec2(0.0), vec2(0.0));
            break;
        } while(false);
        color += (u_lights_1._m0[i].color.xyz * (_247 * max(0.0, dot(_252, normalize(u_lights_1._m0[i].pos.xyz - _226.world_position.xyz)))));
        i++;
        continue;
    }
    _233 = vec4(color, 1.0) * u_entity_1._m0.color;
}

