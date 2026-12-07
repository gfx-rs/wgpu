///////////////////////////////////////////////
// Entry point: "gen_terrain_compute" (comp) //
///////////////////////////////////////////////
#version 460
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct ChunkData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
};

struct Vertex
{
    vec3 position;
    vec3 normal;
};

struct GenData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
    uint texture_size;
    uint start_index;
};

struct GenVertexOutput
{
    uint index;
    vec4 position;
    vec2 uv;
};

struct GenFragmentOutput
{
    uint vert_component;
    uint index;
};

struct Camera
{
    vec4 view_pos;
    mat4 view_proj;
};

struct Light
{
    vec3 position;
    vec3 color;
};

struct VertexOutput
{
    vec4 clip_position;
    vec3 normal;
    vec3 world_pos;
};

layout(set = 0, binding = 0, std140) uniform chunk_data
{
    ChunkData _m0;
} chunk_data_1;

layout(set = 0, binding = 1, std430) buffer VertexBuffer
{
    Vertex data[];
} vertices;

layout(set = 0, binding = 2, std430) buffer IndexBuffer
{
    uint data[];
} indices;

layout(set = 0, binding = 0, std140) uniform gen_data
{
    GenData _m0;
} gen_data_1;

layout(set = 0, binding = 0, std140) uniform camera
{
    Camera _m0;
} camera_1;

layout(set = 1, binding = 0, std140) uniform light
{
    Light _m0;
} light_1;

layout(set = 2, binding = 0) uniform texture2D t_diffuse;
layout(set = 2, binding = 1) uniform sampler s_diffuse;
layout(set = 2, binding = 2) uniform texture2D t_normal;
layout(set = 2, binding = 3) uniform sampler s_normal;

uint naga_div(uint lhs, uint rhs)
{
    return lhs / ((rhs == 0u) ? 1u : rhs);
}

void main()
{
    float _244 = 0.0;
    vec4 x12 = vec4(0.0);
    float v = 0.0;
    float _208 = 0.0;
    uvec2 loop_bound = uvec2(4294967295u);
    vec3 m = vec3(0.0);
    vec3 _318 = vec3(0.0);
    float a = 0.0;
    vec2 i1 = vec2(0.0);
    vec3 _172 = vec3(0.0);
    vec2 x = vec2(0.0);
    vec3 x_1 = vec3(0.0);
    float _282 = 0.0;
    vec4 x12_1 = vec4(0.0);
    vec2 p = vec2(0.0);
    float v_1 = 0.0;
    uint vert_index = 0u;
    float _246 = 0.0;
    vec3 m_1 = vec3(0.0);
    float a_1 = 0.0;
    vec3 _210 = vec3(0.0);
    uvec2 loop_bound_1 = uvec2(4294967295u);
    vec3 x_2 = vec3(0.0);
    float _320 = 0.0;
    uint i_1 = 0u;
    vec4 x12_2 = vec4(0.0);
    vec2 p_1 = vec2(0.0);
    float v_2 = 0.0;
    vec3 _162 = vec3(0.0);
    float _284 = 0.0;
    vec2 v_3 = vec2(0.0);
    vec3 m_2 = vec3(0.0);
    vec2 min_max_height = vec2(0.0);
    float a_2 = 0.0;
    uvec2 chunk_size = uvec2(0u);
    vec3 _248 = vec3(0.0);
    vec3 x_3 = vec3(0.0);
    uint i_2 = 0u;
    vec2 p_2 = vec2(0.0);
    uvec2 loop_bound_2 = uvec2(4294967295u);
    vec3 _200 = vec3(0.0);
    float _322 = 0.0;
    vec2 v_4 = vec2(0.0);
    vec3 m_3 = vec3(0.0);
    vec2 min_max_height_1 = vec2(0.0);
    float a_3 = 0.0;
    vec3 x_4 = vec3(0.0);
    vec3 _286 = vec3(0.0);
    vec2 i_3 = vec2(0.0);
    vec3 x_5 = vec3(0.0);
    vec2 p_3 = vec2(0.0);
    uint i_4 = 0u;
    ivec2 chunk_corner = ivec2(0);
    vec2 p_4 = vec2(0.0);
    vec3 _238 = vec3(0.0);
    vec2 v_5 = vec2(0.0);
    vec2 min_max_height_2 = vec2(0.0);
    uvec2 loop_bound_3 = uvec2(4294967295u);
    vec3 x_6 = vec3(0.0);
    vec3 _324 = vec3(0.0);
    vec2 i_5 = vec2(0.0);
    vec3 x_7 = vec3(0.0);
    vec2 p_5 = vec2(0.0);
    uint i_6 = 0u;
    vec3 _166 = vec3(0.0);
    vec2 p_6 = vec2(0.0);
    vec2 i1_1 = vec2(0.0);
    vec3 _276 = vec3(0.0);
    vec2 x_8 = vec2(0.0);
    vec2 v_6 = vec2(0.0);
    vec2 _126 = vec2(0.0);
    vec2 min_max_height_3 = vec2(0.0);
    vec3 x_9 = vec3(0.0);
    vec2 i_7 = vec2(0.0);
    vec2 p_7 = vec2(0.0);
    vec3 _204 = vec3(0.0);
    Vertex _326 = Vertex(vec3(0.0), vec3(0.0));
    vec2 i1_2 = vec2(0.0);
    vec3 _314 = vec3(0.0);
    vec2 x_10 = vec2(0.0);
    vec2 v_7 = vec2(0.0);
    float _168 = 0.0;
    vec2 min_max_height_4 = vec2(0.0);
    vec4 x12_3 = vec4(0.0);
    vec3 x_11 = vec3(0.0);
    float v_8 = 0.0;
    vec2 i_8 = vec2(0.0);
    vec2 p_8 = vec2(0.0);
    vec2 p_9 = vec2(0.0);
    vec3 _242 = vec3(0.0);
    vec2 i1_3 = vec2(0.0);
    vec2 x_12 = vec2(0.0);
    float _206 = 0.0;
    uvec2 loop_bound_4 = uvec2(4294967295u);
    vec4 x12_4 = vec4(0.0);
    vec3 x_13 = vec3(0.0);
    float v_9 = 0.0;
    vec2 i_9 = vec2(0.0);
    float _170 = 0.0;
    vec2 p_10 = vec2(0.0);
    vec3 m_4 = vec3(0.0);
    vec3 _280 = vec3(0.0);
    float a_4 = 0.0;
    vec2 i1_4 = vec2(0.0);
    vec2 min_max_height_5 = vec2(0.0);
    vec2 x_14 = vec2(0.0);
    vert_index = gl_GlobalInvocationID.x;
    chunk_size = chunk_data_1._m0.chunk_size;
    chunk_corner = chunk_data_1._m0.chunk_corner;
    float _345 = float(vert_index);
    float _348 = float(chunk_size.x + 1u);
    _126 = vec2(_345 - _348 * trunc(_345 / _348), float(naga_div(vert_index, chunk_size.x + 1u))) + vec2(chunk_corner);
    p_8 = _126;
    min_max_height_5 = chunk_data_1._m0.min_max_height;
    p = vec2(0.0);
    min_max_height = vec2(0.0);
    p_3 = vec2(0.0);
    x_8 = vec2(0.0);
    v_8 = 0.0;
    a_4 = 0.0;
    v_3 = vec2(0.0);
    i_3 = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_3 = vec4(0.0);
    m_4 = vec3(0.0);
    x_1 = vec3(0.0);
    _162 = vec3(0.0);
    x_4 = vec3(0.0);
    _166 = vec3(0.0);
    _168 = 0.0;
    _170 = 0.0;
    _172 = vec3(0.0);
    p_1 = vec2(0.0);
    min_max_height_1 = vec2(0.0);
    p_5 = vec2(0.0);
    x_10 = vec2(0.0);
    v_9 = 0.0;
    a = 0.0;
    i_1 = 0u;
    v_4 = vec2(0.0);
    i_5 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12_4 = vec4(0.0);
    m = vec3(0.0);
    x_2 = vec3(0.0);
    _200 = vec3(0.0);
    x_6 = vec3(0.0);
    _204 = vec3(0.0);
    _206 = 0.0;
    _208 = 0.0;
    _210 = vec3(0.0);
    p_2 = vec2(0.0);
    min_max_height_2 = vec2(0.0);
    p_7 = vec2(0.0);
    x_12 = vec2(0.0);
    v = 0.0;
    a_1 = 0.0;
    i_2 = 0u;
    v_5 = vec2(0.0);
    i_7 = vec2(0.0);
    i1_3 = vec2(0.0);
    x12 = vec4(0.0);
    m_1 = vec3(0.0);
    x_3 = vec3(0.0);
    _238 = vec3(0.0);
    x_9 = vec3(0.0);
    _242 = vec3(0.0);
    _244 = 0.0;
    _246 = 0.0;
    _248 = vec3(0.0);
    p_4 = vec2(0.0);
    min_max_height_3 = vec2(0.0);
    p_9 = vec2(0.0);
    x_14 = vec2(0.0);
    v_1 = 0.0;
    a_2 = 0.0;
    i_4 = 0u;
    v_6 = vec2(0.0);
    i_8 = vec2(0.0);
    i1_4 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_2 = vec3(0.0);
    x_5 = vec3(0.0);
    _276 = vec3(0.0);
    x_11 = vec3(0.0);
    _280 = vec3(0.0);
    _282 = 0.0;
    _284 = 0.0;
    _286 = vec3(0.0);
    p_6 = vec2(0.0);
    min_max_height_4 = vec2(0.0);
    p_10 = vec2(0.0);
    x = vec2(0.0);
    v_2 = 0.0;
    a_3 = 0.0;
    i_6 = 0u;
    v_7 = vec2(0.0);
    i_9 = vec2(0.0);
    i1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m_3 = vec3(0.0);
    x_7 = vec3(0.0);
    _314 = vec3(0.0);
    x_13 = vec3(0.0);
    _318 = vec3(0.0);
    _320 = 0.0;
    _322 = 0.0;
    _324 = vec3(0.0);
    p = p_8;
    min_max_height = min_max_height_5;
    p_3 = vec2(0.0);
    x_8 = vec2(0.0);
    v_8 = 0.0;
    a_4 = 0.0;
    v_3 = vec2(0.0);
    i_3 = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_3 = vec4(0.0);
    m_4 = vec3(0.0);
    x_1 = vec3(0.0);
    _162 = vec3(0.0);
    x_4 = vec3(0.0);
    _166 = vec3(0.0);
    _168 = 0.0;
    _170 = 0.0;
    p_3 = p;
    x_8 = vec2(0.0);
    v_8 = 0.0;
    a_4 = 0.5;
    v_3 = vec2(0.0);
    i_3 = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_3 = vec4(0.0);
    m_4 = vec3(0.0);
    x_1 = vec3(0.0);
    _162 = vec3(0.0);
    x_4 = vec3(0.0);
    _166 = vec3(0.0);
    _168 = 0.0;
    x_8 = p_3 * 0.00999999977648258209228515625;
    mat2 _379 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    uint i = 0u;
    for (;;)
    {
        uvec2 _386 = loop_bound_4;
        loop_bound_4 = _386 - uvec2(uint(_386.y == 0u), 1u);
        if (all(equal(_386, uvec2(0u))))
        {
            break;
        }
        if (!(i < 5u))
        {
            break;
        }
        v_3 = x_8;
        i_3 = vec2(0.0);
        i1_1 = vec2(0.0);
        x12_3 = vec4(0.0);
        m_4 = vec3(0.0);
        x_1 = vec3(0.0);
        _162 = vec3(0.0);
        x_4 = vec3(0.0);
        _166 = vec3(0.0);
        i_3 = floor(v_3 + vec2(dot(v_3, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _412 = i_3;
        vec2 _414 = i_3;
        vec2 _418 = (v_3 - _412) + vec2(dot(_414, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_1 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_418.x < _418.y));
        x12_3 = (_418.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_1, 0.0, 0.0);
        i_3 = i_3 - vec2(289.0) * trunc(i_3 / vec2(289.0));
        x_1 = vec3(i_3.y) + vec3(0.0, i1_1.y, 1.0);
        vec3 _442 = ((x_1 * 34.0) + vec3(1.0)) * x_1;
        _162 = _442 - vec3(289.0) * trunc(_442 / vec3(289.0));
        x_4 = (_162 + vec3(i_3.x)) + vec3(0.0, i1_1.x, 1.0);
        vec3 _456 = ((x_4 * 34.0) + vec3(1.0)) * x_4;
        _166 = _456 - vec3(289.0) * trunc(_456 / vec3(289.0));
        m_4 = max(vec3(0.5) - vec3(dot(_418, _418), dot(x12_3.xy, x12_3.xy), dot(x12_3.zw, x12_3.zw)), vec3(0.0));
        m_4 *= m_4;
        m_4 *= m_4;
        vec3 _483 = (fract(_166 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _485 = abs(_483) - vec3(0.5);
        vec3 _488 = _483 - floor(_483 + vec3(0.5));
        m_4 *= (vec3(1.792842864990234375) - (((_488 * _488) + (_485 * _485)) * 0.8537347316741943359375));
        _168 = 130.0 * dot(m_4, vec3((_488.x * _418.x) + (_485.x * _418.y), (_488.yz * x12_3.xz) + (_485.yz * x12_3.yw)));
        v_8 += (a_4 * _168);
        x_8 = ((_379 * x_8) * 2.0) + vec2(100.0);
        a_4 *= 0.5;
        i++;
        continue;
    }
    _170 = v_8;
    _172 = vec3(p.x, mix(min_max_height.x, min_max_height.y, _170), p.y);
    p_1 = p_8 + vec2(0.100000001490116119384765625, 0.0);
    min_max_height_1 = min_max_height_5;
    p_5 = vec2(0.0);
    x_10 = vec2(0.0);
    v_9 = 0.0;
    a = 0.0;
    i_1 = 0u;
    v_4 = vec2(0.0);
    i_5 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12_4 = vec4(0.0);
    m = vec3(0.0);
    x_2 = vec3(0.0);
    _200 = vec3(0.0);
    x_6 = vec3(0.0);
    _204 = vec3(0.0);
    _206 = 0.0;
    _208 = 0.0;
    p_5 = p_1;
    x_10 = vec2(0.0);
    v_9 = 0.0;
    a = 0.5;
    i_1 = 0u;
    v_4 = vec2(0.0);
    i_5 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12_4 = vec4(0.0);
    m = vec3(0.0);
    x_2 = vec3(0.0);
    _200 = vec3(0.0);
    x_6 = vec3(0.0);
    _204 = vec3(0.0);
    _206 = 0.0;
    x_10 = p_5 * 0.00999999977648258209228515625;
    mat2 _548 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _555 = loop_bound;
        loop_bound = _555 - uvec2(uint(_555.y == 0u), 1u);
        if (all(equal(_555, uvec2(0u))))
        {
            break;
        }
        if (!(i_1 < 5u))
        {
            break;
        }
        v_4 = x_10;
        i_5 = vec2(0.0);
        i1_2 = vec2(0.0);
        x12_4 = vec4(0.0);
        m = vec3(0.0);
        x_2 = vec3(0.0);
        _200 = vec3(0.0);
        x_6 = vec3(0.0);
        _204 = vec3(0.0);
        i_5 = floor(v_4 + vec2(dot(v_4, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _580 = i_5;
        vec2 _582 = i_5;
        vec2 _586 = (v_4 - _580) + vec2(dot(_582, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_2 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_586.x < _586.y));
        x12_4 = (_586.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_2, 0.0, 0.0);
        i_5 = i_5 - vec2(289.0) * trunc(i_5 / vec2(289.0));
        x_2 = vec3(i_5.y) + vec3(0.0, i1_2.y, 1.0);
        vec3 _610 = ((x_2 * 34.0) + vec3(1.0)) * x_2;
        _200 = _610 - vec3(289.0) * trunc(_610 / vec3(289.0));
        x_6 = (_200 + vec3(i_5.x)) + vec3(0.0, i1_2.x, 1.0);
        vec3 _624 = ((x_6 * 34.0) + vec3(1.0)) * x_6;
        _204 = _624 - vec3(289.0) * trunc(_624 / vec3(289.0));
        m = max(vec3(0.5) - vec3(dot(_586, _586), dot(x12_4.xy, x12_4.xy), dot(x12_4.zw, x12_4.zw)), vec3(0.0));
        m *= m;
        m *= m;
        vec3 _651 = (fract(_204 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _653 = abs(_651) - vec3(0.5);
        vec3 _656 = _651 - floor(_651 + vec3(0.5));
        m *= (vec3(1.792842864990234375) - (((_656 * _656) + (_653 * _653)) * 0.8537347316741943359375));
        _206 = 130.0 * dot(m, vec3((_656.x * _586.x) + (_653.x * _586.y), (_656.yz * x12_4.xz) + (_653.yz * x12_4.yw)));
        v_9 += (a * _206);
        x_10 = ((_548 * x_10) * 2.0) + vec2(100.0);
        a *= 0.5;
        i_1++;
        continue;
    }
    _208 = v_9;
    _210 = vec3(p_1.x, mix(min_max_height_1.x, min_max_height_1.y, _208), p_1.y);
    p_2 = p_8 + vec2(0.0, 0.100000001490116119384765625);
    min_max_height_2 = min_max_height_5;
    p_7 = vec2(0.0);
    x_12 = vec2(0.0);
    v = 0.0;
    a_1 = 0.0;
    i_2 = 0u;
    v_5 = vec2(0.0);
    i_7 = vec2(0.0);
    i1_3 = vec2(0.0);
    x12 = vec4(0.0);
    m_1 = vec3(0.0);
    x_3 = vec3(0.0);
    _238 = vec3(0.0);
    x_9 = vec3(0.0);
    _242 = vec3(0.0);
    _244 = 0.0;
    _246 = 0.0;
    p_7 = p_2;
    x_12 = vec2(0.0);
    v = 0.0;
    a_1 = 0.5;
    i_2 = 0u;
    v_5 = vec2(0.0);
    i_7 = vec2(0.0);
    i1_3 = vec2(0.0);
    x12 = vec4(0.0);
    m_1 = vec3(0.0);
    x_3 = vec3(0.0);
    _238 = vec3(0.0);
    x_9 = vec3(0.0);
    _242 = vec3(0.0);
    _244 = 0.0;
    x_12 = p_7 * 0.00999999977648258209228515625;
    mat2 _717 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _724 = loop_bound_1;
        loop_bound_1 = _724 - uvec2(uint(_724.y == 0u), 1u);
        if (all(equal(_724, uvec2(0u))))
        {
            break;
        }
        if (!(i_2 < 5u))
        {
            break;
        }
        v_5 = x_12;
        i_7 = vec2(0.0);
        i1_3 = vec2(0.0);
        x12 = vec4(0.0);
        m_1 = vec3(0.0);
        x_3 = vec3(0.0);
        _238 = vec3(0.0);
        x_9 = vec3(0.0);
        _242 = vec3(0.0);
        i_7 = floor(v_5 + vec2(dot(v_5, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _749 = i_7;
        vec2 _751 = i_7;
        vec2 _755 = (v_5 - _749) + vec2(dot(_751, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_3 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_755.x < _755.y));
        x12 = (_755.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_3, 0.0, 0.0);
        i_7 = i_7 - vec2(289.0) * trunc(i_7 / vec2(289.0));
        x_3 = vec3(i_7.y) + vec3(0.0, i1_3.y, 1.0);
        vec3 _779 = ((x_3 * 34.0) + vec3(1.0)) * x_3;
        _238 = _779 - vec3(289.0) * trunc(_779 / vec3(289.0));
        x_9 = (_238 + vec3(i_7.x)) + vec3(0.0, i1_3.x, 1.0);
        vec3 _793 = ((x_9 * 34.0) + vec3(1.0)) * x_9;
        _242 = _793 - vec3(289.0) * trunc(_793 / vec3(289.0));
        m_1 = max(vec3(0.5) - vec3(dot(_755, _755), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), vec3(0.0));
        m_1 *= m_1;
        m_1 *= m_1;
        vec3 _820 = (fract(_242 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _822 = abs(_820) - vec3(0.5);
        vec3 _825 = _820 - floor(_820 + vec3(0.5));
        m_1 *= (vec3(1.792842864990234375) - (((_825 * _825) + (_822 * _822)) * 0.8537347316741943359375));
        _244 = 130.0 * dot(m_1, vec3((_825.x * _755.x) + (_822.x * _755.y), (_825.yz * x12.xz) + (_822.yz * x12.yw)));
        v += (a_1 * _244);
        x_12 = ((_717 * x_12) * 2.0) + vec2(100.0);
        a_1 *= 0.5;
        i_2++;
        continue;
    }
    _246 = v;
    _248 = vec3(p_2.x, mix(min_max_height_2.x, min_max_height_2.y, _246), p_2.y);
    p_4 = p_8 + vec2(-0.100000001490116119384765625, 0.0);
    min_max_height_3 = min_max_height_5;
    p_9 = vec2(0.0);
    x_14 = vec2(0.0);
    v_1 = 0.0;
    a_2 = 0.0;
    i_4 = 0u;
    v_6 = vec2(0.0);
    i_8 = vec2(0.0);
    i1_4 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_2 = vec3(0.0);
    x_5 = vec3(0.0);
    _276 = vec3(0.0);
    x_11 = vec3(0.0);
    _280 = vec3(0.0);
    _282 = 0.0;
    _284 = 0.0;
    p_9 = p_4;
    x_14 = vec2(0.0);
    v_1 = 0.0;
    a_2 = 0.5;
    i_4 = 0u;
    v_6 = vec2(0.0);
    i_8 = vec2(0.0);
    i1_4 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_2 = vec3(0.0);
    x_5 = vec3(0.0);
    _276 = vec3(0.0);
    x_11 = vec3(0.0);
    _280 = vec3(0.0);
    _282 = 0.0;
    x_14 = p_9 * 0.00999999977648258209228515625;
    mat2 _886 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _893 = loop_bound_2;
        loop_bound_2 = _893 - uvec2(uint(_893.y == 0u), 1u);
        if (all(equal(_893, uvec2(0u))))
        {
            break;
        }
        if (!(i_4 < 5u))
        {
            break;
        }
        v_6 = x_14;
        i_8 = vec2(0.0);
        i1_4 = vec2(0.0);
        x12_1 = vec4(0.0);
        m_2 = vec3(0.0);
        x_5 = vec3(0.0);
        _276 = vec3(0.0);
        x_11 = vec3(0.0);
        _280 = vec3(0.0);
        i_8 = floor(v_6 + vec2(dot(v_6, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _918 = i_8;
        vec2 _920 = i_8;
        vec2 _924 = (v_6 - _918) + vec2(dot(_920, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_4 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_924.x < _924.y));
        x12_1 = (_924.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_4, 0.0, 0.0);
        i_8 = i_8 - vec2(289.0) * trunc(i_8 / vec2(289.0));
        x_5 = vec3(i_8.y) + vec3(0.0, i1_4.y, 1.0);
        vec3 _948 = ((x_5 * 34.0) + vec3(1.0)) * x_5;
        _276 = _948 - vec3(289.0) * trunc(_948 / vec3(289.0));
        x_11 = (_276 + vec3(i_8.x)) + vec3(0.0, i1_4.x, 1.0);
        vec3 _962 = ((x_11 * 34.0) + vec3(1.0)) * x_11;
        _280 = _962 - vec3(289.0) * trunc(_962 / vec3(289.0));
        m_2 = max(vec3(0.5) - vec3(dot(_924, _924), dot(x12_1.xy, x12_1.xy), dot(x12_1.zw, x12_1.zw)), vec3(0.0));
        m_2 *= m_2;
        m_2 *= m_2;
        vec3 _989 = (fract(_280 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _991 = abs(_989) - vec3(0.5);
        vec3 _994 = _989 - floor(_989 + vec3(0.5));
        m_2 *= (vec3(1.792842864990234375) - (((_994 * _994) + (_991 * _991)) * 0.8537347316741943359375));
        _282 = 130.0 * dot(m_2, vec3((_994.x * _924.x) + (_991.x * _924.y), (_994.yz * x12_1.xz) + (_991.yz * x12_1.yw)));
        v_1 += (a_2 * _282);
        x_14 = ((_886 * x_14) * 2.0) + vec2(100.0);
        a_2 *= 0.5;
        i_4++;
        continue;
    }
    _284 = v_1;
    _286 = vec3(p_4.x, mix(min_max_height_3.x, min_max_height_3.y, _284), p_4.y);
    p_6 = p_8 + vec2(0.0, -0.100000001490116119384765625);
    min_max_height_4 = min_max_height_5;
    p_10 = vec2(0.0);
    x = vec2(0.0);
    v_2 = 0.0;
    a_3 = 0.0;
    i_6 = 0u;
    v_7 = vec2(0.0);
    i_9 = vec2(0.0);
    i1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m_3 = vec3(0.0);
    x_7 = vec3(0.0);
    _314 = vec3(0.0);
    x_13 = vec3(0.0);
    _318 = vec3(0.0);
    _320 = 0.0;
    _322 = 0.0;
    p_10 = p_6;
    x = vec2(0.0);
    v_2 = 0.0;
    a_3 = 0.5;
    i_6 = 0u;
    v_7 = vec2(0.0);
    i_9 = vec2(0.0);
    i1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m_3 = vec3(0.0);
    x_7 = vec3(0.0);
    _314 = vec3(0.0);
    x_13 = vec3(0.0);
    _318 = vec3(0.0);
    _320 = 0.0;
    x = p_10 * 0.00999999977648258209228515625;
    mat2 _1055 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _1062 = loop_bound_3;
        loop_bound_3 = _1062 - uvec2(uint(_1062.y == 0u), 1u);
        if (all(equal(_1062, uvec2(0u))))
        {
            break;
        }
        if (!(i_6 < 5u))
        {
            break;
        }
        v_7 = x;
        i_9 = vec2(0.0);
        i1 = vec2(0.0);
        x12_2 = vec4(0.0);
        m_3 = vec3(0.0);
        x_7 = vec3(0.0);
        _314 = vec3(0.0);
        x_13 = vec3(0.0);
        _318 = vec3(0.0);
        i_9 = floor(v_7 + vec2(dot(v_7, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _1087 = i_9;
        vec2 _1089 = i_9;
        vec2 _1093 = (v_7 - _1087) + vec2(dot(_1089, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_1093.x < _1093.y));
        x12_2 = (_1093.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1, 0.0, 0.0);
        i_9 = i_9 - vec2(289.0) * trunc(i_9 / vec2(289.0));
        x_7 = vec3(i_9.y) + vec3(0.0, i1.y, 1.0);
        vec3 _1117 = ((x_7 * 34.0) + vec3(1.0)) * x_7;
        _314 = _1117 - vec3(289.0) * trunc(_1117 / vec3(289.0));
        x_13 = (_314 + vec3(i_9.x)) + vec3(0.0, i1.x, 1.0);
        vec3 _1131 = ((x_13 * 34.0) + vec3(1.0)) * x_13;
        _318 = _1131 - vec3(289.0) * trunc(_1131 / vec3(289.0));
        m_3 = max(vec3(0.5) - vec3(dot(_1093, _1093), dot(x12_2.xy, x12_2.xy), dot(x12_2.zw, x12_2.zw)), vec3(0.0));
        m_3 *= m_3;
        m_3 *= m_3;
        vec3 _1158 = (fract(_318 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _1160 = abs(_1158) - vec3(0.5);
        vec3 _1163 = _1158 - floor(_1158 + vec3(0.5));
        m_3 *= (vec3(1.792842864990234375) - (((_1163 * _1163) + (_1160 * _1160)) * 0.8537347316741943359375));
        _320 = 130.0 * dot(m_3, vec3((_1163.x * _1093.x) + (_1160.x * _1093.y), (_1163.yz * x12_2.xz) + (_1160.yz * x12_2.yw)));
        v_2 += (a_3 * _320);
        x = ((_1055 * x) * 2.0) + vec2(100.0);
        a_3 *= 0.5;
        i_6++;
        continue;
    }
    _322 = v_2;
    _324 = vec3(p_6.x, mix(min_max_height_4.x, min_max_height_4.y, _322), p_6.y);
    _326 = Vertex(_172, (normalize(cross(_248 - _172, _210 - _172)) + normalize(cross(_324 - _172, _286 - _172))) * 0.5);
    vertices.data[gl_GlobalInvocationID.x] = _326;
    uint _1219 = gl_GlobalInvocationID.x * 6u;
    if (_1219 >= ((chunk_data_1._m0.chunk_size.x * chunk_data_1._m0.chunk_size.y) * 6u))
    {
        return;
    }
    uint _1234 = gl_GlobalInvocationID.x + naga_div(gl_GlobalInvocationID.x, chunk_data_1._m0.chunk_size.x);
    uint _1239 = (_1234 + chunk_data_1._m0.chunk_size.x) + 1u;
    uint _1240 = _1239 + 1u;
    indices.data[_1219] = _1234;
    indices.data[_1219 + 1u] = _1239;
    indices.data[_1219 + 2u] = _1240;
    indices.data[_1219 + 3u] = _1234;
    indices.data[_1219 + 4u] = _1240;
    indices.data[_1219 + 5u] = _1234 + 1u;
}


//////////////////////////////////////////////
// Entry point: "gen_terrain_vertex" (vert) //
//////////////////////////////////////////////
#version 460

struct ChunkData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
};

struct Vertex
{
    vec3 position;
    vec3 normal;
};

struct GenData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
    uint texture_size;
    uint start_index;
};

struct GenVertexOutput
{
    uint index;
    vec4 position;
    vec2 uv;
};

struct GenFragmentOutput
{
    uint vert_component;
    uint index;
};

struct Camera
{
    vec4 view_pos;
    mat4 view_proj;
};

struct Light
{
    vec3 position;
    vec3 color;
};

struct VertexOutput
{
    vec4 clip_position;
    vec3 normal;
    vec3 world_pos;
};

layout(set = 0, binding = 0, std140) uniform chunk_data
{
    ChunkData _m0;
} chunk_data_1;

layout(set = 0, binding = 1, std430) buffer VertexBuffer
{
    Vertex data[];
} vertices;

layout(set = 0, binding = 2, std430) buffer IndexBuffer
{
    uint data[];
} indices;

layout(set = 0, binding = 0, std140) uniform gen_data
{
    GenData _m0;
} gen_data_1;

layout(set = 0, binding = 0, std140) uniform camera
{
    Camera _m0;
} camera_1;

layout(set = 1, binding = 0, std140) uniform light
{
    Light _m0;
} light_1;

layout(set = 2, binding = 0) uniform texture2D t_diffuse;
layout(set = 2, binding = 1) uniform sampler s_diffuse;
layout(set = 2, binding = 2) uniform texture2D t_normal;
layout(set = 2, binding = 3) uniform sampler s_normal;

layout(location = 0) flat out uint index;
layout(location = 1) out vec2 uv;

uint naga_div(uint lhs, uint rhs)
{
    return lhs / ((rhs == 0u) ? 1u : rhs);
}

uint naga_mod(uint lhs, uint rhs)
{
    return lhs % ((rhs == 0u) ? 1u : rhs);
}

void main()
{
    vec2 _1285 = vec2(float(naga_mod(naga_div(uint(gl_VertexIndex) + 2u, 3u), 2u)), float(naga_mod(naga_div(uint(gl_VertexIndex) + 1u, 3u), 2u)));
    GenVertexOutput _1306 = GenVertexOutput(uint(clamp((_1285.x * float(gen_data_1._m0.texture_size)) + (_1285.y * float(gen_data_1._m0.texture_size)), 0.0, 4294967040.0)) + gen_data_1._m0.start_index, vec4(vec2(-1.0) + (_1285 * 2.0), 0.0, 1.0), _1285);
    index = _1306.index;
    gl_Position = _1306.position;
    uv = _1306.uv;
}


////////////////////////////////////////////////
// Entry point: "gen_terrain_fragment" (frag) //
////////////////////////////////////////////////
#version 460

struct ChunkData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
};

struct Vertex
{
    vec3 position;
    vec3 normal;
};

struct GenData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
    uint texture_size;
    uint start_index;
};

struct GenVertexOutput
{
    uint index;
    vec4 position;
    vec2 uv;
};

struct GenFragmentOutput
{
    uint vert_component;
    uint index;
};

struct Camera
{
    vec4 view_pos;
    mat4 view_proj;
};

struct Light
{
    vec3 position;
    vec3 color;
};

struct VertexOutput
{
    vec4 clip_position;
    vec3 normal;
    vec3 world_pos;
};

layout(set = 0, binding = 0, std140) uniform chunk_data
{
    ChunkData _m0;
} chunk_data_1;

layout(set = 0, binding = 1, std430) buffer VertexBuffer
{
    Vertex data[];
} vertices;

layout(set = 0, binding = 2, std430) buffer IndexBuffer
{
    uint data[];
} indices;

layout(set = 0, binding = 0, std140) uniform gen_data
{
    GenData _m0;
} gen_data_1;

layout(set = 0, binding = 0, std140) uniform camera
{
    Camera _m0;
} camera_1;

layout(set = 1, binding = 0, std140) uniform light
{
    Light _m0;
} light_1;

layout(set = 2, binding = 0) uniform texture2D t_diffuse;
layout(set = 2, binding = 1) uniform sampler s_diffuse;
layout(set = 2, binding = 2) uniform texture2D t_normal;
layout(set = 2, binding = 3) uniform sampler s_normal;

layout(location = 0) flat in uint index;
layout(location = 1) in vec2 uv;
layout(location = 0) out uint vert_component;
layout(location = 1) out uint index_1;

uint naga_mod(uint lhs, uint rhs)
{
    return lhs % ((rhs == 0u) ? 1u : rhs);
}

uint naga_div(uint lhs, uint rhs)
{
    return lhs / ((rhs == 0u) ? 1u : rhs);
}

void main()
{
    vec3 x = vec3(0.0);
    vec2 i = vec2(0.0);
    vec2 p = vec2(0.0);
    vec3 _1407 = vec3(0.0);
    Vertex _1529 = Vertex(vec3(0.0), vec3(0.0));
    vec2 i1 = vec2(0.0);
    vec3 _1517 = vec3(0.0);
    vec2 x_1 = vec2(0.0);
    vec2 v = vec2(0.0);
    float _1371 = 0.0;
    vec2 min_max_height = vec2(0.0);
    vec4 x12 = vec4(0.0);
    vec3 x_2 = vec3(0.0);
    float v_1 = 0.0;
    vec2 i_1 = vec2(0.0);
    vec2 p_1 = vec2(0.0);
    vec2 p_2 = vec2(0.0);
    float vert_component_1 = 0.0;
    vec3 _1445 = vec3(0.0);
    vec2 i1_1 = vec2(0.0);
    vec2 x_3 = vec2(0.0);
    float _1409 = 0.0;
    uvec2 loop_bound = uvec2(4294967295u);
    vec4 x12_1 = vec4(0.0);
    vec3 x_4 = vec3(0.0);
    float v_2 = 0.0;
    vec2 i_2 = vec2(0.0);
    float _1373 = 0.0;
    vec2 p_3 = vec2(0.0);
    vec3 m = vec3(0.0);
    vec3 _1483 = vec3(0.0);
    float a = 0.0;
    vec2 i1_2 = vec2(0.0);
    vec2 min_max_height_1 = vec2(0.0);
    vec2 x_5 = vec2(0.0);
    uint index_2 = 0u;
    float _1447 = 0.0;
    vec4 x12_2 = vec4(0.0);
    float v_3 = 0.0;
    float _1411 = 0.0;
    uvec2 loop_bound_1 = uvec2(4294967295u);
    vec3 m_1 = vec3(0.0);
    vec3 _1521 = vec3(0.0);
    float a_1 = 0.0;
    vec2 i1_3 = vec2(0.0);
    vec3 _1375 = vec3(0.0);
    vec2 x_6 = vec2(0.0);
    vec3 x_7 = vec3(0.0);
    float _1485 = 0.0;
    vec4 x12_3 = vec4(0.0);
    vec2 p_4 = vec2(0.0);
    float v_4 = 0.0;
    uint vert_index = 0u;
    float _1449 = 0.0;
    vec3 m_2 = vec3(0.0);
    float a_2 = 0.0;
    vec3 _1413 = vec3(0.0);
    uvec2 loop_bound_2 = uvec2(4294967295u);
    vec3 x_8 = vec3(0.0);
    float _1523 = 0.0;
    uint i_4 = 0u;
    vec4 x12_4 = vec4(0.0);
    vec2 p_5 = vec2(0.0);
    float v_5 = 0.0;
    vec3 _1365 = vec3(0.0);
    float _1487 = 0.0;
    vec2 v_6 = vec2(0.0);
    vec3 m_3 = vec3(0.0);
    vec2 min_max_height_2 = vec2(0.0);
    float a_3 = 0.0;
    uvec2 chunk_size = uvec2(0u);
    vec3 _1451 = vec3(0.0);
    vec3 x_9 = vec3(0.0);
    uint i_5 = 0u;
    vec2 p_6 = vec2(0.0);
    uvec2 loop_bound_3 = uvec2(4294967295u);
    vec3 _1403 = vec3(0.0);
    float _1525 = 0.0;
    vec2 v_7 = vec2(0.0);
    vec3 m_4 = vec3(0.0);
    vec2 min_max_height_3 = vec2(0.0);
    float a_4 = 0.0;
    vec3 x_10 = vec3(0.0);
    vec3 _1489 = vec3(0.0);
    vec2 i_6 = vec2(0.0);
    vec3 x_11 = vec3(0.0);
    vec2 p_7 = vec2(0.0);
    uint i_7 = 0u;
    ivec2 chunk_corner = ivec2(0);
    vec2 p_8 = vec2(0.0);
    vec3 _1441 = vec3(0.0);
    vec2 v_8 = vec2(0.0);
    vec2 min_max_height_4 = vec2(0.0);
    uvec2 loop_bound_4 = uvec2(4294967295u);
    vec3 x_12 = vec3(0.0);
    vec3 _1527 = vec3(0.0);
    vec2 i_8 = vec2(0.0);
    vec3 x_13 = vec3(0.0);
    vec2 p_9 = vec2(0.0);
    uint i_9 = 0u;
    vec3 _1369 = vec3(0.0);
    vec2 p_10 = vec2(0.0);
    vec2 i1_4 = vec2(0.0);
    vec3 _1479 = vec3(0.0);
    vec2 x_14 = vec2(0.0);
    vec2 v_9 = vec2(0.0);
    vec2 _1333 = vec2(0.0);
    vec2 min_max_height_5 = vec2(0.0);
    GenVertexOutput _1311 = GenVertexOutput(index, gl_FragCoord, uv);
    uint _1557 = uint(clamp((_1311.uv.x * float(gen_data_1._m0.texture_size)) + (_1311.uv.y * float(gen_data_1._m0.texture_size * gen_data_1._m0.texture_size)), 0.0, 4294967040.0)) + gen_data_1._m0.start_index;
    uint _1562 = uint(clamp(floor(float(_1557) / 6.0), 0.0, 4294967040.0));
    uint _1563 = naga_mod(_1557, 6u);
    vert_index = _1562;
    chunk_size = gen_data_1._m0.chunk_size;
    chunk_corner = gen_data_1._m0.chunk_corner;
    float _1571 = float(vert_index);
    float _1574 = float(chunk_size.x + 1u);
    _1333 = vec2(_1571 - _1574 * trunc(_1571 / _1574), float(naga_div(vert_index, chunk_size.x + 1u))) + vec2(chunk_corner);
    p_1 = _1333;
    min_max_height_1 = gen_data_1._m0.min_max_height;
    p_4 = vec2(0.0);
    min_max_height_2 = vec2(0.0);
    p_7 = vec2(0.0);
    x_14 = vec2(0.0);
    v_1 = 0.0;
    a = 0.0;
    v_6 = vec2(0.0);
    i_6 = vec2(0.0);
    i1_4 = vec2(0.0);
    x12 = vec4(0.0);
    m = vec3(0.0);
    x_7 = vec3(0.0);
    _1365 = vec3(0.0);
    x_10 = vec3(0.0);
    _1369 = vec3(0.0);
    _1371 = 0.0;
    _1373 = 0.0;
    _1375 = vec3(0.0);
    p_5 = vec2(0.0);
    min_max_height_3 = vec2(0.0);
    p_9 = vec2(0.0);
    x_1 = vec2(0.0);
    v_2 = 0.0;
    a_1 = 0.0;
    i_4 = 0u;
    v_7 = vec2(0.0);
    i_8 = vec2(0.0);
    i1 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_1 = vec3(0.0);
    x_8 = vec3(0.0);
    _1403 = vec3(0.0);
    x_12 = vec3(0.0);
    _1407 = vec3(0.0);
    _1409 = 0.0;
    _1411 = 0.0;
    _1413 = vec3(0.0);
    p_6 = vec2(0.0);
    min_max_height_4 = vec2(0.0);
    p = vec2(0.0);
    x_3 = vec2(0.0);
    v_3 = 0.0;
    a_2 = 0.0;
    i_5 = 0u;
    v_8 = vec2(0.0);
    i = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m_2 = vec3(0.0);
    x_9 = vec3(0.0);
    _1441 = vec3(0.0);
    x = vec3(0.0);
    _1445 = vec3(0.0);
    _1447 = 0.0;
    _1449 = 0.0;
    _1451 = vec3(0.0);
    p_8 = vec2(0.0);
    min_max_height_5 = vec2(0.0);
    p_2 = vec2(0.0);
    x_5 = vec2(0.0);
    v_4 = 0.0;
    a_3 = 0.0;
    i_7 = 0u;
    v_9 = vec2(0.0);
    i_1 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12_3 = vec4(0.0);
    m_3 = vec3(0.0);
    x_11 = vec3(0.0);
    _1479 = vec3(0.0);
    x_2 = vec3(0.0);
    _1483 = vec3(0.0);
    _1485 = 0.0;
    _1487 = 0.0;
    _1489 = vec3(0.0);
    p_10 = vec2(0.0);
    min_max_height = vec2(0.0);
    p_3 = vec2(0.0);
    x_6 = vec2(0.0);
    v_5 = 0.0;
    a_4 = 0.0;
    i_9 = 0u;
    v = vec2(0.0);
    i_2 = vec2(0.0);
    i1_3 = vec2(0.0);
    x12_4 = vec4(0.0);
    m_4 = vec3(0.0);
    x_13 = vec3(0.0);
    _1517 = vec3(0.0);
    x_4 = vec3(0.0);
    _1521 = vec3(0.0);
    _1523 = 0.0;
    _1525 = 0.0;
    _1527 = vec3(0.0);
    p_4 = p_1;
    min_max_height_2 = min_max_height_1;
    p_7 = vec2(0.0);
    x_14 = vec2(0.0);
    v_1 = 0.0;
    a = 0.0;
    v_6 = vec2(0.0);
    i_6 = vec2(0.0);
    i1_4 = vec2(0.0);
    x12 = vec4(0.0);
    m = vec3(0.0);
    x_7 = vec3(0.0);
    _1365 = vec3(0.0);
    x_10 = vec3(0.0);
    _1369 = vec3(0.0);
    _1371 = 0.0;
    _1373 = 0.0;
    p_7 = p_4;
    x_14 = vec2(0.0);
    v_1 = 0.0;
    a = 0.5;
    v_6 = vec2(0.0);
    i_6 = vec2(0.0);
    i1_4 = vec2(0.0);
    x12 = vec4(0.0);
    m = vec3(0.0);
    x_7 = vec3(0.0);
    _1365 = vec3(0.0);
    x_10 = vec3(0.0);
    _1369 = vec3(0.0);
    _1371 = 0.0;
    x_14 = p_7 * 0.00999999977648258209228515625;
    mat2 _1602 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    uint i_3 = 0u;
    for (;;)
    {
        uvec2 _1609 = loop_bound;
        loop_bound = _1609 - uvec2(uint(_1609.y == 0u), 1u);
        if (all(equal(_1609, uvec2(0u))))
        {
            break;
        }
        if (!(i_3 < 5u))
        {
            break;
        }
        v_6 = x_14;
        i_6 = vec2(0.0);
        i1_4 = vec2(0.0);
        x12 = vec4(0.0);
        m = vec3(0.0);
        x_7 = vec3(0.0);
        _1365 = vec3(0.0);
        x_10 = vec3(0.0);
        _1369 = vec3(0.0);
        i_6 = floor(v_6 + vec2(dot(v_6, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _1634 = i_6;
        vec2 _1636 = i_6;
        vec2 _1640 = (v_6 - _1634) + vec2(dot(_1636, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_4 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_1640.x < _1640.y));
        x12 = (_1640.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_4, 0.0, 0.0);
        i_6 = i_6 - vec2(289.0) * trunc(i_6 / vec2(289.0));
        x_7 = vec3(i_6.y) + vec3(0.0, i1_4.y, 1.0);
        vec3 _1664 = ((x_7 * 34.0) + vec3(1.0)) * x_7;
        _1365 = _1664 - vec3(289.0) * trunc(_1664 / vec3(289.0));
        x_10 = (_1365 + vec3(i_6.x)) + vec3(0.0, i1_4.x, 1.0);
        vec3 _1678 = ((x_10 * 34.0) + vec3(1.0)) * x_10;
        _1369 = _1678 - vec3(289.0) * trunc(_1678 / vec3(289.0));
        m = max(vec3(0.5) - vec3(dot(_1640, _1640), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), vec3(0.0));
        m *= m;
        m *= m;
        vec3 _1705 = (fract(_1369 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _1707 = abs(_1705) - vec3(0.5);
        vec3 _1710 = _1705 - floor(_1705 + vec3(0.5));
        m *= (vec3(1.792842864990234375) - (((_1710 * _1710) + (_1707 * _1707)) * 0.8537347316741943359375));
        _1371 = 130.0 * dot(m, vec3((_1710.x * _1640.x) + (_1707.x * _1640.y), (_1710.yz * x12.xz) + (_1707.yz * x12.yw)));
        v_1 += (a * _1371);
        x_14 = ((_1602 * x_14) * 2.0) + vec2(100.0);
        a *= 0.5;
        i_3++;
        continue;
    }
    _1373 = v_1;
    _1375 = vec3(p_4.x, mix(min_max_height_2.x, min_max_height_2.y, _1373), p_4.y);
    p_5 = p_1 + vec2(0.100000001490116119384765625, 0.0);
    min_max_height_3 = min_max_height_1;
    p_9 = vec2(0.0);
    x_1 = vec2(0.0);
    v_2 = 0.0;
    a_1 = 0.0;
    i_4 = 0u;
    v_7 = vec2(0.0);
    i_8 = vec2(0.0);
    i1 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_1 = vec3(0.0);
    x_8 = vec3(0.0);
    _1403 = vec3(0.0);
    x_12 = vec3(0.0);
    _1407 = vec3(0.0);
    _1409 = 0.0;
    _1411 = 0.0;
    p_9 = p_5;
    x_1 = vec2(0.0);
    v_2 = 0.0;
    a_1 = 0.5;
    i_4 = 0u;
    v_7 = vec2(0.0);
    i_8 = vec2(0.0);
    i1 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_1 = vec3(0.0);
    x_8 = vec3(0.0);
    _1403 = vec3(0.0);
    x_12 = vec3(0.0);
    _1407 = vec3(0.0);
    _1409 = 0.0;
    x_1 = p_9 * 0.00999999977648258209228515625;
    mat2 _1770 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _1777 = loop_bound_1;
        loop_bound_1 = _1777 - uvec2(uint(_1777.y == 0u), 1u);
        if (all(equal(_1777, uvec2(0u))))
        {
            break;
        }
        if (!(i_4 < 5u))
        {
            break;
        }
        v_7 = x_1;
        i_8 = vec2(0.0);
        i1 = vec2(0.0);
        x12_1 = vec4(0.0);
        m_1 = vec3(0.0);
        x_8 = vec3(0.0);
        _1403 = vec3(0.0);
        x_12 = vec3(0.0);
        _1407 = vec3(0.0);
        i_8 = floor(v_7 + vec2(dot(v_7, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _1802 = i_8;
        vec2 _1804 = i_8;
        vec2 _1808 = (v_7 - _1802) + vec2(dot(_1804, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_1808.x < _1808.y));
        x12_1 = (_1808.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1, 0.0, 0.0);
        i_8 = i_8 - vec2(289.0) * trunc(i_8 / vec2(289.0));
        x_8 = vec3(i_8.y) + vec3(0.0, i1.y, 1.0);
        vec3 _1832 = ((x_8 * 34.0) + vec3(1.0)) * x_8;
        _1403 = _1832 - vec3(289.0) * trunc(_1832 / vec3(289.0));
        x_12 = (_1403 + vec3(i_8.x)) + vec3(0.0, i1.x, 1.0);
        vec3 _1846 = ((x_12 * 34.0) + vec3(1.0)) * x_12;
        _1407 = _1846 - vec3(289.0) * trunc(_1846 / vec3(289.0));
        m_1 = max(vec3(0.5) - vec3(dot(_1808, _1808), dot(x12_1.xy, x12_1.xy), dot(x12_1.zw, x12_1.zw)), vec3(0.0));
        m_1 *= m_1;
        m_1 *= m_1;
        vec3 _1873 = (fract(_1407 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _1875 = abs(_1873) - vec3(0.5);
        vec3 _1878 = _1873 - floor(_1873 + vec3(0.5));
        m_1 *= (vec3(1.792842864990234375) - (((_1878 * _1878) + (_1875 * _1875)) * 0.8537347316741943359375));
        _1409 = 130.0 * dot(m_1, vec3((_1878.x * _1808.x) + (_1875.x * _1808.y), (_1878.yz * x12_1.xz) + (_1875.yz * x12_1.yw)));
        v_2 += (a_1 * _1409);
        x_1 = ((_1770 * x_1) * 2.0) + vec2(100.0);
        a_1 *= 0.5;
        i_4++;
        continue;
    }
    _1411 = v_2;
    _1413 = vec3(p_5.x, mix(min_max_height_3.x, min_max_height_3.y, _1411), p_5.y);
    p_6 = p_1 + vec2(0.0, 0.100000001490116119384765625);
    min_max_height_4 = min_max_height_1;
    p = vec2(0.0);
    x_3 = vec2(0.0);
    v_3 = 0.0;
    a_2 = 0.0;
    i_5 = 0u;
    v_8 = vec2(0.0);
    i = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m_2 = vec3(0.0);
    x_9 = vec3(0.0);
    _1441 = vec3(0.0);
    x = vec3(0.0);
    _1445 = vec3(0.0);
    _1447 = 0.0;
    _1449 = 0.0;
    p = p_6;
    x_3 = vec2(0.0);
    v_3 = 0.0;
    a_2 = 0.5;
    i_5 = 0u;
    v_8 = vec2(0.0);
    i = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m_2 = vec3(0.0);
    x_9 = vec3(0.0);
    _1441 = vec3(0.0);
    x = vec3(0.0);
    _1445 = vec3(0.0);
    _1447 = 0.0;
    x_3 = p * 0.00999999977648258209228515625;
    mat2 _1939 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _1946 = loop_bound_2;
        loop_bound_2 = _1946 - uvec2(uint(_1946.y == 0u), 1u);
        if (all(equal(_1946, uvec2(0u))))
        {
            break;
        }
        if (!(i_5 < 5u))
        {
            break;
        }
        v_8 = x_3;
        i = vec2(0.0);
        i1_1 = vec2(0.0);
        x12_2 = vec4(0.0);
        m_2 = vec3(0.0);
        x_9 = vec3(0.0);
        _1441 = vec3(0.0);
        x = vec3(0.0);
        _1445 = vec3(0.0);
        i = floor(v_8 + vec2(dot(v_8, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _1971 = i;
        vec2 _1973 = i;
        vec2 _1977 = (v_8 - _1971) + vec2(dot(_1973, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_1 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_1977.x < _1977.y));
        x12_2 = (_1977.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_1, 0.0, 0.0);
        i = i - vec2(289.0) * trunc(i / vec2(289.0));
        x_9 = vec3(i.y) + vec3(0.0, i1_1.y, 1.0);
        vec3 _2001 = ((x_9 * 34.0) + vec3(1.0)) * x_9;
        _1441 = _2001 - vec3(289.0) * trunc(_2001 / vec3(289.0));
        x = (_1441 + vec3(i.x)) + vec3(0.0, i1_1.x, 1.0);
        vec3 _2015 = ((x * 34.0) + vec3(1.0)) * x;
        _1445 = _2015 - vec3(289.0) * trunc(_2015 / vec3(289.0));
        m_2 = max(vec3(0.5) - vec3(dot(_1977, _1977), dot(x12_2.xy, x12_2.xy), dot(x12_2.zw, x12_2.zw)), vec3(0.0));
        m_2 *= m_2;
        m_2 *= m_2;
        vec3 _2042 = (fract(_1445 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _2044 = abs(_2042) - vec3(0.5);
        vec3 _2047 = _2042 - floor(_2042 + vec3(0.5));
        m_2 *= (vec3(1.792842864990234375) - (((_2047 * _2047) + (_2044 * _2044)) * 0.8537347316741943359375));
        _1447 = 130.0 * dot(m_2, vec3((_2047.x * _1977.x) + (_2044.x * _1977.y), (_2047.yz * x12_2.xz) + (_2044.yz * x12_2.yw)));
        v_3 += (a_2 * _1447);
        x_3 = ((_1939 * x_3) * 2.0) + vec2(100.0);
        a_2 *= 0.5;
        i_5++;
        continue;
    }
    _1449 = v_3;
    _1451 = vec3(p_6.x, mix(min_max_height_4.x, min_max_height_4.y, _1449), p_6.y);
    p_8 = p_1 + vec2(-0.100000001490116119384765625, 0.0);
    min_max_height_5 = min_max_height_1;
    p_2 = vec2(0.0);
    x_5 = vec2(0.0);
    v_4 = 0.0;
    a_3 = 0.0;
    i_7 = 0u;
    v_9 = vec2(0.0);
    i_1 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12_3 = vec4(0.0);
    m_3 = vec3(0.0);
    x_11 = vec3(0.0);
    _1479 = vec3(0.0);
    x_2 = vec3(0.0);
    _1483 = vec3(0.0);
    _1485 = 0.0;
    _1487 = 0.0;
    p_2 = p_8;
    x_5 = vec2(0.0);
    v_4 = 0.0;
    a_3 = 0.5;
    i_7 = 0u;
    v_9 = vec2(0.0);
    i_1 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12_3 = vec4(0.0);
    m_3 = vec3(0.0);
    x_11 = vec3(0.0);
    _1479 = vec3(0.0);
    x_2 = vec3(0.0);
    _1483 = vec3(0.0);
    _1485 = 0.0;
    x_5 = p_2 * 0.00999999977648258209228515625;
    mat2 _2108 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _2115 = loop_bound_3;
        loop_bound_3 = _2115 - uvec2(uint(_2115.y == 0u), 1u);
        if (all(equal(_2115, uvec2(0u))))
        {
            break;
        }
        if (!(i_7 < 5u))
        {
            break;
        }
        v_9 = x_5;
        i_1 = vec2(0.0);
        i1_2 = vec2(0.0);
        x12_3 = vec4(0.0);
        m_3 = vec3(0.0);
        x_11 = vec3(0.0);
        _1479 = vec3(0.0);
        x_2 = vec3(0.0);
        _1483 = vec3(0.0);
        i_1 = floor(v_9 + vec2(dot(v_9, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _2140 = i_1;
        vec2 _2142 = i_1;
        vec2 _2146 = (v_9 - _2140) + vec2(dot(_2142, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_2 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_2146.x < _2146.y));
        x12_3 = (_2146.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_2, 0.0, 0.0);
        i_1 = i_1 - vec2(289.0) * trunc(i_1 / vec2(289.0));
        x_11 = vec3(i_1.y) + vec3(0.0, i1_2.y, 1.0);
        vec3 _2170 = ((x_11 * 34.0) + vec3(1.0)) * x_11;
        _1479 = _2170 - vec3(289.0) * trunc(_2170 / vec3(289.0));
        x_2 = (_1479 + vec3(i_1.x)) + vec3(0.0, i1_2.x, 1.0);
        vec3 _2184 = ((x_2 * 34.0) + vec3(1.0)) * x_2;
        _1483 = _2184 - vec3(289.0) * trunc(_2184 / vec3(289.0));
        m_3 = max(vec3(0.5) - vec3(dot(_2146, _2146), dot(x12_3.xy, x12_3.xy), dot(x12_3.zw, x12_3.zw)), vec3(0.0));
        m_3 *= m_3;
        m_3 *= m_3;
        vec3 _2211 = (fract(_1483 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _2213 = abs(_2211) - vec3(0.5);
        vec3 _2216 = _2211 - floor(_2211 + vec3(0.5));
        m_3 *= (vec3(1.792842864990234375) - (((_2216 * _2216) + (_2213 * _2213)) * 0.8537347316741943359375));
        _1485 = 130.0 * dot(m_3, vec3((_2216.x * _2146.x) + (_2213.x * _2146.y), (_2216.yz * x12_3.xz) + (_2213.yz * x12_3.yw)));
        v_4 += (a_3 * _1485);
        x_5 = ((_2108 * x_5) * 2.0) + vec2(100.0);
        a_3 *= 0.5;
        i_7++;
        continue;
    }
    _1487 = v_4;
    _1489 = vec3(p_8.x, mix(min_max_height_5.x, min_max_height_5.y, _1487), p_8.y);
    p_10 = p_1 + vec2(0.0, -0.100000001490116119384765625);
    min_max_height = min_max_height_1;
    p_3 = vec2(0.0);
    x_6 = vec2(0.0);
    v_5 = 0.0;
    a_4 = 0.0;
    i_9 = 0u;
    v = vec2(0.0);
    i_2 = vec2(0.0);
    i1_3 = vec2(0.0);
    x12_4 = vec4(0.0);
    m_4 = vec3(0.0);
    x_13 = vec3(0.0);
    _1517 = vec3(0.0);
    x_4 = vec3(0.0);
    _1521 = vec3(0.0);
    _1523 = 0.0;
    _1525 = 0.0;
    p_3 = p_10;
    x_6 = vec2(0.0);
    v_5 = 0.0;
    a_4 = 0.5;
    i_9 = 0u;
    v = vec2(0.0);
    i_2 = vec2(0.0);
    i1_3 = vec2(0.0);
    x12_4 = vec4(0.0);
    m_4 = vec3(0.0);
    x_13 = vec3(0.0);
    _1517 = vec3(0.0);
    x_4 = vec3(0.0);
    _1521 = vec3(0.0);
    _1523 = 0.0;
    x_6 = p_3 * 0.00999999977648258209228515625;
    mat2 _2277 = mat2(vec2(0.877582550048828125, 0.47942554950714111328125), vec2(-0.47942554950714111328125, 0.877582550048828125));
    for (;;)
    {
        uvec2 _2284 = loop_bound_4;
        loop_bound_4 = _2284 - uvec2(uint(_2284.y == 0u), 1u);
        if (all(equal(_2284, uvec2(0u))))
        {
            break;
        }
        if (!(i_9 < 5u))
        {
            break;
        }
        v = x_6;
        i_2 = vec2(0.0);
        i1_3 = vec2(0.0);
        x12_4 = vec4(0.0);
        m_4 = vec3(0.0);
        x_13 = vec3(0.0);
        _1517 = vec3(0.0);
        x_4 = vec3(0.0);
        _1521 = vec3(0.0);
        i_2 = floor(v + vec2(dot(v, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
        vec2 _2309 = i_2;
        vec2 _2311 = i_2;
        vec2 _2315 = (v - _2309) + vec2(dot(_2311, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
        i1_3 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_2315.x < _2315.y));
        x12_4 = (_2315.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_3, 0.0, 0.0);
        i_2 = i_2 - vec2(289.0) * trunc(i_2 / vec2(289.0));
        x_13 = vec3(i_2.y) + vec3(0.0, i1_3.y, 1.0);
        vec3 _2339 = ((x_13 * 34.0) + vec3(1.0)) * x_13;
        _1517 = _2339 - vec3(289.0) * trunc(_2339 / vec3(289.0));
        x_4 = (_1517 + vec3(i_2.x)) + vec3(0.0, i1_3.x, 1.0);
        vec3 _2353 = ((x_4 * 34.0) + vec3(1.0)) * x_4;
        _1521 = _2353 - vec3(289.0) * trunc(_2353 / vec3(289.0));
        m_4 = max(vec3(0.5) - vec3(dot(_2315, _2315), dot(x12_4.xy, x12_4.xy), dot(x12_4.zw, x12_4.zw)), vec3(0.0));
        m_4 *= m_4;
        m_4 *= m_4;
        vec3 _2380 = (fract(_1521 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
        vec3 _2382 = abs(_2380) - vec3(0.5);
        vec3 _2385 = _2380 - floor(_2380 + vec3(0.5));
        m_4 *= (vec3(1.792842864990234375) - (((_2385 * _2385) + (_2382 * _2382)) * 0.8537347316741943359375));
        _1523 = 130.0 * dot(m_4, vec3((_2385.x * _2315.x) + (_2382.x * _2315.y), (_2385.yz * x12_4.xz) + (_2382.yz * x12_4.yw)));
        v_5 += (a_4 * _1523);
        x_6 = ((_2277 * x_6) * 2.0) + vec2(100.0);
        a_4 *= 0.5;
        i_9++;
        continue;
    }
    _1525 = v_5;
    _1527 = vec3(p_10.x, mix(min_max_height.x, min_max_height.y, _1525), p_10.y);
    _1529 = Vertex(_1375, (normalize(cross(_1451 - _1375, _1413 - _1375)) + normalize(cross(_1527 - _1375, _1489 - _1375))) * 0.5);
    switch (_1563)
    {
        case 0u:
        {
            vert_component_1 = _1529.position.x;
            break;
        }
        case 1u:
        {
            vert_component_1 = _1529.position.y;
            break;
        }
        case 2u:
        {
            vert_component_1 = _1529.position.z;
            break;
        }
        case 3u:
        {
            vert_component_1 = _1529.normal.x;
            break;
        }
        case 4u:
        {
            vert_component_1 = _1529.normal.y;
            break;
        }
        case 5u:
        {
            vert_component_1 = _1529.normal.z;
            break;
        }
        default:
        {
            break;
        }
    }
    uint _2462 = _1562 + naga_div(_1562, gen_data_1._m0.chunk_size.x);
    uint _2467 = (_2462 + gen_data_1._m0.chunk_size.x) + 1u;
    switch (_1563)
    {
        case 0u:
        case 3u:
        {
            index_2 = _2462;
            break;
        }
        case 2u:
        case 4u:
        {
            index_2 = _2467 + 1u;
            break;
        }
        case 1u:
        {
            index_2 = _2467;
            break;
        }
        case 5u:
        {
            index_2 = _2462 + 1u;
            break;
        }
        default:
        {
            break;
        }
    }
    index_2 = _1311.index;
    GenFragmentOutput _2479 = GenFragmentOutput(floatBitsToUint(vert_component_1), index_2);
    vert_component = _2479.vert_component;
    index_1 = _2479.index;
}


///////////////////////////////////
// Entry point: "vs_main" (vert) //
///////////////////////////////////
#version 460

struct ChunkData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
};

struct Vertex
{
    vec3 position;
    vec3 normal;
};

struct GenData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
    uint texture_size;
    uint start_index;
};

struct GenVertexOutput
{
    uint index;
    vec4 position;
    vec2 uv;
};

struct GenFragmentOutput
{
    uint vert_component;
    uint index;
};

struct Camera
{
    vec4 view_pos;
    mat4 view_proj;
};

struct Light
{
    vec3 position;
    vec3 color;
};

struct VertexOutput
{
    vec4 clip_position;
    vec3 normal;
    vec3 world_pos;
};

layout(set = 0, binding = 0, std140) uniform chunk_data
{
    ChunkData _m0;
} chunk_data_1;

layout(set = 0, binding = 1, std430) buffer VertexBuffer
{
    Vertex data[];
} vertices;

layout(set = 0, binding = 2, std430) buffer IndexBuffer
{
    uint data[];
} indices;

layout(set = 0, binding = 0, std140) uniform gen_data
{
    GenData _m0;
} gen_data_1;

layout(set = 0, binding = 0, std140) uniform camera
{
    Camera _m0;
} camera_1;

layout(set = 1, binding = 0, std140) uniform light
{
    Light _m0;
} light_1;

layout(set = 2, binding = 0) uniform texture2D t_diffuse;
layout(set = 2, binding = 1) uniform sampler s_diffuse;
layout(set = 2, binding = 2) uniform texture2D t_normal;
layout(set = 2, binding = 3) uniform sampler s_normal;

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 0) out vec3 normal_1;
layout(location = 1) out vec3 world_pos;

void main()
{
    Vertex _2483 = Vertex(position, normal);
    VertexOutput _2505 = VertexOutput(camera_1._m0.view_proj * vec4(_2483.position, 1.0), _2483.normal, _2483.position);
    gl_Position = _2505.clip_position;
    normal_1 = _2505.normal;
    world_pos = _2505.world_pos;
}


///////////////////////////////////
// Entry point: "fs_main" (frag) //
///////////////////////////////////
#version 460

struct ChunkData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
};

struct Vertex
{
    vec3 position;
    vec3 normal;
};

struct GenData
{
    uvec2 chunk_size;
    ivec2 chunk_corner;
    vec2 min_max_height;
    uint texture_size;
    uint start_index;
};

struct GenVertexOutput
{
    uint index;
    vec4 position;
    vec2 uv;
};

struct GenFragmentOutput
{
    uint vert_component;
    uint index;
};

struct Camera
{
    vec4 view_pos;
    mat4 view_proj;
};

struct Light
{
    vec3 position;
    vec3 color;
};

struct VertexOutput
{
    vec4 clip_position;
    vec3 normal;
    vec3 world_pos;
};

layout(set = 0, binding = 0, std140) uniform chunk_data
{
    ChunkData _m0;
} chunk_data_1;

layout(set = 0, binding = 1, std430) buffer VertexBuffer
{
    Vertex data[];
} vertices;

layout(set = 0, binding = 2, std430) buffer IndexBuffer
{
    uint data[];
} indices;

layout(set = 0, binding = 0, std140) uniform gen_data
{
    GenData _m0;
} gen_data_1;

layout(set = 0, binding = 0, std140) uniform camera
{
    Camera _m0;
} camera_1;

layout(set = 1, binding = 0, std140) uniform light
{
    Light _m0;
} light_1;

layout(set = 2, binding = 0) uniform texture2D t_diffuse;
layout(set = 2, binding = 1) uniform sampler s_diffuse;
layout(set = 2, binding = 2) uniform texture2D t_normal;
layout(set = 2, binding = 3) uniform sampler s_normal;

layout(location = 0) in vec3 normal;
layout(location = 1) in vec3 world_pos;
layout(location = 0) out vec4 _2517;

void main()
{
    vec3 _2598 = vec3(0.0);
    vec3 x = vec3(0.0);
    vec2 i1 = vec2(0.0);
    float _2580 = 0.0;
    vec3 _2574 = vec3(0.0);
    vec4 x12 = vec4(0.0);
    vec2 v = vec2(0.0);
    vec3 x_1 = vec3(0.0);
    vec3 m = vec3(0.0);
    vec2 i = vec2(0.0);
    vec3 color = vec3(0.0);
    float _2600 = 0.0;
    vec3 _2594 = vec3(0.0);
    vec4 x12_1 = vec4(0.0);
    vec2 v_1 = vec2(0.0);
    vec3 x_2 = vec3(0.0);
    vec3 m_1 = vec3(0.0);
    vec2 i_1 = vec2(0.0);
    vec3 _2558 = vec3(0.0);
    vec3 x_3 = vec3(0.0);
    vec2 i1_1 = vec2(0.0);
    vec2 p = vec2(0.0);
    vec3 _2602 = vec3(0.0);
    vec3 x_4 = vec3(0.0);
    vec3 m_2 = vec3(0.0);
    vec2 i_2 = vec2(0.0);
    vec3 _2578 = vec3(0.0);
    vec3 x_5 = vec3(0.0);
    vec2 i1_2 = vec2(0.0);
    float _2560 = 0.0;
    vec3 _2554 = vec3(0.0);
    vec4 x12_2 = vec4(0.0);
    vec2 v_2 = vec2(0.0);
    VertexOutput _2510 = VertexOutput(gl_FragCoord, normal, world_pos);
    p = vec2(1.0, 2.0);
    v_2 = vec2(0.0);
    i = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m = vec3(0.0);
    x_3 = vec3(0.0);
    _2554 = vec3(0.0);
    x_1 = vec3(0.0);
    _2558 = vec3(0.0);
    _2560 = 0.0;
    v = vec2(0.0);
    i_1 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12 = vec4(0.0);
    m_1 = vec3(0.0);
    x_5 = vec3(0.0);
    _2574 = vec3(0.0);
    x_2 = vec3(0.0);
    _2578 = vec3(0.0);
    _2580 = 0.0;
    v_1 = vec2(0.0);
    i_2 = vec2(0.0);
    i1 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_2 = vec3(0.0);
    x = vec3(0.0);
    _2594 = vec3(0.0);
    x_4 = vec3(0.0);
    _2598 = vec3(0.0);
    _2600 = 0.0;
    v_2 = p;
    i = vec2(0.0);
    i1_1 = vec2(0.0);
    x12_2 = vec4(0.0);
    m = vec3(0.0);
    x_3 = vec3(0.0);
    _2554 = vec3(0.0);
    x_1 = vec3(0.0);
    _2558 = vec3(0.0);
    i = floor(v_2 + vec2(dot(v_2, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
    vec2 _2612 = i;
    vec2 _2614 = i;
    vec2 _2618 = (v_2 - _2612) + vec2(dot(_2614, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
    i1_1 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_2618.x < _2618.y));
    x12_2 = (_2618.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_1, 0.0, 0.0);
    i = i - vec2(289.0) * trunc(i / vec2(289.0));
    x_3 = vec3(i.y) + vec3(0.0, i1_1.y, 1.0);
    vec3 _2642 = ((x_3 * 34.0) + vec3(1.0)) * x_3;
    _2554 = _2642 - vec3(289.0) * trunc(_2642 / vec3(289.0));
    x_1 = (_2554 + vec3(i.x)) + vec3(0.0, i1_1.x, 1.0);
    vec3 _2656 = ((x_1 * 34.0) + vec3(1.0)) * x_1;
    _2558 = _2656 - vec3(289.0) * trunc(_2656 / vec3(289.0));
    m = max(vec3(0.5) - vec3(dot(_2618, _2618), dot(x12_2.xy, x12_2.xy), dot(x12_2.zw, x12_2.zw)), vec3(0.0));
    m *= m;
    m *= m;
    vec3 _2683 = (fract(_2558 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
    vec3 _2685 = abs(_2683) - vec3(0.5);
    vec3 _2688 = _2683 - floor(_2683 + vec3(0.5));
    m *= (vec3(1.792842864990234375) - (((_2688 * _2688) + (_2685 * _2685)) * 0.8537347316741943359375));
    _2560 = 130.0 * dot(m, vec3((_2688.x * _2618.x) + (_2685.x * _2618.y), (_2688.yz * x12_2.xz) + (_2685.yz * x12_2.yw)));
    v = p + vec2(23.0, 32.0);
    i_1 = vec2(0.0);
    i1_2 = vec2(0.0);
    x12 = vec4(0.0);
    m_1 = vec3(0.0);
    x_5 = vec3(0.0);
    _2574 = vec3(0.0);
    x_2 = vec3(0.0);
    _2578 = vec3(0.0);
    i_1 = floor(v + vec2(dot(v, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
    vec2 _2726 = i_1;
    vec2 _2728 = i_1;
    vec2 _2732 = (v - _2726) + vec2(dot(_2728, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
    i1_2 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_2732.x < _2732.y));
    x12 = (_2732.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1_2, 0.0, 0.0);
    i_1 = i_1 - vec2(289.0) * trunc(i_1 / vec2(289.0));
    x_5 = vec3(i_1.y) + vec3(0.0, i1_2.y, 1.0);
    vec3 _2756 = ((x_5 * 34.0) + vec3(1.0)) * x_5;
    _2574 = _2756 - vec3(289.0) * trunc(_2756 / vec3(289.0));
    x_2 = (_2574 + vec3(i_1.x)) + vec3(0.0, i1_2.x, 1.0);
    vec3 _2770 = ((x_2 * 34.0) + vec3(1.0)) * x_2;
    _2578 = _2770 - vec3(289.0) * trunc(_2770 / vec3(289.0));
    m_1 = max(vec3(0.5) - vec3(dot(_2732, _2732), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), vec3(0.0));
    m_1 *= m_1;
    m_1 *= m_1;
    vec3 _2797 = (fract(_2578 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
    vec3 _2799 = abs(_2797) - vec3(0.5);
    vec3 _2802 = _2797 - floor(_2797 + vec3(0.5));
    m_1 *= (vec3(1.792842864990234375) - (((_2802 * _2802) + (_2799 * _2799)) * 0.8537347316741943359375));
    _2580 = 130.0 * dot(m_1, vec3((_2802.x * _2732.x) + (_2799.x * _2732.y), (_2802.yz * x12.xz) + (_2799.yz * x12.yw)));
    v_1 = p + vec2(-43.0, 3.0);
    i_2 = vec2(0.0);
    i1 = vec2(0.0);
    x12_1 = vec4(0.0);
    m_2 = vec3(0.0);
    x = vec3(0.0);
    _2594 = vec3(0.0);
    x_4 = vec3(0.0);
    _2598 = vec3(0.0);
    i_2 = floor(v_1 + vec2(dot(v_1, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).yy)));
    vec2 _2840 = i_2;
    vec2 _2842 = i_2;
    vec2 _2846 = (v_1 - _2840) + vec2(dot(_2842, vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xx));
    i1 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_2846.x < _2846.y));
    x12_1 = (_2846.xyxy + vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).xxzz) - vec4(i1, 0.0, 0.0);
    i_2 = i_2 - vec2(289.0) * trunc(i_2 / vec2(289.0));
    x = vec3(i_2.y) + vec3(0.0, i1.y, 1.0);
    vec3 _2870 = ((x * 34.0) + vec3(1.0)) * x;
    _2594 = _2870 - vec3(289.0) * trunc(_2870 / vec3(289.0));
    x_4 = (_2594 + vec3(i_2.x)) + vec3(0.0, i1.x, 1.0);
    vec3 _2884 = ((x_4 * 34.0) + vec3(1.0)) * x_4;
    _2598 = _2884 - vec3(289.0) * trunc(_2884 / vec3(289.0));
    m_2 = max(vec3(0.5) - vec3(dot(_2846, _2846), dot(x12_1.xy, x12_1.xy), dot(x12_1.zw, x12_1.zw)), vec3(0.0));
    m_2 *= m_2;
    m_2 *= m_2;
    vec3 _2911 = (fract(_2598 * vec4(0.211324870586395263671875, 0.3660254180431365966796875, -0.57735025882720947265625, 0.024390242993831634521484375).www) * 2.0) - vec3(1.0);
    vec3 _2913 = abs(_2911) - vec3(0.5);
    vec3 _2916 = _2911 - floor(_2911 + vec3(0.5));
    m_2 *= (vec3(1.792842864990234375) - (((_2916 * _2916) + (_2913 * _2913)) * 0.8537347316741943359375));
    _2600 = 130.0 * dot(m_2, vec3((_2916.x * _2846.x) + (_2913.x * _2846.y), (_2916.yz * x12_1.xz) + (_2913.yz * x12_1.yw)));
    _2602 = vec3((_2560 * 0.5) + 0.5, (_2580 * 0.5) + 0.5, (_2600 * 0.5) + 0.5);
    color = smoothstep(vec3(0.0), vec3(0.100000001490116119384765625), fract(_2510.world_pos));
    color = mix(vec3(0.5, 0.100000001490116119384765625, 0.699999988079071044921875), vec3(0.20000000298023223876953125), vec3((color.x * color.y) * color.z));
    vec3 _2969 = normalize(light_1._m0.position - _2510.world_pos);
    _2517 = vec4((((light_1._m0.color * 0.100000001490116119384765625) + (light_1._m0.color * max(dot(_2510.normal, _2969), 0.0))) + (light_1._m0.color * pow(max(dot(_2510.normal, normalize(normalize(camera_1._m0.view_pos.xyz - _2510.world_pos) + _2969)), 0.0), 32.0))) * color, 1.0);
}

