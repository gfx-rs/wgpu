///////////////////////////////////
// Entry point: "ts_main" (task) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct _4
{
    uint _m0;
};

struct _7
{
    vec4 _m0;
};

struct _9
{
    uvec3 _m0;
};

struct _10
{
    uint _m0;
    uvec3 _m1;
};

struct _15
{
    _7 _m0[3];
    _9 _m1[1];
    uint _m2;
    uint _m3;
};

struct _16
{
    uint _m0;
    uvec3 _m1;
};

struct _18
{
    uint _m0;
};

struct _21
{
    vec4 _m0;
};

struct _23
{
    uvec3 _m0;
};

struct _25
{
    _21 _m0[3];
    _23 _m1[1];
    uint _m2;
    uint _m3;
};

struct _65
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _18 _17;

uvec3 _37()
{
    _10 _28 = _10(gl_LocalInvocationIndex, gl_WorkGroupID);
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _18(0u);
    }
    barrier();
    if (_28._m0 == 0u)
    {
        _17._m0 = _28._m1.x + gl_SubgroupSize;
    }
    return uvec3(1u);
}

void main()
{
    uvec3 _62 = _37();
    barrier();
    _65 _72;
    umulExtended(_62.x, _62.y, _72._m1, _72._m0);
    _65 _74;
    umulExtended(_72._m0, _62.z, _74._m1, _74._m0);
    uvec3 _87 = ((((((_74._m0 > 1024u) || (_62.x > 256u)) || (_62.y > 256u)) || (_62.z > 256u)) || (_72._m1 != 0u)) || (_74._m1 != 0u)) ? uvec3(0u) : _62;
    EmitMeshTasksEXT(_87.x, _87.y, _87.z);
}


////////////////////////////////////
// Entry point: "ts_index" (task) //
////////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct _4
{
    uint _m0;
};

struct _7
{
    vec4 _m0;
};

struct _9
{
    uvec3 _m0;
};

struct _10
{
    uint _m0;
    uvec3 _m1;
};

struct _15
{
    _7 _m0[3];
    _9 _m1[1];
    uint _m2;
    uint _m3;
};

struct _16
{
    uint _m0;
    uvec3 _m1;
};

struct _18
{
    uint _m0;
};

struct _21
{
    vec4 _m0;
};

struct _23
{
    uvec3 _m0;
};

struct _25
{
    _21 _m0[3];
    _23 _m1[1];
    uint _m2;
    uint _m3;
};

struct _65
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _18 _17;

uvec3 _94()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _18(0u);
    }
    barrier();
    if (gl_LocalInvocationIndex == 0u)
    {
        _17._m0 = 1u;
    }
    return uvec3(1u);
}

void main()
{
    uvec3 _106 = _94();
    barrier();
    _65 _113;
    umulExtended(_106.x, _106.y, _113._m1, _113._m0);
    _65 _115;
    umulExtended(_113._m0, _106.z, _115._m1, _115._m0);
    uvec3 _128 = ((((((_115._m0 > 1024u) || (_106.x > 256u)) || (_106.y > 256u)) || (_106.z > 256u)) || (_113._m1 != 0u)) || (_115._m1 != 0u)) ? uvec3(0u) : _106;
    EmitMeshTasksEXT(_128.x, _128.y, _128.z);
}


///////////////////////////////////
// Entry point: "ms_main" (mesh) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 3, max_primitives = 1, triangles) out;

struct _4
{
    uint _m0;
};

struct _7
{
    vec4 _m0;
};

struct _9
{
    uvec3 _m0;
};

struct _10
{
    uint _m0;
    uvec3 _m1;
};

struct _15
{
    _7 _m0[3];
    _9 _m1[1];
    uint _m2;
    uint _m3;
};

struct _16
{
    uint _m0;
    uvec3 _m1;
};

struct _18
{
    uint _m0;
};

struct _21
{
    vec4 _m0;
};

struct _23
{
    uvec3 _m0;
};

struct _25
{
    _21 _m0[3];
    _23 _m1[1];
    uint _m2;
    uint _m3;
};

struct _65
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _18 _17;
shared _25 _20;

void _148()
{
    _16 _133 = _16(gl_LocalInvocationIndex, gl_WorkGroupID);
    if (gl_LocalInvocationIndex == 0u)
    {
        _20 = _25(_21[](_21(vec4(0.0)), _21(vec4(0.0)), _21(vec4(0.0))), _23[](_23(uvec3(0u))), 0u, 0u);
    }
    barrier();
    if (_133._m0 == 0u)
    {
        _20._m2 = 3u;
        _20._m3 = 1u;
        _20._m1[0u]._m0 = uvec3(0u, 1u, 2u);
    }
    if (_133._m0 < 3u)
    {
        _20._m0[_133._m0]._m0 = vec4(float((_17._m0 + _133._m1.x) + gl_SubgroupInvocationID), 0.0, 0.0, 1.0);
        return;
    }
    else
    {
        return;
    }
}

void main()
{
    _148();
    barrier();
    uint _196 = min(_20._m2, 3u);
    uint _199 = min(_20._m3, 1u);
    SetMeshOutputsEXT(_196, _199);
    for (uint _189 = gl_LocalInvocationIndex; _189 < _196; _189 += 64u)
    {
        gl_MeshVerticesEXT[_189].gl_Position = _20._m0[_189]._m0;
    }
    for (uint _190 = gl_LocalInvocationIndex; _190 < _199; _190 += 64u)
    {
        gl_PrimitiveTriangleIndicesEXT[_190] = _20._m1[_190]._m0;
    }
}

