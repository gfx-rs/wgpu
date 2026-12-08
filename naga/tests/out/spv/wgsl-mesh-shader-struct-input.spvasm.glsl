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

struct _59
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _4 _17;

uvec3 _31()
{
    _10 _22 = _10(gl_LocalInvocationIndex, gl_WorkGroupID);
    if (_22._m0 == 0u)
    {
        _17 = _4(0u);
    }
    barrier();
    if (_22._m0 == 0u)
    {
        _17._m0 = _22._m1.x + gl_SubgroupSize;
    }
    return uvec3(1u);
}

void main()
{
    uvec3 _56 = _31();
    barrier();
    _59 _66;
    umulExtended(_56.x, _56.y, _66._m1, _66._m0);
    _59 _68;
    umulExtended(_66._m0, _56.z, _68._m1, _68._m0);
    uvec3 _81 = ((((((_68._m0 > 1024u) || (_56.x > 256u)) || (_56.y > 256u)) || (_56.z > 256u)) || (_66._m1 != 0u)) || (_68._m1 != 0u)) ? uvec3(0u) : _56;
    EmitMeshTasksEXT(_81.x, _81.y, _81.z);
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

struct _59
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _4 _17;

uvec3 _88()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _4(0u);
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
    uvec3 _99 = _88();
    barrier();
    _59 _106;
    umulExtended(_99.x, _99.y, _106._m1, _106._m0);
    _59 _108;
    umulExtended(_106._m0, _99.z, _108._m1, _108._m0);
    uvec3 _121 = ((((((_108._m0 > 1024u) || (_99.x > 256u)) || (_99.y > 256u)) || (_99.z > 256u)) || (_106._m1 != 0u)) || (_108._m1 != 0u)) ? uvec3(0u) : _99;
    EmitMeshTasksEXT(_121.x, _121.y, _121.z);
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

struct _59
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _4 _17;
shared _15 _19;

void _141()
{
    _16 _126 = _16(gl_LocalInvocationIndex, gl_WorkGroupID);
    uint _148 = _126._m0;
    if (_148 < 3u)
    {
        _19._m0[_148] = _7(vec4(0.0));
    }
    if (_148 < 1u)
    {
        _19._m1[_148] = _9(uvec3(0u));
    }
    if (_148 == 0u)
    {
        _19._m2 = 0u;
        _19._m3 = 0u;
    }
    barrier();
    if (_126._m0 == 0u)
    {
        _19._m2 = 3u;
        _19._m3 = 1u;
        _19._m1[0u]._m0 = uvec3(0u, 1u, 2u);
    }
    if (_126._m0 < 3u)
    {
        _19._m0[_126._m0]._m0 = vec4(float((_17._m0 + _126._m1.x) + gl_SubgroupInvocationID), 0.0, 0.0, 1.0);
        return;
    }
    else
    {
        return;
    }
}

void main()
{
    _141();
    barrier();
    uint _200 = min(_19._m2, 3u);
    uint _203 = min(_19._m3, 1u);
    SetMeshOutputsEXT(_200, _203);
    for (uint _193 = gl_LocalInvocationIndex; _193 < _200; _193 += 64u)
    {
        gl_MeshVerticesEXT[_193].gl_Position = _19._m0[_193]._m0;
    }
    for (uint _194 = gl_LocalInvocationIndex; _194 < _203; _194 += 64u)
    {
        gl_PrimitiveTriangleIndicesEXT[_194] = _19._m1[_194]._m0;
    }
}

