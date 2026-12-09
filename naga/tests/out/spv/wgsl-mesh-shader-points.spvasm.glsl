///////////////////////////////////
// Entry point: "ts_main" (task) //
///////////////////////////////////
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

struct _8
{
    uint _m0;
};

struct _13
{
    _7 _m0[1];
    _8 _m1[1];
    uint _m2;
    uint _m3;
};

struct _15
{
    uint _m0;
};

struct _18
{
    vec4 _m0;
};

struct _20
{
    uint _m0;
};

struct _22
{
    _18 _m0[1];
    _20 _m1[1];
    uint _m2;
    uint _m3;
};

struct _47
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _15 _14;

uvec3 _25()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _14 = _15(0u);
    }
    barrier();
    return uvec3(1u);
}

void main()
{
    uvec3 _44 = _25();
    barrier();
    _47 _54;
    umulExtended(_44.x, _44.y, _54._m1, _54._m0);
    _47 _56;
    umulExtended(_54._m0, _44.z, _56._m1, _56._m0);
    uvec3 _69 = ((((((_56._m0 > 1024u) || (_44.x > 256u)) || (_44.y > 256u)) || (_44.z > 256u)) || (_54._m1 != 0u)) || (_56._m1 != 0u)) ? uvec3(0u) : _44;
    EmitMeshTasksEXT(_69.x, _69.y, _69.z);
}


///////////////////////////////////
// Entry point: "ms_main" (mesh) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 1, max_primitives = 1, points) out;

struct _4
{
    uint _m0;
};

struct _7
{
    vec4 _m0;
};

struct _8
{
    uint _m0;
};

struct _13
{
    _7 _m0[1];
    _8 _m1[1];
    uint _m2;
    uint _m3;
};

struct _15
{
    uint _m0;
};

struct _18
{
    vec4 _m0;
};

struct _20
{
    uint _m0;
};

struct _22
{
    _18 _m0[1];
    _20 _m1[1];
    uint _m2;
    uint _m3;
};

struct _47
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _15 _14;
shared _22 _17;

void _84()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _22(_18[](_18(vec4(0.0))), _20[](_20(0u)), 0u, 0u);
    }
    barrier();
}

void main()
{
    _84();
    barrier();
    uint _101 = min(_17._m2, 1u);
    uint _105 = min(_17._m3, 1u);
    SetMeshOutputsEXT(_101, _105);
    for (uint _93 = gl_LocalInvocationIndex; _93 < _101; _93 += 64u)
    {
        gl_MeshVerticesEXT[_93].gl_Position = _17._m0[_93]._m0;
    }
    for (uint _94 = gl_LocalInvocationIndex; _94 < _105; _94 += 64u)
    {
        gl_PrimitivePointIndicesEXT[_94] = _17._m1[_94]._m0;
    }
}

