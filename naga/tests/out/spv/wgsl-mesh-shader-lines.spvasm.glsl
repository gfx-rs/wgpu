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

struct _9
{
    uvec2 _m0;
};

struct _15
{
    _7 _m0[2];
    _9 _m1[1];
    uint _m2;
    uint _m3;
};

struct _17
{
    uint _m0;
};

struct _20
{
    vec4 _m0;
};

struct _22
{
    uvec2 _m0;
};

struct _24
{
    _20 _m0[2];
    _22 _m1[1];
    uint _m2;
    uint _m3;
};

struct _48
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _17 _16;

uvec3 _27()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _16 = _17(0u);
    }
    barrier();
    return uvec3(1u);
}

void main()
{
    uvec3 _45 = _27();
    barrier();
    _48 _55;
    umulExtended(_45.x, _45.y, _55._m1, _55._m0);
    _48 _57;
    umulExtended(_55._m0, _45.z, _57._m1, _57._m0);
    uvec3 _70 = ((((((_57._m0 > 1024u) || (_45.x > 256u)) || (_45.y > 256u)) || (_45.z > 256u)) || (_55._m1 != 0u)) || (_57._m1 != 0u)) ? uvec3(0u) : _45;
    EmitMeshTasksEXT(_70.x, _70.y, _70.z);
}


///////////////////////////////////
// Entry point: "ms_main" (mesh) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 2, max_primitives = 1, lines) out;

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
    uvec2 _m0;
};

struct _15
{
    _7 _m0[2];
    _9 _m1[1];
    uint _m2;
    uint _m3;
};

struct _17
{
    uint _m0;
};

struct _20
{
    vec4 _m0;
};

struct _22
{
    uvec2 _m0;
};

struct _24
{
    _20 _m0[2];
    _22 _m1[1];
    uint _m2;
    uint _m3;
};

struct _48
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _17 _16;
shared _24 _19;

void _85()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _19 = _24(_20[](_20(vec4(0.0)), _20(vec4(0.0))), _22[](_22(uvec2(0u))), 0u, 0u);
    }
    barrier();
}

void main()
{
    _85();
    barrier();
    uint _102 = min(_19._m2, 2u);
    uint _106 = min(_19._m3, 1u);
    SetMeshOutputsEXT(_102, _106);
    for (uint _94 = gl_LocalInvocationIndex; _94 < _102; _94 += 64u)
    {
        gl_MeshVerticesEXT[_94].gl_Position = _19._m0[_94]._m0;
    }
    for (uint _95 = gl_LocalInvocationIndex; _95 < _106; _95 += 64u)
    {
        gl_PrimitiveLineIndicesEXT[_95] = _19._m1[_95]._m0;
    }
}

