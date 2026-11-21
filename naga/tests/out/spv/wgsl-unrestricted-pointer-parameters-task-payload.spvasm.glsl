///////////////////////////////////
// Entry point: "ts_main" (task) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _9
{
    vec4 _m0[2];
    bool _m1;
};

struct _10
{
    vec4 _m0;
    vec4 _m1;
};

struct _12
{
    uvec3 _m0;
};

struct _17
{
    _10 _m0[3];
    _12 _m1[1];
    uint _m2;
    uint _m3;
};

struct _85
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _9 _18;

uvec3 _26()
{
    uint _37 = 0u;
    uvec2 _51 = uvec2(4294967295u);
    _37 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(equal(uvec2(0u), _51)))
        {
            break;
        }
        _51 -= uvec2(uint(_51.y == 0u), 1u);
        if (_37 >= 2u)
        {
            break;
        }
        _18._m0[_37] = vec4(0.0);
        _37++;
        continue;
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        _18._m1 = false;
    }
    barrier();
    _18._m0[0u] = vec4(1.0, 0.0, 0.0, 1.0);
    _18._m0[1u] = vec4(0.0, 1.0, 0.0, 1.0);
    _18._m1 = true;
    return uvec3(1u);
}

void main()
{
    uvec3 _82 = _26();
    barrier();
    _85 _92;
    umulExtended(_82.x, _82.y, _92._m1, _92._m0);
    _85 _94;
    umulExtended(_92._m0, _82.z, _94._m1, _94._m0);
    uvec3 _107 = ((((((_94._m0 > 1024u) || (_82.x > 256u)) || (_82.y > 256u)) || (_82.z > 256u)) || (_92._m1 != 0u)) || (_94._m1 != 0u)) ? uvec3(0u) : _82;
    EmitMeshTasksEXT(_107.x, _107.y, _107.z);
}


///////////////////////////////////
// Entry point: "ms_main" (mesh) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 3, max_primitives = 1, triangles) out;

struct _9
{
    vec4 _m0[2];
    bool _m1;
};

struct _10
{
    vec4 _m0;
    vec4 _m1;
};

struct _12
{
    uvec3 _m0;
};

struct _17
{
    _10 _m0[3];
    _12 _m1[1];
    uint _m2;
    uint _m3;
};

struct _85
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _120[3];
taskPayloadSharedEXT _9 _18;
shared _17 _20;

void _124()
{
    vec4 _134 = vec4(0.0);
    uint _138 = 0u;
    vec4 _131 = vec4(0.0);
    vec4 _136 = vec4(0.0);
    uvec2 _145 = uvec2(4294967295u);
    _138 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(equal(uvec2(0u), _145)))
        {
            break;
        }
        _145 -= uvec2(uint(_145.y == 0u), 1u);
        if (_138 >= 3u)
        {
            break;
        }
        _20._m0[_138] = _10(vec4(0.0), vec4(0.0));
        _138++;
        continue;
    }
    _20._m1[gl_LocalInvocationIndex] = _12(uvec3(0u));
    if (gl_LocalInvocationIndex == 0u)
    {
        _20._m2 = 0u;
        _20._m3 = 0u;
    }
    barrier();
    _20._m2 = 3u;
    _20._m3 = 1u;
    _20._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
    _131 = _18._m0[0u];
    _20._m0[0u]._m1 = _131;
    _20._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
    _134 = _18._m0[1u];
    _20._m0[1u]._m1 = _134;
    _20._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
    _136 = _18._m0[0u];
    _20._m0[2u]._m1 = _136;
    _20._m1[0u]._m0 = uvec3(0u, 1u, 2u);
}

void main()
{
    _124();
    barrier();
    uint _201 = min(_20._m2, 3u);
    uint _204 = min(_20._m3, 1u);
    SetMeshOutputsEXT(_201, _204);
    for (uint _195 = gl_LocalInvocationIndex; _195 < _201; _195++)
    {
        gl_MeshVerticesEXT[_195].gl_Position = _20._m0[_195]._m0;
        _120[_195] = _20._m0[_195]._m1;
    }
    for (uint _196 = gl_LocalInvocationIndex; _196 < _204; _196++)
    {
        gl_PrimitiveTriangleIndicesEXT[_196] = _20._m1[_196]._m0;
    }
}

