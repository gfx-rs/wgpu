///////////////////////////////////
// Entry point: "ts_main" (task) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _6
{
    vec4 _m0;
    bool _m1;
};

struct _7
{
    vec4 _m0;
    vec4 _m1;
};

struct _10
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _11
{
    vec4 _m0;
};

struct _16
{
    _7 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

struct _18
{
    vec4 _m0;
    bool _m1;
};

struct _23
{
    vec4 _m0;
    vec4 _m1;
};

struct _25
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _27
{
    _23 _m0[3];
    _25 _m1[1];
    uint _m2;
    uint _m3;
};

struct _74
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _18 _17;
shared float _20;

void _38(bool _37)
{
    _17._m1 = _37;
}

bool _30()
{
    return _17._m1;
}

uvec3 _43()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _18(vec4(0.0), false);
        _20 = 0.0;
    }
    barrier();
    _20 = 1.0;
    _17._m0 = vec4(1.0, 1.0, 0.0, 1.0);
    _38(true);
    _17._m1 = _30();
    return uvec3(1u);
}

void main()
{
    uvec3 _71 = _43();
    barrier();
    _74 _81;
    umulExtended(_71.x, _71.y, _81._m1, _81._m0);
    _74 _83;
    umulExtended(_81._m0, _71.z, _83._m1, _83._m0);
    uvec3 _96 = ((((((_83._m0 > 1024u) || (_71.x > 256u)) || (_71.y > 256u)) || (_71.z > 256u)) || (_81._m1 != 0u)) || (_83._m1 != 0u)) ? uvec3(0u) : _71;
    EmitMeshTasksEXT(_96.x, _96.y, _96.z);
}


////////////////////////////////////////
// Entry point: "ts_divergent" (task) //
////////////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;

struct _6
{
    vec4 _m0;
    bool _m1;
};

struct _7
{
    vec4 _m0;
    vec4 _m1;
};

struct _10
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _11
{
    vec4 _m0;
};

struct _16
{
    _7 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

struct _18
{
    vec4 _m0;
    bool _m1;
};

struct _23
{
    vec4 _m0;
    vec4 _m1;
};

struct _25
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _27
{
    _23 _m0[3];
    _25 _m1[1];
    uint _m2;
    uint _m3;
};

struct _74
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _18 _17;

uvec3 _104()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _18(vec4(0.0), false);
    }
    barrier();
    if (gl_LocalInvocationID.x == 0u)
    {
        _17._m0 = vec4(1.0, 1.0, 0.0, 1.0);
        _17._m1 = true;
        return uvec3(1u);
    }
    return uvec3(2u);
}

void main()
{
    uvec3 _121 = _104();
    barrier();
    _74 _128;
    umulExtended(_121.x, _121.y, _128._m1, _128._m0);
    _74 _130;
    umulExtended(_128._m0, _121.z, _130._m1, _130._m0);
    uvec3 _143 = ((((((_130._m0 > 1024u) || (_121.x > 256u)) || (_121.y > 256u)) || (_121.z > 256u)) || (_128._m1 != 0u)) || (_130._m1 != 0u)) ? uvec3(0u) : _121;
    EmitMeshTasksEXT(_143.x, _143.y, _143.z);
}


///////////////////////////////////
// Entry point: "ms_main" (mesh) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 3, max_primitives = 1, triangles) out;

struct _6
{
    vec4 _m0;
    bool _m1;
};

struct _7
{
    vec4 _m0;
    vec4 _m1;
};

struct _10
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _11
{
    vec4 _m0;
};

struct _16
{
    _7 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

struct _18
{
    vec4 _m0;
    bool _m1;
};

struct _23
{
    vec4 _m0;
    vec4 _m1;
};

struct _25
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _27
{
    _23 _m0[3];
    _25 _m1[1];
    uint _m2;
    uint _m3;
};

struct _74
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _160[3];
layout(location = 1) perprimitiveEXT out vec4 _166[1];
taskPayloadSharedEXT _18 _17;
shared float _20;
shared _27 _22;

bool _30()
{
    return _17._m1;
}

void _167()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _20 = 0.0;
        _22 = _27(_23[](_23(vec4(0.0), vec4(0.0)), _23(vec4(0.0), vec4(0.0)), _23(vec4(0.0), vec4(0.0))), _25[](_25(uvec3(0u), false, vec4(0.0))), 0u, 0u);
    }
    barrier();
    _22._m2 = 3u;
    _22._m3 = 1u;
    _20 = 2.0;
    _22._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
    _22._m0[0u]._m1 = vec4(0.0, 1.0, 0.0, 1.0) * _17._m0;
    _22._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
    _22._m0[1u]._m1 = vec4(0.0, 0.0, 1.0, 1.0) * _17._m0;
    _22._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
    _22._m0[2u]._m1 = vec4(1.0, 0.0, 0.0, 1.0) * _17._m0;
    _22._m1[0u]._m0 = uvec3(0u, 1u, 2u);
    _22._m1[0u]._m1 = !_30();
    _22._m1[0u]._m2 = vec4(1.0, 0.0, 1.0, 1.0);
}

void main()
{
    _167();
    barrier();
    uint _222 = min(_22._m2, 3u);
    uint _225 = min(_22._m3, 1u);
    SetMeshOutputsEXT(_222, _225);
    for (uint _215 = gl_LocalInvocationIndex; _215 < _222; _215++)
    {
        gl_MeshVerticesEXT[_215].gl_Position = _22._m0[_215]._m0;
        _160[_215] = _22._m0[_215]._m1;
    }
    for (uint _216 = gl_LocalInvocationIndex; _216 < _225; _216++)
    {
        gl_PrimitiveTriangleIndicesEXT[_216] = _22._m1[_216]._m0;
        gl_MeshPrimitivesEXT[_216].gl_CullPrimitiveEXT = _22._m1[_216]._m1;
        _166[_216] = _22._m1[_216]._m2;
    }
}


////////////////////////////////////
// Entry point: "ms_no_ts" (mesh) //
////////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 3, max_primitives = 1, triangles) out;

struct _6
{
    vec4 _m0;
    bool _m1;
};

struct _7
{
    vec4 _m0;
    vec4 _m1;
};

struct _10
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _11
{
    vec4 _m0;
};

struct _16
{
    _7 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

struct _18
{
    vec4 _m0;
    bool _m1;
};

struct _23
{
    vec4 _m0;
    vec4 _m1;
};

struct _25
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _27
{
    _23 _m0[3];
    _25 _m1[1];
    uint _m2;
    uint _m3;
};

struct _74
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _279[3];
layout(location = 1) perprimitiveEXT out vec4 _285[1];
shared float _20;
shared _27 _22;

void _286()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _20 = 0.0;
        _22 = _27(_23[](_23(vec4(0.0), vec4(0.0)), _23(vec4(0.0), vec4(0.0)), _23(vec4(0.0), vec4(0.0))), _25[](_25(uvec3(0u), false, vec4(0.0))), 0u, 0u);
    }
    barrier();
    _22._m2 = 3u;
    _22._m3 = 1u;
    _20 = 2.0;
    _22._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
    _22._m0[0u]._m1 = vec4(0.0, 1.0, 0.0, 1.0);
    _22._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
    _22._m0[1u]._m1 = vec4(0.0, 0.0, 1.0, 1.0);
    _22._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
    _22._m0[2u]._m1 = vec4(1.0, 0.0, 0.0, 1.0);
    _22._m1[0u]._m0 = uvec3(0u, 1u, 2u);
    _22._m1[0u]._m1 = false;
    _22._m1[0u]._m2 = vec4(1.0, 0.0, 1.0, 1.0);
}

void main()
{
    _286();
    barrier();
    uint _312 = min(_22._m2, 3u);
    uint _315 = min(_22._m3, 1u);
    SetMeshOutputsEXT(_312, _315);
    for (uint _306 = gl_LocalInvocationIndex; _306 < _312; _306++)
    {
        gl_MeshVerticesEXT[_306].gl_Position = _22._m0[_306]._m0;
        _279[_306] = _22._m0[_306]._m1;
    }
    for (uint _307 = gl_LocalInvocationIndex; _307 < _315; _307++)
    {
        gl_PrimitiveTriangleIndicesEXT[_307] = _22._m1[_307]._m0;
        gl_MeshPrimitivesEXT[_307].gl_CullPrimitiveEXT = _22._m1[_307]._m1;
        _285[_307] = _22._m1[_307]._m2;
    }
}


////////////////////////////////////////
// Entry point: "ms_divergent" (mesh) //
////////////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 3, max_primitives = 1, triangles) out;

struct _6
{
    vec4 _m0;
    bool _m1;
};

struct _7
{
    vec4 _m0;
    vec4 _m1;
};

struct _10
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _11
{
    vec4 _m0;
};

struct _16
{
    _7 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

struct _18
{
    vec4 _m0;
    bool _m1;
};

struct _23
{
    vec4 _m0;
    vec4 _m1;
};

struct _25
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _27
{
    _23 _m0[3];
    _25 _m1[1];
    uint _m2;
    uint _m3;
};

struct _74
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _368[3];
layout(location = 1) perprimitiveEXT out vec4 _374[1];
shared float _20;
shared _27 _22;

void _375()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _20 = 0.0;
        _22 = _27(_23[](_23(vec4(0.0), vec4(0.0)), _23(vec4(0.0), vec4(0.0)), _23(vec4(0.0), vec4(0.0))), _25[](_25(uvec3(0u), false, vec4(0.0))), 0u, 0u);
    }
    barrier();
    if (gl_LocalInvocationID.x == 0u)
    {
        _22._m2 = 3u;
        _22._m3 = 1u;
        _20 = 2.0;
        _22._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
        _22._m0[0u]._m1 = vec4(0.0, 1.0, 0.0, 1.0);
        _22._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
        _22._m0[1u]._m1 = vec4(0.0, 0.0, 1.0, 1.0);
        _22._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
        _22._m0[2u]._m1 = vec4(1.0, 0.0, 0.0, 1.0);
        _22._m1[0u]._m0 = uvec3(0u, 1u, 2u);
        _22._m1[0u]._m1 = false;
        _22._m1[0u]._m2 = vec4(1.0, 0.0, 1.0, 1.0);
        return;
    }
    else
    {
        return;
    }
}

void main()
{
    _375();
    barrier();
    uint _405 = min(_22._m2, 3u);
    uint _408 = min(_22._m3, 1u);
    SetMeshOutputsEXT(_405, _408);
    for (uint _399 = gl_LocalInvocationIndex; _399 < _405; _399 += 2u)
    {
        gl_MeshVerticesEXT[_399].gl_Position = _22._m0[_399]._m0;
        _368[_399] = _22._m0[_399]._m1;
    }
    for (uint _400 = gl_LocalInvocationIndex; _400 < _408; _400 += 2u)
    {
        gl_PrimitiveTriangleIndicesEXT[_400] = _22._m1[_400]._m0;
        gl_MeshPrimitivesEXT[_400].gl_CullPrimitiveEXT = _22._m1[_400]._m1;
        _374[_400] = _22._m1[_400]._m2;
    }
}


///////////////////////////////////
// Entry point: "fs_main" (frag) //
///////////////////////////////////
#version 460
#extension GL_EXT_mesh_shader : require

struct _6
{
    vec4 _m0;
    bool _m1;
};

struct _7
{
    vec4 _m0;
    vec4 _m1;
};

struct _10
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _11
{
    vec4 _m0;
};

struct _16
{
    _7 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

struct _18
{
    vec4 _m0;
    bool _m1;
};

struct _23
{
    vec4 _m0;
    vec4 _m1;
};

struct _25
{
    uvec3 _m0;
    bool _m1;
    vec4 _m2;
};

struct _27
{
    _23 _m0[3];
    _25 _m1[1];
    uint _m2;
    uint _m3;
};

struct _74
{
    uint _m0;
    uint _m1;
};

layout(location = 0) in vec4 _451;
layout(location = 1) perprimitiveEXT in vec4 _454;
layout(location = 0) out vec4 _456;

void main()
{
    _456 = _7(gl_FragCoord, _451)._m1 * _11(_454)._m0;
}

