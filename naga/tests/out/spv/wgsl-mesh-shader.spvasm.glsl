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

struct _62
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _6 _17;
shared float _19;

uvec3 _27()
{
    bool _36 = false;
    bool _39 = false;
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _6(vec4(0.0), false);
        _19 = 0.0;
    }
    barrier();
    _19 = 1.0;
    _17._m0 = vec4(1.0, 1.0, 0.0, 1.0);
    _36 = true;
    _17._m1 = _36;
    _39 = _17._m1;
    _17._m1 = _39;
    return uvec3(1u);
}

void main()
{
    uvec3 _59 = _27();
    barrier();
    _62 _69;
    umulExtended(_59.x, _59.y, _69._m1, _69._m0);
    _62 _71;
    umulExtended(_69._m0, _59.z, _71._m1, _71._m0);
    uvec3 _84 = ((((((_71._m0 > 1024u) || (_59.x > 256u)) || (_59.y > 256u)) || (_59.z > 256u)) || (_69._m1 != 0u)) || (_71._m1 != 0u)) ? uvec3(0u) : _59;
    EmitMeshTasksEXT(_84.x, _84.y, _84.z);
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

struct _62
{
    uint _m0;
    uint _m1;
};

taskPayloadSharedEXT _6 _17;

uvec3 _94()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _17 = _6(vec4(0.0), false);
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
    uvec3 _108 = _94();
    barrier();
    _62 _115;
    umulExtended(_108.x, _108.y, _115._m1, _115._m0);
    _62 _117;
    umulExtended(_115._m0, _108.z, _117._m1, _117._m0);
    uvec3 _130 = ((((((_117._m0 > 1024u) || (_108.x > 256u)) || (_108.y > 256u)) || (_108.z > 256u)) || (_115._m1 != 0u)) || (_117._m1 != 0u)) ? uvec3(0u) : _108;
    EmitMeshTasksEXT(_130.x, _130.y, _130.z);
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

struct _62
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _147[3];
layout(location = 1) perprimitiveEXT out vec4 _153[1];
taskPayloadSharedEXT _6 _17;
shared float _19;
shared _16 _21;

void _154()
{
    bool _166 = false;
    uint _168 = 0u;
    _168 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (_168 >= 3u)
        {
            break;
        }
        _21._m0[_168] = _7(vec4(0.0), vec4(0.0));
        _168++;
        continue;
    }
    _21._m1[gl_LocalInvocationIndex] = _10(uvec3(0u), false, vec4(0.0));
    if (gl_LocalInvocationIndex == 0u)
    {
        _19 = 0.0;
        _21._m2 = 0u;
        _21._m3 = 0u;
    }
    barrier();
    _21._m2 = 3u;
    _21._m3 = 1u;
    _19 = 2.0;
    _21._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
    _21._m0[0u]._m1 = vec4(0.0, 1.0, 0.0, 1.0) * _17._m0;
    _21._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
    _21._m0[1u]._m1 = vec4(0.0, 0.0, 1.0, 1.0) * _17._m0;
    _21._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
    _21._m0[2u]._m1 = vec4(1.0, 0.0, 0.0, 1.0) * _17._m0;
    _21._m1[0u]._m0 = uvec3(0u, 1u, 2u);
    _166 = _17._m1;
    _21._m1[0u]._m1 = !_166;
    _21._m1[0u]._m2 = vec4(1.0, 0.0, 1.0, 1.0);
}

void main()
{
    _154();
    barrier();
    uint _228 = min(_21._m2, 3u);
    uint _231 = min(_21._m3, 1u);
    SetMeshOutputsEXT(_228, _231);
    for (uint _222 = gl_LocalInvocationIndex; _222 < _228; _222++)
    {
        gl_MeshVerticesEXT[_222].gl_Position = _21._m0[_222]._m0;
        _147[_222] = _21._m0[_222]._m1;
    }
    for (uint _223 = gl_LocalInvocationIndex; _223 < _231; _223++)
    {
        gl_PrimitiveTriangleIndicesEXT[_223] = _21._m1[_223]._m0;
        gl_MeshPrimitivesEXT[_223].gl_CullPrimitiveEXT = _21._m1[_223]._m1;
        _153[_223] = _21._m1[_223]._m2;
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

struct _62
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _285[3];
layout(location = 1) perprimitiveEXT out vec4 _291[1];
shared float _19;
shared _16 _21;

void _292()
{
    uint _294 = 0u;
    _294 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (_294 >= 3u)
        {
            break;
        }
        _21._m0[_294] = _7(vec4(0.0), vec4(0.0));
        _294++;
        continue;
    }
    _21._m1[gl_LocalInvocationIndex] = _10(uvec3(0u), false, vec4(0.0));
    if (gl_LocalInvocationIndex == 0u)
    {
        _19 = 0.0;
        _21._m2 = 0u;
        _21._m3 = 0u;
    }
    barrier();
    _21._m2 = 3u;
    _21._m3 = 1u;
    _19 = 2.0;
    _21._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
    _21._m0[0u]._m1 = vec4(0.0, 1.0, 0.0, 1.0);
    _21._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
    _21._m0[1u]._m1 = vec4(0.0, 0.0, 1.0, 1.0);
    _21._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
    _21._m0[2u]._m1 = vec4(1.0, 0.0, 0.0, 1.0);
    _21._m1[0u]._m0 = uvec3(0u, 1u, 2u);
    _21._m1[0u]._m1 = false;
    _21._m1[0u]._m2 = vec4(1.0, 0.0, 1.0, 1.0);
}

void main()
{
    _292();
    barrier();
    uint _332 = min(_21._m2, 3u);
    uint _335 = min(_21._m3, 1u);
    SetMeshOutputsEXT(_332, _335);
    for (uint _326 = gl_LocalInvocationIndex; _326 < _332; _326++)
    {
        gl_MeshVerticesEXT[_326].gl_Position = _21._m0[_326]._m0;
        _285[_326] = _21._m0[_326]._m1;
    }
    for (uint _327 = gl_LocalInvocationIndex; _327 < _335; _327++)
    {
        gl_PrimitiveTriangleIndicesEXT[_327] = _21._m1[_327]._m0;
        gl_MeshPrimitivesEXT[_327].gl_CullPrimitiveEXT = _21._m1[_327]._m1;
        _291[_327] = _21._m1[_327]._m2;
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

struct _62
{
    uint _m0;
    uint _m1;
};

layout(location = 0) out vec4 _388[3];
layout(location = 1) perprimitiveEXT out vec4 _394[1];
shared float _19;
shared _16 _21;

void _395()
{
    uint _396 = 0u;
    _396 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (_396 >= 3u)
        {
            break;
        }
        _21._m0[_396] = _7(vec4(0.0), vec4(0.0));
        _396 += 2u;
        continue;
    }
    if (gl_LocalInvocationIndex < 1u)
    {
        _21._m1[gl_LocalInvocationIndex] = _10(uvec3(0u), false, vec4(0.0));
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        _19 = 0.0;
        _21._m2 = 0u;
        _21._m3 = 0u;
    }
    barrier();
    if (gl_LocalInvocationID.x == 0u)
    {
        _21._m2 = 3u;
        _21._m3 = 1u;
        _19 = 2.0;
        _21._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
        _21._m0[0u]._m1 = vec4(0.0, 1.0, 0.0, 1.0);
        _21._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
        _21._m0[1u]._m1 = vec4(0.0, 0.0, 1.0, 1.0);
        _21._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
        _21._m0[2u]._m1 = vec4(1.0, 0.0, 0.0, 1.0);
        _21._m1[0u]._m0 = uvec3(0u, 1u, 2u);
        _21._m1[0u]._m1 = false;
        _21._m1[0u]._m2 = vec4(1.0, 0.0, 1.0, 1.0);
        return;
    }
    else
    {
        return;
    }
}

void main()
{
    _395();
    barrier();
    uint _442 = min(_21._m2, 3u);
    uint _445 = min(_21._m3, 1u);
    SetMeshOutputsEXT(_442, _445);
    for (uint _436 = gl_LocalInvocationIndex; _436 < _442; _436 += 2u)
    {
        gl_MeshVerticesEXT[_436].gl_Position = _21._m0[_436]._m0;
        _388[_436] = _21._m0[_436]._m1;
    }
    for (uint _437 = gl_LocalInvocationIndex; _437 < _445; _437 += 2u)
    {
        gl_PrimitiveTriangleIndicesEXT[_437] = _21._m1[_437]._m0;
        gl_MeshPrimitivesEXT[_437].gl_CullPrimitiveEXT = _21._m1[_437]._m1;
        _394[_437] = _21._m1[_437]._m2;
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

struct _62
{
    uint _m0;
    uint _m1;
};

layout(location = 0) in vec4 _488;
layout(location = 1) perprimitiveEXT in vec4 _491;
layout(location = 0) out vec4 _493;

void main()
{
    _493 = _7(gl_FragCoord, _488)._m1 * _11(_491)._m0;
}

