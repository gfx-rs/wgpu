#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 3, max_primitives = 1, triangles) out;

out gl_MeshPerVertexEXT
{
    vec4 gl_Position;
    float gl_ClipDistance[2];
} gl_MeshVerticesEXT[];

struct _8
{
    vec4 _m0;
    float _m1[2];
};

struct _10
{
    uvec3 _m0;
};

struct _15
{
    _8 _m0[3];
    _10 _m1[1];
    uint _m2;
    uint _m3;
};

shared _15 _16;

uint _18(uint _20, uint _21)
{
    return _20 / ((_21 == 0u) ? 1u : _21);
}

uint _28(uint _29, uint _30)
{
    return _29 % ((_30 == 0u) ? 1u : _30);
}

void _46()
{
    uint _60 = 0u;
    uvec2 _74 = uvec2(4294967295u);
    uvec2 _98 = uvec2(4294967295u);
    _60 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(equal(uvec2(0u), _74)))
        {
            break;
        }
        _74 -= uvec2(uint(_74.y == 0u), 1u);
        if (_60 >= 3u)
        {
            break;
        }
        _16._m0[_60]._m0 = vec4(0.0);
        _60++;
        continue;
    }
    _60 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (all(equal(uvec2(0u), _98)))
        {
            break;
        }
        _98 -= uvec2(uint(_98.y == 0u), 1u);
        if (_60 >= 6u)
        {
            break;
        }
        _16._m0[_18(_60, 2u)]._m1[_28(_60, 2u)] = 0.0;
        _60++;
        continue;
    }
    _16._m1[gl_LocalInvocationIndex] = _10(uvec3(0u));
    if (gl_LocalInvocationIndex == 0u)
    {
        _16._m2 = 0u;
        _16._m3 = 0u;
    }
    barrier();
    _16._m2 = 3u;
    _16._m3 = 1u;
    _16._m0[0u]._m0 = vec4(0.0, 1.0, 0.0, 1.0);
    _16._m0[0u]._m1[0u] = 0.5;
    _16._m0[0u]._m1[1u] = -0.5;
    _16._m0[1u]._m0 = vec4(-1.0, -1.0, 0.0, 1.0);
    _16._m0[1u]._m1[0u] = 0.5;
    _16._m0[1u]._m1[1u] = -0.5;
    _16._m0[2u]._m0 = vec4(1.0, -1.0, 0.0, 1.0);
    _16._m0[2u]._m1[0u] = 0.5;
    _16._m0[2u]._m1[1u] = -0.5;
    _16._m1[0u]._m0 = uvec3(0u, 1u, 2u);
}

void main()
{
    _46();
    barrier();
    uint _150 = min(_16._m2, 3u);
    uint _153 = min(_16._m3, 1u);
    SetMeshOutputsEXT(_150, _153);
    for (uint _144 = gl_LocalInvocationIndex; _144 < _150; _144++)
    {
        gl_MeshVerticesEXT[_144].gl_Position = _16._m0[_144]._m0;
        gl_MeshVerticesEXT[_144].gl_ClipDistance = _16._m0[_144]._m1;
    }
    for (uint _145 = gl_LocalInvocationIndex; _145 < _153; _145++)
    {
        gl_PrimitiveTriangleIndicesEXT[_145] = _16._m1[_145]._m0;
    }
}

