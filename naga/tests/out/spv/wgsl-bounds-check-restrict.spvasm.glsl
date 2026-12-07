#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer _10_12
{
    float _m0[10];
    vec4 _m1;
    mat3x4 _m2;
    float _m3[];
} _12;

void main()
{
    float _90 = 0.0;
    float _84 = 0.0;
    vec4 _78 = vec4(0.0);
    int _72 = 0;
    float _66 = 0.0;
    float _60 = 0.0;
    int _54 = 0;
    int _48 = 0;
    vec4 _41 = vec4(0.0);
    float _35 = 0.0;
    int _27 = 0;
    float _92 = 0.0;
    int _86 = 0;
    int _80 = 0;
    float _74 = 0.0;
    int _68 = 0;
    float _62 = 0.0;
    float _56 = 0.0;
    vec4 _50 = vec4(0.0);
    int _44 = 0;
    int _37 = 0;
    float _30 = 0.0;
    float _94 = 0.0;
    float _88 = 0.0;
    int _82 = 0;
    int _76 = 0;
    float _70 = 0.0;
    int _64 = 0;
    int _58 = 0;
    int _52 = 0;
    float _46 = 0.0;
    float _39 = 0.0;
    int _33 = 0;
    _27 = 1;
    _30 = _12._m0[min(uint(_27), 9u)];
    _33 = 1;
    _35 = _12._m3[min(uint(_33), (uint(_12._m3.length()) - 1u))];
    _37 = 1;
    _39 = _12._m1[min(uint(_37), 3u)];
    _41 = vec4(2.0, 3.0, 4.0, 5.0);
    _44 = 6;
    _46 = _41[min(uint(_44), 3u)];
    _48 = 1;
    _50 = _12._m2[min(uint(_48), 2u)];
    _52 = 1;
    _54 = 2;
    _56 = _12._m2[min(uint(_52), 2u)][min(uint(_54), 3u)];
    _58 = 1;
    _60 = _12._m0[min(uint(int(clamp(sin(float(_58) / 100.0) * 100.0, -2147483648.0, 2147483520.0))), 9u)];
    _62 = (_12._m0[9u] + _12._m1.w) + _12._m2[2u].w;
    _64 = 1;
    _66 = 2.0;
    _12._m0[min(uint(_64), 9u)] = _66;
    _68 = 1;
    _70 = 2.0;
    _12._m3[min(uint(_68), (uint(_12._m3.length()) - 1u))] = _70;
    _72 = 1;
    _74 = 2.0;
    _12._m1[min(uint(_72), 3u)] = _74;
    _76 = 1;
    _78 = vec4(2.0, 3.0, 4.0, 5.0);
    _12._m2[min(uint(_76), 2u)] = _78;
    _80 = 1;
    _82 = 2;
    _84 = 1.0;
    _12._m2[min(uint(_80), 2u)][min(uint(_82), 3u)] = _84;
    _86 = 1;
    _88 = 1.0;
    _12._m0[min(uint(int(clamp(sin(float(_86) / 100.0) * 100.0, -2147483648.0, 2147483520.0))), 9u)] = _88;
    _90 = 1.0;
    _12._m0[9u] = _90;
    _12._m1.w = _90;
    _12._m2[2u].w = _90;
    _92 = _12._m3[min(1000u, (uint(_12._m3.length()) - 1u))];
    _94 = 1.0;
    _12._m3[min(1000u, (uint(_12._m3.length()) - 1u))] = _94;
}

