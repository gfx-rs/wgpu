#version 460
layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;

struct _7
{
    uint _m0;
    int _m1[2];
};

struct _10
{
    uint _m0;
    bool _m1;
};

struct _11
{
    int _m0;
    bool _m1;
};

struct _27
{
    uint _m0;
    int _m1[2];
};

layout(set = 0, binding = 0, std430) buffer _13_12
{
    uint _m0;
} _12;

layout(set = 0, binding = 1, std430) buffer _16_15
{
    int _m0[2];
} _15;

layout(set = 0, binding = 2, std430) buffer _19_18
{
    _7 _m0;
} _18;

shared uint _21;
shared int _23[2];
shared _27 _26;

void main()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _21 = 0u;
        _23 = int[](0, 0);
        _26 = _27(0u, int[](0, 0));
    }
    barrier();
    atomicExchange(_12._m0, 1u);
    atomicExchange(_15._m0[1u], 1);
    atomicExchange(_18._m0._m0, 1u);
    atomicExchange(_18._m0._m1[1u], 1);
    atomicExchange(_21, 1u);
    atomicExchange(_23[1u], 1);
    atomicExchange(_26._m0, 1u);
    atomicExchange(_26._m1[1u], 1);
    barrier();
    uint _65 = atomicAdd(_12._m0, 0u);
    int _67 = atomicAdd(_15._m0[1u], 0);
    uint _69 = atomicAdd(_18._m0._m0, 0u);
    int _71 = atomicAdd(_18._m0._m1[1u], 0);
    uint _72 = atomicAdd(_21, 0u);
    int _74 = atomicAdd(_23[1u], 0);
    uint _76 = atomicAdd(_26._m0, 0u);
    int _78 = atomicAdd(_26._m1[1u], 0);
    barrier();
    uint _79 = atomicAdd(_12._m0, 1u);
    int _80 = atomicAdd(_15._m0[1u], 1);
    uint _82 = atomicAdd(_18._m0._m0, 1u);
    int _84 = atomicAdd(_18._m0._m1[1u], 1);
    uint _86 = atomicAdd(_21, 1u);
    int _87 = atomicAdd(_23[1u], 1);
    uint _89 = atomicAdd(_26._m0, 1u);
    int _91 = atomicAdd(_26._m1[1u], 1);
    barrier();
    uint _93 = atomicAdd(_12._m0, -1u);
    int _94 = atomicAdd(_15._m0[1u], -1);
    uint _96 = atomicAdd(_18._m0._m0, -1u);
    int _98 = atomicAdd(_18._m0._m1[1u], -1);
    uint _100 = atomicAdd(_21, -1u);
    int _101 = atomicAdd(_23[1u], -1);
    uint _103 = atomicAdd(_26._m0, -1u);
    int _105 = atomicAdd(_26._m1[1u], -1);
    barrier();
    uint _107 = atomicMax(_12._m0, 1u);
    int _108 = atomicMax(_15._m0[1u], 1);
    uint _110 = atomicMax(_18._m0._m0, 1u);
    int _112 = atomicMax(_18._m0._m1[1u], 1);
    uint _114 = atomicMax(_21, 1u);
    int _115 = atomicMax(_23[1u], 1);
    uint _117 = atomicMax(_26._m0, 1u);
    int _119 = atomicMax(_26._m1[1u], 1);
    barrier();
    uint _121 = atomicMin(_12._m0, 1u);
    int _122 = atomicMin(_15._m0[1u], 1);
    uint _124 = atomicMin(_18._m0._m0, 1u);
    int _126 = atomicMin(_18._m0._m1[1u], 1);
    uint _128 = atomicMin(_21, 1u);
    int _129 = atomicMin(_23[1u], 1);
    uint _131 = atomicMin(_26._m0, 1u);
    int _133 = atomicMin(_26._m1[1u], 1);
    barrier();
    uint _135 = atomicAnd(_12._m0, 1u);
    int _136 = atomicAnd(_15._m0[1u], 1);
    uint _138 = atomicAnd(_18._m0._m0, 1u);
    int _140 = atomicAnd(_18._m0._m1[1u], 1);
    uint _142 = atomicAnd(_21, 1u);
    int _143 = atomicAnd(_23[1u], 1);
    uint _145 = atomicAnd(_26._m0, 1u);
    int _147 = atomicAnd(_26._m1[1u], 1);
    barrier();
    uint _149 = atomicOr(_12._m0, 1u);
    int _150 = atomicOr(_15._m0[1u], 1);
    uint _152 = atomicOr(_18._m0._m0, 1u);
    int _154 = atomicOr(_18._m0._m1[1u], 1);
    uint _156 = atomicOr(_21, 1u);
    int _157 = atomicOr(_23[1u], 1);
    uint _159 = atomicOr(_26._m0, 1u);
    int _161 = atomicOr(_26._m1[1u], 1);
    barrier();
    uint _163 = atomicXor(_12._m0, 1u);
    int _164 = atomicXor(_15._m0[1u], 1);
    uint _166 = atomicXor(_18._m0._m0, 1u);
    int _168 = atomicXor(_18._m0._m1[1u], 1);
    uint _170 = atomicXor(_21, 1u);
    int _171 = atomicXor(_23[1u], 1);
    uint _173 = atomicXor(_26._m0, 1u);
    int _175 = atomicXor(_26._m1[1u], 1);
    uint _177 = atomicExchange(_12._m0, 1u);
    int _178 = atomicExchange(_15._m0[1u], 1);
    uint _180 = atomicExchange(_18._m0._m0, 1u);
    int _182 = atomicExchange(_18._m0._m1[1u], 1);
    uint _184 = atomicExchange(_21, 1u);
    int _185 = atomicExchange(_23[1u], 1);
    uint _187 = atomicExchange(_26._m0, 1u);
    int _189 = atomicExchange(_26._m1[1u], 1);
    uint _192 = atomicCompSwap(_12._m0, 1u, 2u);
    int _196 = atomicCompSwap(_15._m0[1u], 1, 2);
    uint _200 = atomicCompSwap(_18._m0._m0, 1u, 2u);
    int _204 = atomicCompSwap(_18._m0._m1[1u], 1, 2);
    uint _207 = atomicCompSwap(_21, 1u, 2u);
    int _211 = atomicCompSwap(_23[1u], 1, 2);
    uint _215 = atomicCompSwap(_26._m0, 1u, 2u);
    int _219 = atomicCompSwap(_26._m1[1u], 1, 2);
}

