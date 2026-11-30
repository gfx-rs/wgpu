#version 460
#if defined(GL_ARB_gpu_shader_int64)
#extension GL_ARB_gpu_shader_int64 : require
#else
#error No extension available for 64-bit integers.
#endif
#extension GL_EXT_shader_atomic_int64 : require
layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;

struct _8
{
    uint64_t _m0;
    int64_t _m1[2];
};

struct _11
{
    uint64_t _m0;
    bool _m1;
};

struct _12
{
    int64_t _m0;
    bool _m1;
};

struct _28
{
    uint64_t _m0;
    int64_t _m1[2];
};

layout(set = 0, binding = 0, std430) buffer _14_13
{
    uint64_t _m0;
} _13;

layout(set = 0, binding = 1, std430) buffer _17_16
{
    int64_t _m0[2];
} _16;

layout(set = 0, binding = 2, std430) buffer _20_19
{
    _8 _m0;
} _19;

shared uint64_t _22;
shared int64_t _24[2];
shared _28 _27;

void main()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        _22 = 0ul;
        _24 = int64_t[](0l, 0l);
        _27 = _28(0ul, int64_t[](0l, 0l));
    }
    barrier();
    atomicExchange(_13._m0, 1ul);
    atomicExchange(_16._m0[1u], 1l);
    atomicExchange(_19._m0._m0, 1ul);
    atomicExchange(_19._m0._m1[1u], 1l);
    atomicExchange(_22, 1ul);
    atomicExchange(_24[1u], 1l);
    atomicExchange(_27._m0, 1ul);
    atomicExchange(_27._m1[1u], 1l);
    barrier();
    uint64_t _71 = atomicAdd(_13._m0, 0);
    int64_t _73 = atomicAdd(_16._m0[1u], 0);
    uint64_t _75 = atomicAdd(_19._m0._m0, 0);
    int64_t _77 = atomicAdd(_19._m0._m1[1u], 0);
    uint64_t _78 = atomicAdd(_22, 0);
    int64_t _80 = atomicAdd(_24[1u], 0);
    uint64_t _82 = atomicAdd(_27._m0, 0);
    int64_t _84 = atomicAdd(_27._m1[1u], 0);
    barrier();
    uint64_t _85 = atomicAdd(_13._m0, 1ul);
    int64_t _86 = atomicAdd(_16._m0[1u], 1l);
    uint64_t _88 = atomicAdd(_19._m0._m0, 1ul);
    int64_t _90 = atomicAdd(_19._m0._m1[1u], 1l);
    uint64_t _92 = atomicAdd(_22, 1ul);
    int64_t _93 = atomicAdd(_24[1u], 1l);
    uint64_t _95 = atomicAdd(_27._m0, 1ul);
    int64_t _97 = atomicAdd(_27._m1[1u], 1l);
    barrier();
    uint64_t _99 = atomicAdd(_13._m0, -1ul);
    int64_t _100 = atomicAdd(_16._m0[1u], -1l);
    uint64_t _102 = atomicAdd(_19._m0._m0, -1ul);
    int64_t _104 = atomicAdd(_19._m0._m1[1u], -1l);
    uint64_t _106 = atomicAdd(_22, -1ul);
    int64_t _107 = atomicAdd(_24[1u], -1l);
    uint64_t _109 = atomicAdd(_27._m0, -1ul);
    int64_t _111 = atomicAdd(_27._m1[1u], -1l);
    barrier();
    uint64_t _113 = atomicMax(_13._m0, 1ul);
    int64_t _114 = atomicMax(_16._m0[1u], 1l);
    uint64_t _116 = atomicMax(_19._m0._m0, 1ul);
    int64_t _118 = atomicMax(_19._m0._m1[1u], 1l);
    uint64_t _120 = atomicMax(_22, 1ul);
    int64_t _121 = atomicMax(_24[1u], 1l);
    uint64_t _123 = atomicMax(_27._m0, 1ul);
    int64_t _125 = atomicMax(_27._m1[1u], 1l);
    barrier();
    uint64_t _127 = atomicMin(_13._m0, 1ul);
    int64_t _128 = atomicMin(_16._m0[1u], 1l);
    uint64_t _130 = atomicMin(_19._m0._m0, 1ul);
    int64_t _132 = atomicMin(_19._m0._m1[1u], 1l);
    uint64_t _134 = atomicMin(_22, 1ul);
    int64_t _135 = atomicMin(_24[1u], 1l);
    uint64_t _137 = atomicMin(_27._m0, 1ul);
    int64_t _139 = atomicMin(_27._m1[1u], 1l);
    barrier();
    uint64_t _141 = atomicAnd(_13._m0, 1ul);
    int64_t _142 = atomicAnd(_16._m0[1u], 1l);
    uint64_t _144 = atomicAnd(_19._m0._m0, 1ul);
    int64_t _146 = atomicAnd(_19._m0._m1[1u], 1l);
    uint64_t _148 = atomicAnd(_22, 1ul);
    int64_t _149 = atomicAnd(_24[1u], 1l);
    uint64_t _151 = atomicAnd(_27._m0, 1ul);
    int64_t _153 = atomicAnd(_27._m1[1u], 1l);
    barrier();
    uint64_t _155 = atomicOr(_13._m0, 1ul);
    int64_t _156 = atomicOr(_16._m0[1u], 1l);
    uint64_t _158 = atomicOr(_19._m0._m0, 1ul);
    int64_t _160 = atomicOr(_19._m0._m1[1u], 1l);
    uint64_t _162 = atomicOr(_22, 1ul);
    int64_t _163 = atomicOr(_24[1u], 1l);
    uint64_t _165 = atomicOr(_27._m0, 1ul);
    int64_t _167 = atomicOr(_27._m1[1u], 1l);
    barrier();
    uint64_t _169 = atomicXor(_13._m0, 1ul);
    int64_t _170 = atomicXor(_16._m0[1u], 1l);
    uint64_t _172 = atomicXor(_19._m0._m0, 1ul);
    int64_t _174 = atomicXor(_19._m0._m1[1u], 1l);
    uint64_t _176 = atomicXor(_22, 1ul);
    int64_t _177 = atomicXor(_24[1u], 1l);
    uint64_t _179 = atomicXor(_27._m0, 1ul);
    int64_t _181 = atomicXor(_27._m1[1u], 1l);
    uint64_t _183 = atomicExchange(_13._m0, 1ul);
    int64_t _184 = atomicExchange(_16._m0[1u], 1l);
    uint64_t _186 = atomicExchange(_19._m0._m0, 1ul);
    int64_t _188 = atomicExchange(_19._m0._m1[1u], 1l);
    uint64_t _190 = atomicExchange(_22, 1ul);
    int64_t _191 = atomicExchange(_24[1u], 1l);
    uint64_t _193 = atomicExchange(_27._m0, 1ul);
    int64_t _195 = atomicExchange(_27._m1[1u], 1l);
    uint64_t _198 = atomicCompSwap(_13._m0, 1ul, 2ul);
    int64_t _202 = atomicCompSwap(_16._m0[1u], 1l, 2l);
    uint64_t _206 = atomicCompSwap(_19._m0._m0, 1ul, 2ul);
    int64_t _210 = atomicCompSwap(_19._m0._m1[1u], 1l, 2l);
    uint64_t _213 = atomicCompSwap(_22, 1ul, 2ul);
    int64_t _217 = atomicCompSwap(_24[1u], 1l, 2l);
    uint64_t _221 = atomicCompSwap(_27._m0, 1ul, 2ul);
    int64_t _225 = atomicCompSwap(_27._m1[1u], 1l, 2l);
}

