///////////////////////////////////////
// Entry point: "test_direct" (frag) //
///////////////////////////////////////
#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct F16IO
{
    float16_t scalar_f16;
    float scalar_f32;
    f16vec2 vec2_f16;
    vec2 vec2_f32;
    f16vec3 vec3_f16;
    vec3 vec3_f32;
    f16vec4 vec4_f16;
    vec4 vec4_f32;
};

struct Int16Input
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

struct Int16Output
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

layout(location = 0) in float scalar_f16;
layout(location = 1) in float scalar_f32;
layout(location = 2) in vec2 vec2_f16;
layout(location = 3) in vec2 vec2_f32;
layout(location = 4) in vec3 vec3_f16;
layout(location = 5) in vec3 vec3_f32;
layout(location = 6) in vec4 vec4_f16;
layout(location = 7) in vec4 vec4_f32;
layout(location = 0) out float scalar_f16_1;
layout(location = 1) out float scalar_f32_1;
layout(location = 2) out vec2 vec2_f16_1;
layout(location = 3) out vec2 vec2_f32_1;
layout(location = 4) out vec3 vec3_f16_1;
layout(location = 5) out vec3 vec3_f32_1;
layout(location = 6) out vec4 vec4_f16_1;
layout(location = 7) out vec4 vec4_f32_1;

void main()
{
    F16IO _output = F16IO(float16_t(0.0), 0.0, f16vec2(float16_t(0.0)), vec2(0.0), f16vec3(float16_t(0.0)), vec3(0.0), f16vec4(float16_t(0.0)), vec4(0.0));
    _output.scalar_f16 = float16_t(scalar_f16) + float16_t(1.0);
    _output.scalar_f32 = scalar_f32 + 1.0;
    _output.vec2_f16 = f16vec2(vec2_f16) + f16vec2(float16_t(1.0));
    _output.vec2_f32 = vec2_f32 + vec2(1.0);
    _output.vec3_f16 = f16vec3(vec3_f16) + f16vec3(float16_t(1.0));
    _output.vec3_f32 = vec3_f32 + vec3(1.0);
    _output.vec4_f16 = f16vec4(vec4_f16) + f16vec4(float16_t(1.0));
    _output.vec4_f32 = vec4_f32 + vec4(1.0);
    scalar_f16_1 = float(_output.scalar_f16);
    scalar_f32_1 = _output.scalar_f32;
    vec2_f16_1 = vec2(_output.vec2_f16);
    vec2_f32_1 = _output.vec2_f32;
    vec3_f16_1 = vec3(_output.vec3_f16);
    vec3_f32_1 = _output.vec3_f32;
    vec4_f16_1 = vec4(_output.vec4_f16);
    vec4_f32_1 = _output.vec4_f32;
}


///////////////////////////////////////
// Entry point: "test_struct" (frag) //
///////////////////////////////////////
#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct F16IO
{
    float16_t scalar_f16;
    float scalar_f32;
    f16vec2 vec2_f16;
    vec2 vec2_f32;
    f16vec3 vec3_f16;
    vec3 vec3_f32;
    f16vec4 vec4_f16;
    vec4 vec4_f32;
};

struct Int16Input
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

struct Int16Output
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

layout(location = 0) in float scalar_f16;
layout(location = 1) in float scalar_f32;
layout(location = 2) in vec2 vec2_f16;
layout(location = 3) in vec2 vec2_f32;
layout(location = 4) in vec3 vec3_f16;
layout(location = 5) in vec3 vec3_f32;
layout(location = 6) in vec4 vec4_f16;
layout(location = 7) in vec4 vec4_f32;
layout(location = 0) out float scalar_f16_1;
layout(location = 1) out float scalar_f32_1;
layout(location = 2) out vec2 vec2_f16_1;
layout(location = 3) out vec2 vec2_f32_1;
layout(location = 4) out vec3 vec3_f16_1;
layout(location = 5) out vec3 vec3_f32_1;
layout(location = 6) out vec4 vec4_f16_1;
layout(location = 7) out vec4 vec4_f32_1;

void main()
{
    F16IO _output = F16IO(float16_t(0.0), 0.0, f16vec2(float16_t(0.0)), vec2(0.0), f16vec3(float16_t(0.0)), vec3(0.0), f16vec4(float16_t(0.0)), vec4(0.0));
    F16IO _121 = F16IO(float16_t(scalar_f16), scalar_f32, f16vec2(vec2_f16), vec2_f32, f16vec3(vec3_f16), vec3_f32, f16vec4(vec4_f16), vec4_f32);
    _output.scalar_f16 = _121.scalar_f16 + float16_t(1.0);
    _output.scalar_f32 = _121.scalar_f32 + 1.0;
    _output.vec2_f16 = _121.vec2_f16 + f16vec2(float16_t(1.0));
    _output.vec2_f32 = _121.vec2_f32 + vec2(1.0);
    _output.vec3_f16 = _121.vec3_f16 + f16vec3(float16_t(1.0));
    _output.vec3_f32 = _121.vec3_f32 + vec3(1.0);
    _output.vec4_f16 = _121.vec4_f16 + f16vec4(float16_t(1.0));
    _output.vec4_f32 = _121.vec4_f32 + vec4(1.0);
    scalar_f16_1 = float(_output.scalar_f16);
    scalar_f32_1 = _output.scalar_f32;
    vec2_f16_1 = vec2(_output.vec2_f16);
    vec2_f32_1 = _output.vec2_f32;
    vec3_f16_1 = vec3(_output.vec3_f16);
    vec3_f32_1 = _output.vec3_f32;
    vec4_f16_1 = vec4(_output.vec4_f16);
    vec4_f32_1 = _output.vec4_f32;
}


///////////////////////////////////////////
// Entry point: "test_copy_input" (frag) //
///////////////////////////////////////////
#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct F16IO
{
    float16_t scalar_f16;
    float scalar_f32;
    f16vec2 vec2_f16;
    vec2 vec2_f32;
    f16vec3 vec3_f16;
    vec3 vec3_f32;
    f16vec4 vec4_f16;
    vec4 vec4_f32;
};

struct Int16Input
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

struct Int16Output
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

layout(location = 0) in float scalar_f16;
layout(location = 1) in float scalar_f32;
layout(location = 2) in vec2 vec2_f16;
layout(location = 3) in vec2 vec2_f32;
layout(location = 4) in vec3 vec3_f16;
layout(location = 5) in vec3 vec3_f32;
layout(location = 6) in vec4 vec4_f16;
layout(location = 7) in vec4 vec4_f32;
layout(location = 0) out float scalar_f16_1;
layout(location = 1) out float scalar_f32_1;
layout(location = 2) out vec2 vec2_f16_1;
layout(location = 3) out vec2 vec2_f32_1;
layout(location = 4) out vec3 vec3_f16_1;
layout(location = 5) out vec3 vec3_f32_1;
layout(location = 6) out vec4 vec4_f16_1;
layout(location = 7) out vec4 vec4_f32_1;

void main()
{
    F16IO _input = F16IO(float16_t(0.0), 0.0, f16vec2(float16_t(0.0)), vec2(0.0), f16vec3(float16_t(0.0)), vec3(0.0), f16vec4(float16_t(0.0)), vec4(0.0));
    F16IO _output = F16IO(float16_t(0.0), 0.0, f16vec2(float16_t(0.0)), vec2(0.0), f16vec3(float16_t(0.0)), vec3(0.0), f16vec4(float16_t(0.0)), vec4(0.0));
    _input = F16IO(float16_t(scalar_f16), scalar_f32, f16vec2(vec2_f16), vec2_f32, f16vec3(vec3_f16), vec3_f32, f16vec4(vec4_f16), vec4_f32);
    _output.scalar_f16 = _input.scalar_f16 + float16_t(1.0);
    _output.scalar_f32 = _input.scalar_f32 + 1.0;
    _output.vec2_f16 = _input.vec2_f16 + f16vec2(float16_t(1.0));
    _output.vec2_f32 = _input.vec2_f32 + vec2(1.0);
    _output.vec3_f16 = _input.vec3_f16 + f16vec3(float16_t(1.0));
    _output.vec3_f32 = _input.vec3_f32 + vec3(1.0);
    _output.vec4_f16 = _input.vec4_f16 + f16vec4(float16_t(1.0));
    _output.vec4_f32 = _input.vec4_f32 + vec4(1.0);
    scalar_f16_1 = float(_output.scalar_f16);
    scalar_f32_1 = _output.scalar_f32;
    vec2_f16_1 = vec2(_output.vec2_f16);
    vec2_f32_1 = _output.vec2_f32;
    vec3_f16_1 = vec3(_output.vec3_f16);
    vec3_f32_1 = _output.vec3_f32;
    vec4_f16_1 = vec4(_output.vec4_f16);
    vec4_f32_1 = _output.vec4_f32;
}


///////////////////////////////////////////////
// Entry point: "test_return_partial" (frag) //
///////////////////////////////////////////////
#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct F16IO
{
    float16_t scalar_f16;
    float scalar_f32;
    f16vec2 vec2_f16;
    vec2 vec2_f32;
    f16vec3 vec3_f16;
    vec3 vec3_f32;
    f16vec4 vec4_f16;
    vec4 vec4_f32;
};

struct Int16Input
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

struct Int16Output
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

layout(location = 0) in float scalar_f16;
layout(location = 1) in float scalar_f32;
layout(location = 2) in vec2 vec2_f16;
layout(location = 3) in vec2 vec2_f32;
layout(location = 4) in vec3 vec3_f16;
layout(location = 5) in vec3 vec3_f32;
layout(location = 6) in vec4 vec4_f16;
layout(location = 7) in vec4 vec4_f32;
layout(location = 0) out float _294;

void main()
{
    F16IO _input = F16IO(float16_t(0.0), 0.0, f16vec2(float16_t(0.0)), vec2(0.0), f16vec3(float16_t(0.0)), vec3(0.0), f16vec4(float16_t(0.0)), vec4(0.0));
    _input = F16IO(float16_t(scalar_f16), scalar_f32, f16vec2(vec2_f16), vec2_f32, f16vec3(vec3_f16), vec3_f32, f16vec4(vec4_f16), vec4_f32);
    _input.scalar_f16 = float16_t(0.0);
    _294 = float(_input.scalar_f16);
}


/////////////////////////////////////////////////
// Entry point: "test_component_access" (frag) //
/////////////////////////////////////////////////
#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct F16IO
{
    float16_t scalar_f16;
    float scalar_f32;
    f16vec2 vec2_f16;
    vec2 vec2_f32;
    f16vec3 vec3_f16;
    vec3 vec3_f32;
    f16vec4 vec4_f16;
    vec4 vec4_f32;
};

struct Int16Input
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

struct Int16Output
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

layout(location = 0) in float scalar_f16;
layout(location = 1) in float scalar_f32;
layout(location = 2) in vec2 vec2_f16;
layout(location = 3) in vec2 vec2_f32;
layout(location = 4) in vec3 vec3_f16;
layout(location = 5) in vec3 vec3_f32;
layout(location = 6) in vec4 vec4_f16;
layout(location = 7) in vec4 vec4_f32;
layout(location = 0) out float scalar_f16_1;
layout(location = 1) out float scalar_f32_1;
layout(location = 2) out vec2 vec2_f16_1;
layout(location = 3) out vec2 vec2_f32_1;
layout(location = 4) out vec3 vec3_f16_1;
layout(location = 5) out vec3 vec3_f32_1;
layout(location = 6) out vec4 vec4_f16_1;
layout(location = 7) out vec4 vec4_f32_1;

void main()
{
    F16IO _output = F16IO(float16_t(0.0), 0.0, f16vec2(float16_t(0.0)), vec2(0.0), f16vec3(float16_t(0.0)), vec3(0.0), f16vec4(float16_t(0.0)), vec4(0.0));
    F16IO _305 = F16IO(float16_t(scalar_f16), scalar_f32, f16vec2(vec2_f16), vec2_f32, f16vec3(vec3_f16), vec3_f32, f16vec4(vec4_f16), vec4_f32);
    _output.vec2_f16.x = _305.vec2_f16.y;
    _output.vec2_f16.y = _305.vec2_f16.x;
    scalar_f16_1 = float(_output.scalar_f16);
    scalar_f32_1 = _output.scalar_f32;
    vec2_f16_1 = vec2(_output.vec2_f16);
    vec2_f32_1 = _output.vec2_f32;
    vec3_f16_1 = vec3(_output.vec3_f16);
    vec3_f32_1 = _output.vec3_f32;
    vec4_f16_1 = vec4(_output.vec4_f16);
    vec4_f32_1 = _output.vec4_f32;
}


//////////////////////////////////////
// Entry point: "test_int16" (frag) //
//////////////////////////////////////
#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

struct F16IO
{
    float16_t scalar_f16;
    float scalar_f32;
    f16vec2 vec2_f16;
    vec2 vec2_f32;
    f16vec3 vec3_f16;
    vec3 vec3_f32;
    f16vec4 vec4_f16;
    vec4 vec4_f32;
};

struct Int16Input
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

struct Int16Output
{
    int16_t scalar_i16;
    uint16_t scalar_u16;
    i16vec2 vec2_i16;
    u16vec2 vec2_u16;
    i16vec3 vec3_i16;
    u16vec3 vec3_u16;
    i16vec4 vec4_i16;
    u16vec4 vec4_u16;
};

layout(location = 0) flat in int scalar_i16;
layout(location = 1) flat in uint scalar_u16;
layout(location = 2) flat in ivec2 vec2_i16;
layout(location = 3) flat in uvec2 vec2_u16;
layout(location = 4) flat in ivec3 vec3_i16;
layout(location = 5) flat in uvec3 vec3_u16;
layout(location = 6) flat in ivec4 vec4_i16;
layout(location = 7) flat in uvec4 vec4_u16;
layout(location = 0) out int scalar_i16_1;
layout(location = 1) out uint scalar_u16_1;
layout(location = 2) out ivec2 vec2_i16_1;
layout(location = 3) out uvec2 vec2_u16_1;
layout(location = 4) out ivec3 vec3_i16_1;
layout(location = 5) out uvec3 vec3_u16_1;
layout(location = 6) out ivec4 vec4_i16_1;
layout(location = 7) out uvec4 vec4_u16_1;

void main()
{
    Int16Output _output = Int16Output(0s, 0us, i16vec2(0), u16vec2(0), i16vec3(0), u16vec3(0), i16vec4(0), u16vec4(0));
    Int16Input _358 = Int16Input(int16_t(scalar_i16), uint16_t(scalar_u16), i16vec2(vec2_i16), u16vec2(vec2_u16), i16vec3(vec3_i16), u16vec3(vec3_u16), i16vec4(vec4_i16), u16vec4(vec4_u16));
    _output.scalar_i16 = _358.scalar_i16 + 1s;
    _output.scalar_u16 = _358.scalar_u16 + 1us;
    _output.vec2_i16 = _358.vec2_i16 + i16vec2(1);
    _output.vec2_u16 = _358.vec2_u16 + u16vec2(1);
    _output.vec3_i16 = _358.vec3_i16 + i16vec3(1);
    _output.vec3_u16 = _358.vec3_u16 + u16vec3(1);
    _output.vec4_i16 = _358.vec4_i16 + i16vec4(1);
    _output.vec4_u16 = _358.vec4_u16 + u16vec4(1);
    scalar_i16_1 = int(_output.scalar_i16);
    scalar_u16_1 = uint(_output.scalar_u16);
    vec2_i16_1 = ivec2(_output.vec2_i16);
    vec2_u16_1 = uvec2(_output.vec2_u16);
    vec3_i16_1 = ivec3(_output.vec3_i16);
    vec3_u16_1 = uvec3(_output.vec3_u16);
    vec4_i16_1 = ivec4(_output.vec4_i16);
    vec4_u16_1 = uvec4(_output.vec4_u16);
}

