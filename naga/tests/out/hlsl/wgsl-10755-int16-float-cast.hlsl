struct NagaConstants {
    int first_vertex;
    int first_instance;
    uint other;
};
ConstantBuffer<NagaConstants> _NagaConstants: register(b0, space1);

static float f = 1.5;
static float2 f2_ = float2(1.5, -1.5);
static half h = 1.5h;
static half3 h3_ = half3(1.5h, -1.5h, 40000.0h);

int16_t naga_f2i16(float value) {
    return int16_t(clamp(value, -32768.0, 32767.0));
}

uint16_t naga_f2u16(float value) {
    return uint16_t(clamp(value, 0.0, 65535.0));
}

int16_t2 naga_f2i16(float2 value) {
    return int16_t2(clamp(value, -32768.0, 32767.0));
}

uint16_t2 naga_f2u16(float2 value) {
    return uint16_t2(clamp(value, 0.0, 65535.0));
}

int16_t naga_f2i16(half value) {
    return int16_t(clamp(value, -32768.0h, 32752.0h));
}

uint16_t naga_f2u16(half value) {
    return uint16_t(clamp(value, 0.0h, 65504.0h));
}

int16_t3 naga_f2i16(half3 value) {
    return int16_t3(clamp(value, -32768.0h, 32752.0h));
}

uint16_t3 naga_f2u16(half3 value) {
    return uint16_t3(clamp(value, 0.0h, 65504.0h));
}

[numthreads(1, 1, 1)]
void main()
{
    float _e1 = f;
    int16_t i_f = naga_f2i16(_e1);
    float _e4 = f;
    uint16_t u_f = naga_f2u16(_e4);
    float2 _e7 = f2_;
    int16_t2 i_f2_ = naga_f2i16(_e7);
    float2 _e10 = f2_;
    uint16_t2 u_f2_ = naga_f2u16(_e10);
    half _e13 = h;
    int16_t i_h = naga_f2i16(_e13);
    half _e16 = h;
    uint16_t u_h = naga_f2u16(_e16);
    half3 _e19 = h3_;
    int16_t3 i_h3_ = naga_f2i16(_e19);
    half3 _e22 = h3_;
    uint16_t3 u_h3_ = naga_f2u16(_e22);
    return;
}
