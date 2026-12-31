#version 460

struct _11
{
    float _m0;
    float _m1;
};

struct _12
{
    vec2 _m0;
    vec2 _m1;
};

struct _13
{
    vec4 _m0;
    vec4 _m1;
};

struct _14
{
    float _m0;
    int _m1;
};

struct _15
{
    vec4 _m0;
    ivec4 _m1;
};

void main()
{
    float _51 = 1.0;
    int _53 = 1;
    float _56 = degrees(1.0);
    float _57 = radians(1.0);
    vec4 _58 = degrees(vec4(0.0));
    vec4 _59 = radians(vec4(0.0));
    vec4 _60 = clamp(vec4(0.0), vec4(0.0), vec4(1.0));
    vec4 _62 = refract(vec4(0.0), vec4(0.0), 1.0);
    _11 _70;
    _70._m0 = modf(1.5, _70._m1);
    _11 _71;
    _71._m0 = modf(1.5, _71._m1);
    _11 _73;
    _73._m0 = modf(1.5, _73._m1);
    _12 _75;
    _75._m0 = modf(vec2(1.5), _75._m1);
    _13 _76;
    _76._m0 = modf(vec4(1.5), _76._m1);
    _12 _79;
    _79._m0 = modf(vec2(1.5), _79._m1);
    _14 _82;
    _82._m0 = frexp(1.5, _82._m1);
    _14 _83;
    _83._m0 = frexp(1.5, _83._m1);
    _14 _85;
    _85._m0 = frexp(1.5, _85._m1);
    _15 _87;
    _87._m0 = frexp(vec4(1.5), _87._m1);
}

