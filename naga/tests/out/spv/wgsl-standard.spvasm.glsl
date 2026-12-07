#version 460

layout(location = 0) out vec4 _10;

void main()
{
    vec4 _18 = vec4(0.0);
    bool _22 = false;
    vec4 _15 = vec4(0.0);
    vec4 _20 = vec4(0.0);
    _15 = dFdxCoarse(gl_FragCoord);
    _18 = dFdyCoarse(gl_FragCoord);
    _20 = fwidthCoarse(gl_FragCoord);
    _15 = dFdxFine(gl_FragCoord);
    _18 = dFdyFine(gl_FragCoord);
    _20 = fwidthFine(gl_FragCoord);
    _15 = dFdx(gl_FragCoord);
    _18 = dFdy(gl_FragCoord);
    _20 = fwidth(gl_FragCoord);
    _22 = true;
    _10 = (_15 + _18) * _20;
}

