static float a = (float)0;

float naga_asinh(float arg) {
    float abs_arg = abs(arg);
    float res = abs_arg >= 4096.0 ? log(abs_arg) + 0.69314718 : log(abs_arg + sqrt(abs_arg * abs_arg + 1.0));
    return arg < 0.0 ? -res : res;
}

float naga_acosh(float arg) {
    return arg >= 4096.0 ? log(arg) + 0.69314718 : log(arg + sqrt(arg - 1.0) * sqrt(arg + 1.0));
}

void main_1()
{
    float b = (float)0;
    float c = (float)0;
    float d = (float)0;

    float _e4 = a;
    b = naga_asinh(_e4);
    float _e6 = a;
    c = naga_acosh(_e6);
    float _e8 = a;
    d = 0.5 * log((1.0 + _e8) / (1.0 - _e8));
    return;
}

void main()
{
    main_1();
}
