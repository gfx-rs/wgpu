[numthreads(1, 1, 1)]
void main()
{
    uint packed = 12u;

    uint _e3 = packed;
    int phony = (int4(_e3, _e3 >> 8, _e3 >> 16, _e3 >> 24) << 24 >> 24)[int(2)];
    uint _e6 = packed;
    uint phony_1 = (uint4(_e6, _e6 >> 8, _e6 >> 16, _e6 >> 24) << 24 >> 24).y;
    return;
}
