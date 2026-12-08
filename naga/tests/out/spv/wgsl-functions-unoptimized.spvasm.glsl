#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main()
{
    uint _11 = 0u;
    uint _20 = bitfieldExtract(3u, int(0u), int(8u));
    uint _21 = bitfieldExtract(4u, int(0u), int(8u));
    uint _24 = bitfieldExtract(3u, int(8u), int(8u));
    uint _25 = bitfieldExtract(4u, int(8u), int(8u));
    uint _28 = bitfieldExtract(3u, int(16u), int(8u));
    uint _29 = bitfieldExtract(4u, int(16u), int(8u));
    uint _32 = bitfieldExtract(3u, int(24u), int(8u));
    uint _33 = bitfieldExtract(4u, int(24u), int(8u));
    uint _15 = (((0u + (_20 * _21)) + (_24 * _25)) + (_28 * _29)) + (_32 * _33);
    uint _35 = 7u + _15;
    uint _36 = 8u + _15;
    _11 = (((0u + (bitfieldExtract(_35, int(0u), int(8u)) * bitfieldExtract(_36, int(0u), int(8u)))) + (bitfieldExtract(_35, int(8u), int(8u)) * bitfieldExtract(_36, int(8u), int(8u)))) + (bitfieldExtract(_35, int(16u), int(8u)) * bitfieldExtract(_36, int(16u), int(8u)))) + (bitfieldExtract(_35, int(24u), int(8u)) * bitfieldExtract(_36, int(24u), int(8u)));
}

