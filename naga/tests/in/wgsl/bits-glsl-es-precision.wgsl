// GLSL ES declares `bitCount`, `findLSB` and `findMSB` as returning `lowp int`.
// Conversions of, and arithmetic on, their results must still be done at 32 bits.

@group(0) @binding(0)
var<storage, read_write> buf: array<u32, 16>;

@compute @workgroup_size(1)
fn main() {
    let u = buf[0];
    let i = bitcast<i32>(u);

    buf[1] = (0u - firstTrailingBit(u)) << 27u;
    buf[2] = ~firstLeadingBit(u);
    buf[3] = countOneBits(u) << 16u;
    buf[4] = countTrailingZeros(u) << 16u;
    buf[5] = countLeadingZeros(u) << 16u;
    buf[6] = bitcast<u32>(firstTrailingBit(i) << 16u);
    buf[7] = bitcast<u32>(firstLeadingBit(i) << 16u);
    buf[8] = bitcast<u32>(countOneBits(i) << 16u);
    buf[9] = bitcast<u32>(countTrailingZeros(i) << 16u);
    buf[10] = bitcast<u32>(countLeadingZeros(i) << 16u);

    buf[11] = (countTrailingZeros(vec2(u)) << vec2(16u)).y;
    buf[12] = (countLeadingZeros(vec3(u)) << vec3(16u)).z;
    buf[13] = (~firstTrailingBit(vec4(u))).w;
    buf[14] = bitcast<u32>((countTrailingZeros(vec3(i)) << vec3(16u)).z);
    buf[15] = bitcast<u32>((countLeadingZeros(vec4(i)) << vec4(16u)).w);
}
