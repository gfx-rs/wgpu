struct B {
    a: f32,
    b: f32,
    va: vec4<f32>,
    vb: vec4<f32>,
    scalar_out: array<vec4<u32>, 7>,
    vector_out: array<vec4<u32>, 7>,
}

@group(0) @binding(0)
var<storage, read_write> buf: B;

fn main_1() {
    let _e11 = buf.a;
    let _e13 = buf.b;
    let _e15 = buf.va;
    let _e17 = buf.vb;
    buf.scalar_out[0u][0u] = select(0u, 1u, !(((_e11 < _e13) | (_e11 > _e13))));
    buf.vector_out[0u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), !(((_e15 < _e17) | (_e15 > _e17))));
    buf.scalar_out[1u][0u] = select(0u, 1u, !((_e11 == _e13)));
    buf.vector_out[1u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), !((_e15 == _e17)));
    buf.scalar_out[2u][0u] = select(0u, 1u, !((_e11 >= _e13)));
    buf.vector_out[2u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), !((_e15 >= _e17)));
    buf.scalar_out[3u][0u] = select(0u, 1u, !((_e11 <= _e13)));
    buf.vector_out[3u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), !((_e15 <= _e17)));
    buf.scalar_out[4u][0u] = select(0u, 1u, !((_e11 > _e13)));
    buf.vector_out[4u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), !((_e15 > _e17)));
    buf.scalar_out[5u][0u] = select(0u, 1u, !((_e11 < _e13)));
    buf.vector_out[5u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), !((_e15 < _e17)));
    buf.scalar_out[6u][0u] = select(0u, 1u, ((_e11 < _e13) | (_e11 > _e13)));
    buf.vector_out[6u] = select(vec4<u32>(0u, 0u, 0u, 0u), vec4<u32>(1u, 1u, 1u, 1u), ((_e15 < _e17) | (_e15 > _e17)));
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    main_1();
}
