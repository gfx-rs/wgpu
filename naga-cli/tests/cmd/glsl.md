## --glsl-version

```console
$ naga --entry-point fs_main --glsl-version es300 tests/in/tri.wgsl - --output-kind frag
#version 300 es

precision highp float;
precision highp int;

layout(std140) uniform type_block_0Fragment { vec4 _group_0_binding_0_fs; };

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 _e1 = _group_0_binding_0_fs;
    _fs2p_location0 = _e1;
    return;
}


$ naga --entry-point fs_main --profile core330 tests/in/tri.wgsl - --output-kind frag
#version 330 core
layout(std140) uniform type_block_0Fragment { vec4 _group_0_binding_0_fs; };

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 _e1 = _group_0_binding_0_fs;
    _fs2p_location0 = _e1;
    return;
}


$ naga --entry-point fs_main --glsl-version webgl tests/in/tri.wgsl - --output-kind frag
#version 300 es

precision highp float;
precision highp int;

layout(std140) uniform type_block_0Fragment { vec4 _group_0_binding_0_fs; };

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 _e1 = _group_0_binding_0_fs;
    _fs2p_location0 = _e1;
    return;
}


$ naga --entry-point fs_main --glsl-version es tests/in/tri.wgsl - --output-kind frag
#version 310 es

precision highp float;
precision highp int;

layout(std140) uniform type_block_0Fragment { vec4 _group_0_binding_0_fs; };

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 _e1 = _group_0_binding_0_fs;
    _fs2p_location0 = _e1;
    return;
}


$ naga --entry-point fs_main --glsl-version es330 tests/in/tri.wgsl - --output-kind frag
? 2
error: invalid value 'es330' for '--glsl-version <GLSL_VERSION>'
  [possible values: core140, core150, core330, core400, core410, core420, core430, core440, core450, core460, es300, es310, es320, webgl]

  tip: a similar value exists: 'es320'

For more information, try '--help'.

$ naga --entry-point fs_main --glsl-version core999 tests/in/tri.wgsl - --output-kind frag
? 2
error: invalid value 'core999' for '--glsl-version <GLSL_VERSION>'
  [possible values: core140, core150, core330, core400, core410, core420, core430, core440, core450, core460, es300, es310, es320, webgl]

  tip: a similar value exists: 'core460'

For more information, try '--help'.

$ naga --entry-point fs_main --glsl-version corefoo tests/in/tri.wgsl - --output-kind frag
? 2
error: invalid value 'corefoo' for '--glsl-version <GLSL_VERSION>'
  [possible values: core140, core150, core330, core400, core410, core420, core430, core440, core450, core460, es300, es310, es320, webgl]

  tip: a similar value exists: 'core460'

For more information, try '--help'.

```

## --glsl-multiview

```console
$ naga --glsl-version webgl --glsl-multiview 2 tests/in/multiview.wgsl - --output-kind vert
#version 300 es
#extension GL_OVR_multiview2 : require

precision highp float;
precision highp int;

layout(num_views = 2) in;


void main() {
    uint v = gl_ViewID_OVR;
    gl_Position = vec4(float(v));
    gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);
    return;
}


$ naga --glsl-version webgl tests/in/multiview.wgsl - --output-kind vert
#version 300 es
#extension GL_OVR_multiview2 : require

precision highp float;
precision highp int;


void main() {
    uint v = gl_ViewID_OVR;
    gl_Position = vec4(float(v));
    gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);
    return;
}


$ naga tests/in/multiview.wgsl - --config-json '{"output_kind": "vert", "glsl_multiview": 2, "glsl_out": {"version": {"Embedded": {"version": 300, "is_webgl": true}}}}'
#version 300 es
#extension GL_OVR_multiview2 : require

precision highp float;
precision highp int;

layout(num_views = 2) in;


void main() {
    uint v = gl_ViewID_OVR;
    gl_Position = vec4(float(v));
    gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);
    return;
}


```

## GLSL input defines

```console
$ naga --input-kind glsl --shader-stage frag tests/in/ifdef.frag - --output-kind wgsl
struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

var<private> color: vec4<f32>;

fn main_1() {
    color = vec4<f32>(0f, 1f, 0f, 1f);
    return;
}

@fragment
fn main() -> FragmentOutput {
    main_1();
    let _e3 = color;
    return FragmentOutput(_e3);
}

$ naga --input-kind glsl --shader-stage frag -D FOO=1 tests/in/ifdef.frag - --output-kind wgsl
struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

var<private> color: vec4<f32>;

fn main_1() {
    color = vec4<f32>(1f, 0f, 0f, 1f);
    return;
}

@fragment
fn main() -> FragmentOutput {
    main_1();
    let _e3 = color;
    return FragmentOutput(_e3);
}

```
