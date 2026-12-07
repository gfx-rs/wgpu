// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_1 {
    metal::float4 inner[2];
};
struct TaskPayload {
    type_1 colors;
    bool visible;
    char _pad2[15];
};
struct VertexOutput {
    metal::float4 position;
    metal::float4 color;
};
struct PrimitiveOutput {
    metal::uint3 indices;
};
struct type_5 {
    VertexOutput inner[3];
};
struct type_6 {
    PrimitiveOutput inner[1];
};
struct MeshOutput {
    type_5 vertices;
    type_6 primitives;
    uint vertex_count;
    uint primitive_count;
    char _pad4[8];
};

struct ts_mainInput {
};
metal::uint3 _ts_main(
  uint local_invocation_index
, object_data TaskPayload& taskPayload
) {
    uint zero_init_index = {};
    zero_init_index = local_invocation_index;
    while(true) {
        uint _e25 = zero_init_index;
        if (_e25 >= 2u) {
            break;
        }
        taskPayload.colors.inner[_e25] = metal::float4 {};
        zero_init_index = _e25 + 1u;
    }
    if (local_invocation_index == 0u) {
        taskPayload.visible = false;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::threadgroup_barrier(metal::mem_flags::mem_object_data);
    taskPayload.colors.inner[0] = metal::float4(1.0, 0.0, 0.0, 1.0);
    taskPayload.colors.inner[1] = metal::float4(0.0, 1.0, 0.0, 1.0);
    taskPayload.visible = true;
    return metal::uint3(1u, 1u, 1u);
}

[[object]] void ts_main(
  metal::mesh_grid_properties nagaMeshGrid
, uint local_invocation_index [[thread_index_in_threadgroup]]
, object_data TaskPayload& taskPayload [[payload]]
) {
    uint3 nagaGridSize = _ts_main(local_invocation_index, taskPayload);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::threadgroup_barrier(metal::mem_flags::mem_object_data);
    if (local_invocation_index == 0u) {
        if (
            nagaGridSize.x > 256u ||
            nagaGridSize.y > 256u ||
            nagaGridSize.z > 256u ||
            metal::mulhi(nagaGridSize.x, nagaGridSize.y) != 0u ||
            metal::mulhi(nagaGridSize.x * nagaGridSize.y, nagaGridSize.z) != 0u ||
            (nagaGridSize.x * nagaGridSize.y * nagaGridSize.z) > 1024u
        ) {
            nagaGridSize = metal::uint3(0u);
        }
        nagaMeshGrid.set_threadgroups_per_grid(nagaGridSize);
    }
    return;
}

struct ms_mainInput {
};
struct ms_mainVertexOutput {
    metal::float4 position [[position]];
    metal::float4 color [[user(loc0), center_perspective]];
};
struct ms_mainPrimitiveOutput {
};
void _ms_main(
  uint local_invocation_index_1
, object_data TaskPayload const& taskPayload
, threadgroup MeshOutput& mesh_output
) {
    metal::float4 local = {};
    metal::float4 local_1 = {};
    metal::float4 local_2 = {};
    uint zero_init_index_1 = {};
    zero_init_index_1 = local_invocation_index_1;
    while(true) {
        uint _e2 = zero_init_index_1;
        if (_e2 >= 3u) {
            break;
        }
        mesh_output.vertices.inner[_e2] = VertexOutput {};
        zero_init_index_1 = _e2 + 1u;
    }
    mesh_output.primitives.inner[local_invocation_index_1] = PrimitiveOutput {};
    if (local_invocation_index_1 == 0u) {
        mesh_output.vertex_count = 0u;
        mesh_output.primitive_count = 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::threadgroup_barrier(metal::mem_flags::mem_object_data);
    mesh_output.vertex_count = 3u;
    mesh_output.primitive_count = 1u;
    mesh_output.vertices.inner[0].position = metal::float4(0.0, 1.0, 0.0, 1.0);
    metal::float4 _e39 = taskPayload.colors.inner[0];
    local = _e39;
    metal::float4 _e41 = local;
    mesh_output.vertices.inner[0].color = _e41;
    mesh_output.vertices.inner[1].position = metal::float4(-1.0, -1.0, 0.0, 1.0);
    metal::float4 _e58 = taskPayload.colors.inner[1];
    local_1 = _e58;
    metal::float4 _e60 = local_1;
    mesh_output.vertices.inner[1].color = _e60;
    mesh_output.vertices.inner[2].position = metal::float4(1.0, -1.0, 0.0, 1.0);
    metal::float4 _e77 = taskPayload.colors.inner[0];
    local_2 = _e77;
    metal::float4 _e79 = local_2;
    mesh_output.vertices.inner[2].color = _e79;
    mesh_output.primitives.inner[0].indices = metal::uint3(0u, 1u, 2u);
    return;
}
[[mesh]] void ms_main(
  metal::mesh<ms_mainVertexOutput, ms_mainPrimitiveOutput, 3, 1, metal::topology::triangle> meshOutput
, uint local_invocation_index_1 [[thread_index_in_threadgroup]]
, object_data TaskPayload const& taskPayload [[payload]]
) {
    threadgroup MeshOutput mesh_output;
    _ms_main(local_invocation_index_1, taskPayload, mesh_output);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::threadgroup_barrier(metal::mem_flags::mem_object_data);
    for(uint vertexIndex = local_invocation_index_1; vertexIndex < metal::min(mesh_output.vertex_count, 3u); vertexIndex += 1) {
        ms_mainVertexOutput vertex_;
        vertex_.position = mesh_output.vertices.inner[vertexIndex].position;
        vertex_.color = mesh_output.vertices.inner[vertexIndex].color;
        meshOutput.set_vertex(vertexIndex, vertex_);
    }
    for(uint primitiveIndex = local_invocation_index_1; primitiveIndex < metal::min(mesh_output.primitive_count, 1u); primitiveIndex += 1) {
        ms_mainPrimitiveOutput primitive;
        meshOutput.set_index(primitiveIndex * 3 + 0, mesh_output.primitives.inner[primitiveIndex].indices.x);
        meshOutput.set_index(primitiveIndex * 3 + 1, mesh_output.primitives.inner[primitiveIndex].indices.y);
        meshOutput.set_index(primitiveIndex * 3 + 2, mesh_output.primitives.inner[primitiveIndex].indices.z);
        meshOutput.set_primitive(primitiveIndex, primitive);
    }
    if (local_invocation_index_1 == 0u) {
        meshOutput.set_primitive_count(metal::min(mesh_output.primitive_count, 1u));
    }
}
