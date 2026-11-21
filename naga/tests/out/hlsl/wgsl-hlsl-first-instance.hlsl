struct NagaConstants {
    int first_vertex;
    int first_instance;
    uint other;
};
ConstantBuffer<NagaConstants> _NagaConstants: register(b0, space1);

struct Input {
    uint vertex_index : SV_VertexID;
    uint instance_index : SV_InstanceID;
};

struct VertexInput_copy_struct_members {
    uint instance_index_1 : SV_InstanceID;
    uint vertex_index_1 : SV_VertexID;
};

struct VertexInput_pass_struct_to_function {
    uint instance_index_2 : SV_InstanceID;
    uint vertex_index_2 : SV_VertexID;
};

struct VertexInput_copy_parameters {
    uint instance_index_3 : SV_InstanceID;
    uint vertex_index_3 : SV_VertexID;
};

float4 copy_struct_members(VertexInput_copy_struct_members vertexinput_copy_struct_members) : SV_Position
{
    Input in_ = { (_NagaConstants.first_vertex + vertexinput_copy_struct_members.vertex_index_1), (_NagaConstants.first_instance + vertexinput_copy_struct_members.instance_index_1) };
    uint vertex = in_.vertex_index;
    uint vertex_again = in_.vertex_index;
    uint instance = in_.instance_index;
    uint instance_again = in_.instance_index;
    return float4(float(vertex), float(instance), float(vertex_again), float(instance_again));
}

float4 pass_struct_to_function(VertexInput_pass_struct_to_function vertexinput_pass_struct_to_function) : SV_Position
{
    Input in_1 = { (_NagaConstants.first_vertex + vertexinput_pass_struct_to_function.vertex_index_2), (_NagaConstants.first_instance + vertexinput_pass_struct_to_function.instance_index_2) };
    Input in_2 = (Input)0;
    uint local = (uint)0;
    Input in_3 = (Input)0;
    uint local_1 = (uint)0;

    in_2 = in_1;
    Input _e1 = in_2;
    local = (_e1.vertex_index + _e1.instance_index);
    uint _e6 = local;
    in_3 = in_1;
    Input _e9 = in_3;
    local_1 = (_e9.vertex_index + _e9.instance_index);
    uint _e14 = local_1;
    return float4(float(_e6), float(_e14), 0.0, 1.0);
}

float4 copy_parameters(VertexInput_copy_parameters vertexinput_copy_parameters) : SV_Position
{
    uint vertex_index = (_NagaConstants.first_vertex + vertexinput_copy_parameters.vertex_index_3);
    uint instance_index = (_NagaConstants.first_instance + vertexinput_copy_parameters.instance_index_3);
    return float4(float(vertex_index), float(instance_index), float(vertex_index), float(instance_index));
}
