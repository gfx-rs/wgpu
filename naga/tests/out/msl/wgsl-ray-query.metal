// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct RayIntersection {
    uint kind;
    float t;
    uint instance_custom_data;
    uint instance_index;
    uint sbt_record_offset;
    uint geometry_index;
    uint primitive_index;
    metal::float2 barycentrics;
    bool front_face;
    char _pad9[11];
    metal::float4x3 object_to_world;
    metal::float4x3 world_to_object;
};
struct RayDesc {
    uint flags;
    uint cull_mask;
    float tmin;
    float tmax;
    metal::float3 origin;
    metal::float3 dir;
};
struct Output {
    uint visible;
    char _pad1[12];
    metal::float3 normal;
};
RayIntersection ray_query_get_intersection_true(metal::raytracing::intersection_query<metal::raytracing::instancing, metal::raytracing::triangle_data> intersector
, uint intersector_tracker
) {
    RayIntersection intersection = RayIntersection {};
    if (((intersector_tracker & 4) == 4)) {
        metal::raytracing::intersection_type ty = intersector.get_committed_intersection_type();
        if (ty == metal::raytracing::intersection_type::triangle) {
            intersection.kind = 1;
            intersection.barycentrics = intersector.get_committed_triangle_barycentric_coord();
            intersection.front_face = intersector.is_committed_triangle_front_facing();
        } else if (ty == metal::raytracing::intersection_type::bounding_box) {
            intersection.kind = 2;
        }
        if (ty != metal::raytracing::intersection_type::none) {
            intersection.t = intersector.get_committed_distance();
            intersection.instance_custom_data = intersector.get_committed_user_instance_id();
            intersection.instance_index = intersector.get_committed_instance_id();
            intersection.geometry_index = intersector.get_committed_geometry_id();
            intersection.primitive_index = intersector.get_committed_primitive_id();
            intersection.object_to_world = intersector.get_committed_object_to_world_transform();
            intersection.world_to_object = intersector.get_committed_world_to_object_transform();
        }
    }
    return intersection;
}

[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  metal::raytracing::instance_acceleration_structure acc_struct [[user(fake0)]]
, device Output& output [[user(fake0)]]
) {
    metal::float3 pos = {};
    metal::float3 dir = {};
    metal::raytracing::intersection_query<metal::raytracing::instancing, metal::raytracing::triangle_data> rq = {};
    uint naga_query_init_tracker_for_rq = 0u;
    float naga_query_tmax_tracker_for_rq = 0.0;
    RayIntersection local = {};
    metal::float3 world_point = {};
    RayIntersection intersection = {};
    metal::float3 local_1 = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    metal::float3 pos_1 = metal::float3(0.0);
    metal::float3 dir_1 = metal::float3(0.0, 1.0, 0.0);
    pos = pos_1;
    metal::float3 _e7 = pos;
    dir = dir_1;
    metal::float3 _e9 = dir;
    RayDesc _e14 = RayDesc {4u, 255u, 0.1, 100.0, _e7, _e9};
    {
        RayDesc desc = _e14;
        metal::raytracing::intersection_params params;
        metal::raytracing::opacity_cull_mode cull_mode = 
            (desc.flags & 64) != 0 ? metal::raytracing::opacity_cull_mode::opaque : (
                (desc.flags & 128) != 0 ? metal::raytracing::opacity_cull_mode::non_opaque : metal::raytracing::opacity_cull_mode::none
            );
        params.set_opacity_cull_mode(cull_mode);
        bool force_opacity = cull_mode == metal::raytracing::opacity_cull_mode::none;
        if (force_opacity) {
            params.force_opacity(
                (desc.flags & 1) != 0 ? metal::raytracing::forced_opacity::opaque : (
                    (desc.flags & 2) != 0 ? metal::raytracing::forced_opacity::non_opaque : metal::raytracing::forced_opacity::none
                )
            );
        }
        params.accept_any_intersection((desc.flags & 4) != 0);
        metal::raytracing::ray ray = metal::raytracing::ray(desc.origin, desc.dir, desc.tmin, desc.tmax);
        bool invalid_nan_infs = ((as_type<uint>(desc.origin.x) & 2139095040) == 2139095040) || ((as_type<uint>(desc.origin.y) & 2139095040) == 2139095040) || ((as_type<uint>(desc.origin.z) & 2139095040) == 2139095040) || ((as_type<uint>(desc.dir.x) & 2139095040) == 2139095040) || ((as_type<uint>(desc.dir.y) & 2139095040) == 2139095040) || ((as_type<uint>(desc.dir.z) & 2139095040) == 2139095040) || ((as_type<uint>(desc.tmin) & 2139095040) == 2139095040) || (((as_type<uint>(desc.tmax) & 2139095040) == 2139095040) && ((as_type<uint>(desc.tmax) & 0x7fffff) != 0));
        bool invalid_t = (desc.tmin > desc.tmax) || (desc.tmin < 0.0);
        bool invalid_dir = metal::all(metal::abs(desc.dir) == 0.0);
        if (!(invalid_dir || invalid_t || invalid_nan_infs)) {
            rq.reset(ray,acc_struct, desc.cull_mask, params);
            naga_query_init_tracker_for_rq = 1;
            naga_query_tmax_tracker_for_rq = desc.tmax;
        }
    }
    while(true) {
        {
            metal::uint2 _e18 = loop_bound;
            loop_bound = _e18 - metal::uint2((_e18.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e18 == metal::uint2(0u))) {
                break;
            }
        }
        bool _e63 = false;
        if (((naga_query_init_tracker_for_rq & 1) == 1) && !((naga_query_init_tracker_for_rq & 4) == 4)) {
            _e63 = rq.next();
            naga_query_init_tracker_for_rq = naga_query_init_tracker_for_rq | (_e63 ? 2: 6);
        }
        if (_e63) {
        } else {
            break;
        }
    }
    local = ray_query_get_intersection_true(rq, naga_query_init_tracker_for_rq);
    RayIntersection intersection_1 = local;
    output.visible = static_cast<uint>(intersection_1.kind == 0u);
    world_point = dir_1 * intersection_1.t;
    metal::float3 _e42 = world_point;
    intersection = intersection_1;
    RayIntersection _e44 = intersection;
    local_1 = metal::normalize(_e42 - (_e44.object_to_world * metal::float4(metal::normalize((_e44.world_to_object * metal::float4(_e42, 1.0)).xy) * 2.4, 0.0, 1.0)));
    metal::float3 _e61 = local_1;
    output.normal = _e61;
    return;
}

RayIntersection ray_query_get_intersection_false(metal::raytracing::intersection_query<metal::raytracing::instancing, metal::raytracing::triangle_data> intersector
, uint intersector_tracker
) {
    RayIntersection intersection = RayIntersection {};
    if (((intersector_tracker & 2) == 2) && !((intersector_tracker & 4) == 4)) {
        metal::raytracing::intersection_type ty = intersector.get_candidate_intersection_type();
        if (ty == metal::raytracing::intersection_type::triangle) {
            intersection.kind = 1;
            intersection.t = intersector.get_candidate_triangle_distance();
            intersection.barycentrics = intersector.get_candidate_triangle_barycentric_coord();
            intersection.front_face = intersector.is_candidate_triangle_front_facing();
        } else if (ty == metal::raytracing::intersection_type::bounding_box) {
            intersection.kind = 3;
        }
        if (ty != metal::raytracing::intersection_type::none) {
            intersection.instance_custom_data = intersector.get_candidate_user_instance_id();
            intersection.instance_index = intersector.get_candidate_instance_id();
            intersection.geometry_index = intersector.get_candidate_geometry_id();
            intersection.primitive_index = intersector.get_candidate_primitive_id();
            intersection.object_to_world = intersector.get_candidate_object_to_world_transform();
            intersection.world_to_object = intersector.get_candidate_world_to_object_transform();
        }
    }
    return intersection;
}

[[max_total_threads_per_threadgroup(1)]] kernel void main_candidate(
  metal::raytracing::instance_acceleration_structure acc_struct [[user(fake0)]]
) {
    metal::raytracing::intersection_query<metal::raytracing::instancing, metal::raytracing::triangle_data> rq_1 = {};
    uint naga_query_init_tracker_for_rq_1 = 0u;
    float naga_query_tmax_tracker_for_rq_1 = 0.0;
    metal::float3 pos_2 = metal::float3(0.0);
    metal::float3 dir_2 = metal::float3(0.0, 1.0, 0.0);
    RayDesc _e12 = RayDesc {4u, 255u, 0.1, 100.0, pos_2, dir_2};
    {
        RayDesc desc = _e12;
        metal::raytracing::intersection_params params;
        metal::raytracing::opacity_cull_mode cull_mode = 
            (desc.flags & 64) != 0 ? metal::raytracing::opacity_cull_mode::opaque : (
                (desc.flags & 128) != 0 ? metal::raytracing::opacity_cull_mode::non_opaque : metal::raytracing::opacity_cull_mode::none
            );
        params.set_opacity_cull_mode(cull_mode);
        bool force_opacity = cull_mode == metal::raytracing::opacity_cull_mode::none;
        if (force_opacity) {
            params.force_opacity(
                (desc.flags & 1) != 0 ? metal::raytracing::forced_opacity::opaque : (
                    (desc.flags & 2) != 0 ? metal::raytracing::forced_opacity::non_opaque : metal::raytracing::forced_opacity::none
                )
            );
        }
        params.accept_any_intersection((desc.flags & 4) != 0);
        metal::raytracing::ray ray = metal::raytracing::ray(desc.origin, desc.dir, desc.tmin, desc.tmax);
        bool invalid_nan_infs = ((as_type<uint>(desc.origin.x) & 2139095040) == 2139095040) || ((as_type<uint>(desc.origin.y) & 2139095040) == 2139095040) || ((as_type<uint>(desc.origin.z) & 2139095040) == 2139095040) || ((as_type<uint>(desc.dir.x) & 2139095040) == 2139095040) || ((as_type<uint>(desc.dir.y) & 2139095040) == 2139095040) || ((as_type<uint>(desc.dir.z) & 2139095040) == 2139095040) || ((as_type<uint>(desc.tmin) & 2139095040) == 2139095040) || (((as_type<uint>(desc.tmax) & 2139095040) == 2139095040) && ((as_type<uint>(desc.tmax) & 0x7fffff) != 0));
        bool invalid_t = (desc.tmin > desc.tmax) || (desc.tmin < 0.0);
        bool invalid_dir = metal::all(metal::abs(desc.dir) == 0.0);
        if (!(invalid_dir || invalid_t || invalid_nan_infs)) {
            rq_1.reset(ray,acc_struct, desc.cull_mask, params);
            naga_query_init_tracker_for_rq_1 = 1;
            naga_query_tmax_tracker_for_rq_1 = desc.tmax;
        }
    }
    RayIntersection intersection_2 = ray_query_get_intersection_false(rq_1, naga_query_init_tracker_for_rq_1);
    if (intersection_2.kind == 3u) {
        if (((naga_query_init_tracker_for_rq_1 & 2) == 2) && !((naga_query_init_tracker_for_rq_1 & 4) == 4)){
            float t = 10.0;
            float current_max_t = naga_query_tmax_tracker_for_rq_1;
            if (rq_1.get_committed_intersection_type() != metal::raytracing::intersection_type::none) {
                current_max_t = rq_1.get_committed_distance();
            }
            if (rq_1.get_candidate_intersection_type() == metal::raytracing::intersection_type::bounding_box && (rq_1.get_ray_min_distance() <= t) && (t <= current_max_t)) {
                rq_1.commit_bounding_box_intersection(t);
            }
        }
        return;
    } else {
        if (intersection_2.kind == 1u) {
            if (((naga_query_init_tracker_for_rq_1 & 2) == 2) && !((naga_query_init_tracker_for_rq_1 & 4) == 4)) {
                if (rq_1.get_candidate_intersection_type() == metal::raytracing::intersection_type::triangle) {
            rq_1.commit_triangle_intersection();
                }
            }
            return;
        } else {
            if (((naga_query_init_tracker_for_rq_1 & 2) == 2) && !((naga_query_init_tracker_for_rq_1 & 4) == 4)) {
                rq_1.abort();
            }
            return;
        }
    }
}
