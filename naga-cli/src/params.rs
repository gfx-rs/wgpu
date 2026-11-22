//! Translation parameters assembled from parsed CLI arguments.

use crate::cli::{Args, InputKind, ShaderStageArg};
use anyhow::anyhow;
use naga::FastHashMap;

#[derive(Default)]
pub struct Parameters<'a> {
    pub validation_flags: naga::valid::ValidationFlags,
    pub bounds_check_policies: naga::proc::BoundsCheckPolicies,
    pub entry_point: Option<String>,
    pub keep_coordinate_space: bool,
    pub overrides: naga::back::PipelineConstants,
    pub spv_in: naga::front::spv::Options,
    pub spv_out: naga::back::spv::Options<'a>,
    pub dot: naga::back::dot::Options,
    pub msl: naga::back::msl::Options,
    pub glsl: naga::back::glsl::Options,
    pub hlsl: naga::back::hlsl::Options,
    pub hlsl_multisampled: bool,
    pub hlsl_fragment_entry_point: Option<String>,
    pub msl_pipeline: crate::config::MslPipeline,
    pub glsl_multiview: Option<core::num::NonZeroU32>,
    pub wgsl_explicit_types: bool,
    pub wgsl_parse_doc_comments: bool,
    /// Subgroup stages/operations the validator accepts; `None` means all.
    pub subgroup_stages: Option<naga::valid::ShaderStages>,
    pub subgroup_operations: Option<naga::valid::SubgroupOperationSet>,
    pub input_kind: Option<InputKind>,
    pub output_kind: Option<crate::cli::OutputKind>,
    pub shader_stage: Option<ShaderStageArg>,
    pub defines: FastHashMap<String, String>,
    pub capabilities: naga::valid::Capabilities,
    /// Whether to pass the entry point to `process_overrides` (drops unreachable items).
    pub compact: bool,
    /// With compaction, keep items that no entry point uses.
    pub compact_keep_unused: bool,
    /// Generate debug symbols (spv-out). Settable via flag or config.
    pub generate_debug_symbols: bool,
    /// Post-output tool hooks (settable via flag or config).
    pub spirv_val: bool,
    pub spirv_opt: bool,
    pub dxc: bool,
    pub spirv_val_path: Option<std::path::PathBuf>,
    pub spirv_opt_path: Option<std::path::PathBuf>,
    pub dxc_path: Option<std::path::PathBuf>,
    pub spirv_as_path: Option<std::path::PathBuf>,
    pub metallib: bool,
    pub xcrun_path: Option<std::path::PathBuf>,
    /// Output format for diagnostics/reflection (text or json).
    pub format: crate::cli::OutputFormat,
    /// Write the JSON document to this file instead of stdout.
    pub json_out: Option<String>,
    /// Write the pre-compaction IR to this path (implies compaction).
    pub before_compaction: Option<String>,
    /// Bulk-validation mode: treat all positional files as inputs to validate.
    pub bulk_validate: bool,
}

impl Parameters<'_> {
    pub fn validator(&self, capabilities: naga::valid::Capabilities) -> naga::valid::Validator {
        let mut validator = naga::valid::Validator::new(self.validation_flags, capabilities);
        validator
            .subgroup_stages(
                self.subgroup_stages
                    .unwrap_or(naga::valid::ShaderStages::all()),
            )
            .subgroup_operations(
                self.subgroup_operations
                    .unwrap_or(naga::valid::SubgroupOperationSet::all()),
            );
        validator
    }
}

pub fn build_parameters(args: &Args) -> anyhow::Result<Parameters<'static>> {
    let mut params = Parameters::default();

    if let Some(bits) = args.validate {
        params.validation_flags = naga::valid::ValidationFlags::from_bits(bits)
            .ok_or_else(|| anyhow!("Invalid validation flags: {bits}"))?;
    }

    if let Some(policy) = args.index_bounds_check_policy {
        params.bounds_check_policies.index = policy.to_policy();
    }
    params.bounds_check_policies.buffer = match args.buffer_bounds_check_policy {
        Some(p) => p.to_policy(),
        None => params.bounds_check_policies.index,
    };
    params.bounds_check_policies.image_load = match args.image_load_bounds_check_policy {
        Some(p) => p.to_policy(),
        None => params.bounds_check_policies.index,
    };

    params.overrides = args
        .overrides
        .iter()
        .flat_map(|o| o.pairs.iter().cloned())
        .collect();
    params.defines = args
        .defines
        .iter()
        .flat_map(|o| o.pairs.iter().cloned())
        .collect();

    params.spv_in = naga::front::spv::Options {
        adjust_coordinate_space: !args.keep_coordinate_space,
        strict_capabilities: args.spv_in_strict_capabilities,
        block_ctx_dump_prefix: args.spv_in_block_ctx_dir.clone(),
    };

    params.entry_point.clone_from(&args.entry_point);
    if let Some(version) = args.glsl_version {
        params.glsl.version = version.to_version();
    }
    if let Some(model) = args.hlsl_shader_model {
        params.hlsl.shader_model = model.to_model();
    }
    params.hlsl_multisampled = args.hlsl_multisampled;
    params
        .hlsl_fragment_entry_point
        .clone_from(&args.hlsl_fragment_entry_point);
    params.msl_pipeline.allow_and_force_point_size = args.msl_force_point_size;
    params.glsl_multiview = args.glsl_multiview;
    params.wgsl_explicit_types = args.wgsl_explicit_types;
    params.wgsl_parse_doc_comments = args.wgsl_parse_doc_comments;
    if let Some(version) = args.metal_version {
        params.msl.lang_version = version;
    }
    if let Some(version) = args.spirv_version {
        params.spv_out.lang_version = version;
    }
    params.keep_coordinate_space = args.keep_coordinate_space;
    params.dot.cfg_only = args.dot_cfg_only;

    params.spv_out.bounds_check_policies = params.bounds_check_policies;
    params.spv_out.flags.set(
        naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE,
        !params.keep_coordinate_space,
    );
    params.glsl.writer_flags.set(
        naga::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
        !params.keep_coordinate_space,
    );

    params.before_compaction = args.before_compaction.clone();
    params.compact = args.compact || args.before_compaction.is_some();
    params.compact_keep_unused = args.compact_keep_unused;
    params.generate_debug_symbols = args.generate_debug_symbols;
    params.spirv_val = args.spirv_val;
    params.spirv_opt = args.spirv_opt;
    params.dxc = args.dxc;
    params.spirv_val_path.clone_from(&args.spirv_val_path);
    params.spirv_opt_path.clone_from(&args.spirv_opt_path);
    params.dxc_path.clone_from(&args.dxc_path);
    params.spirv_as_path.clone_from(&args.spirv_as_path);
    params.metallib = args.metallib;
    params.xcrun_path.clone_from(&args.xcrun_path);
    params.format = args.format;
    params.json_out.clone_from(&args.json_out);
    params.bulk_validate = args.bulk_validate;
    params.capabilities = args.capabilities;

    // Apply CommonBackendOptions (fake_missing_bindings, force_loop_bounding,
    // ray_query_initialization_tracking) to the three backends that embed it.
    params.spv_out.common = args.common.clone();
    params.msl.common = args.common.clone();
    params.hlsl.common = args.common.clone();

    // Apply --zero-initialize-workgroup-memory to all four backends.
    if let Some(mode) = args.zero_initialize_workgroup_memory {
        params.spv_out.zero_initialize_workgroup_memory = mode;
        params.msl.zero_initialize_workgroup_memory = mode;
        params.hlsl.zero_initialize_workgroup_memory = mode;
        params.glsl.zero_initialize_workgroup_memory = mode;
    }

    // Bespoke overrides for fields in CommonBackendOptions that have their own CLI flags
    // (--task-limits, --validate-mesh-output). These run AFTER the .common copy so they win.
    params.spv_out.common.mesh_shader_primitive_indices_clamp = args.validate_mesh_output;
    params.spv_out.common.task_dispatch_limits = args.task_limits;
    params.msl.common.mesh_shader_primitive_indices_clamp = args.validate_mesh_output;
    params.msl.common.task_dispatch_limits = args.task_limits;
    params.hlsl.common.mesh_shader_primitive_indices_clamp = args.validate_mesh_output;
    params.hlsl.common.task_dispatch_limits = args.task_limits;

    params.input_kind = args.input_kind;
    params.output_kind = args.output_kind;
    params.shader_stage = args.shader_stage;

    Ok(params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Args;
    use clap::Parser;

    #[test]
    fn buffer_policy_defaults_to_index_policy() {
        let args =
            Args::try_parse_from(["naga", "--index-bounds-check-policy", "restrict", "in.wgsl"])
                .unwrap();
        let params = build_parameters(&args).unwrap();
        assert_eq!(
            params.bounds_check_policies.buffer,
            naga::proc::BoundsCheckPolicy::Restrict
        );
        assert_eq!(
            params.bounds_check_policies.image_load,
            naga::proc::BoundsCheckPolicy::Restrict
        );
    }

    #[test]
    fn invalid_validate_bits_error() {
        let args = Args::try_parse_from(["naga", "--validate", "255", "in.wgsl"]).unwrap();
        // 255 has bits outside ValidationFlags (all() = 0x3F = 63); build should error rather than panic.
        assert!(build_parameters(&args).is_err());
    }

    #[test]
    fn validate_mesh_output_false_disables_clamp() {
        // --validate-mesh-output false must be accepted as a valued option and propagate to all
        // three backend options.
        let args =
            Args::try_parse_from(["naga", "--validate-mesh-output", "false", "in.wgsl"]).unwrap();
        assert!(!args.validate_mesh_output);
        let params = build_parameters(&args).unwrap();
        assert!(!params.spv_out.common.mesh_shader_primitive_indices_clamp);
        assert!(!params.msl.common.mesh_shader_primitive_indices_clamp);
        assert!(!params.hlsl.common.mesh_shader_primitive_indices_clamp);

        // default (omitted) stays true
        let args_default = Args::try_parse_from(["naga", "in.wgsl"]).unwrap();
        assert!(args_default.validate_mesh_output);
        let params_default = build_parameters(&args_default).unwrap();
        assert!(
            params_default
                .spv_out
                .common
                .mesh_shader_primitive_indices_clamp
        );
        assert!(
            params_default
                .msl
                .common
                .mesh_shader_primitive_indices_clamp
        );
        assert!(
            params_default
                .hlsl
                .common
                .mesh_shader_primitive_indices_clamp
        );

        // explicit true also works
        let args_true =
            Args::try_parse_from(["naga", "--validate-mesh-output", "true", "in.wgsl"]).unwrap();
        assert!(args_true.validate_mesh_output);
    }

    #[test]
    fn force_loop_bounding_propagates() {
        // --force-loop-bounding false must propagate to all three backends.
        let args =
            Args::try_parse_from(["naga", "--force-loop-bounding", "false", "in.wgsl"]).unwrap();
        let params = build_parameters(&args).unwrap();
        assert!(!params.spv_out.common.force_loop_bounding);
        assert!(!params.msl.common.force_loop_bounding);
        assert!(!params.hlsl.common.force_loop_bounding);

        // default (omitted) must stay true on all three backends.
        let args_default = Args::try_parse_from(["naga", "in.wgsl"]).unwrap();
        let params_default = build_parameters(&args_default).unwrap();
        assert!(params_default.spv_out.common.force_loop_bounding);
        assert!(params_default.msl.common.force_loop_bounding);
        assert!(params_default.hlsl.common.force_loop_bounding);
    }

    #[test]
    fn fake_missing_bindings_propagates() {
        // --fake-missing-bindings false must propagate to all three backends.
        let args =
            Args::try_parse_from(["naga", "--fake-missing-bindings", "false", "in.wgsl"]).unwrap();
        let params = build_parameters(&args).unwrap();
        assert!(!params.spv_out.common.fake_missing_bindings);
        assert!(!params.msl.common.fake_missing_bindings);
        assert!(!params.hlsl.common.fake_missing_bindings);

        // default (omitted) must stay true on all three backends.
        let args_default = Args::try_parse_from(["naga", "in.wgsl"]).unwrap();
        let params_default = build_parameters(&args_default).unwrap();
        assert!(params_default.spv_out.common.fake_missing_bindings);
        assert!(params_default.msl.common.fake_missing_bindings);
        assert!(params_default.hlsl.common.fake_missing_bindings);
    }

    #[test]
    fn ray_query_initialization_tracking_propagates() {
        // --ray-query-initialization-tracking false must propagate to all three backends.
        let args = Args::try_parse_from([
            "naga",
            "--ray-query-initialization-tracking",
            "false",
            "in.wgsl",
        ])
        .unwrap();
        let params = build_parameters(&args).unwrap();
        assert!(!params.spv_out.common.ray_query_initialization_tracking);
        assert!(!params.msl.common.ray_query_initialization_tracking);
        assert!(!params.hlsl.common.ray_query_initialization_tracking);

        // default (omitted) must stay true on all three backends.
        let args_default = Args::try_parse_from(["naga", "in.wgsl"]).unwrap();
        let params_default = build_parameters(&args_default).unwrap();
        assert!(
            params_default
                .spv_out
                .common
                .ray_query_initialization_tracking
        );
        assert!(params_default.msl.common.ray_query_initialization_tracking);
        assert!(params_default.hlsl.common.ray_query_initialization_tracking);
    }

    #[test]
    fn task_limits_propagates() {
        // --task-limits X,Y must propagate to all three backends as Some(TaskDispatchLimits{..}).
        let args = Args::try_parse_from(["naga", "--task-limits", "8,16", "in.wgsl"]).unwrap();
        let params = build_parameters(&args).unwrap();
        let expected = Some(naga::back::TaskDispatchLimits {
            max_mesh_workgroups_per_dim: 8,
            max_mesh_workgroups_total: 16,
        });
        assert_eq!(params.spv_out.common.task_dispatch_limits, expected);
        assert_eq!(params.msl.common.task_dispatch_limits, expected);
        assert_eq!(params.hlsl.common.task_dispatch_limits, expected);

        // default (omitted) must stay None on all three backends.
        let args_default = Args::try_parse_from(["naga", "in.wgsl"]).unwrap();
        let params_default = build_parameters(&args_default).unwrap();
        assert_eq!(params_default.spv_out.common.task_dispatch_limits, None);
        assert_eq!(params_default.msl.common.task_dispatch_limits, None);
        assert_eq!(params_default.hlsl.common.task_dispatch_limits, None);
    }
}
