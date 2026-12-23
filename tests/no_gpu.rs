//! Tests that never touch the GPU or the CUDA driver: error formatting and
//! conversions, PTX validation/codegen through the public API, argument layout
//! and launch-config validation that does not depend on a device.

use cuda_oxide_ptx::{
    binary_instruction, generate_binary_elementwise, generate_vector_add, generate_vector_mul,
    is_valid_kernel_name, validate_ptx, ArgList, BinaryOp, Dim3, Error, KernelParam, LaunchConfig,
    LoadOptions, ParamInfo, PtxInfo, PtxViolation, ScalarType, VECTOR_ADD_PTX,
};

#[test]
fn bundled_ptx_validates_and_exposes_metadata() {
    let info: PtxInfo = validate_ptx(VECTOR_ADD_PTX).expect("bundled PTX is valid");
    assert_eq!(info.version, (8, 0));
    assert_eq!(info.target, "sm_80");
    assert_eq!(info.address_size, Some(64));
    assert_eq!(info.entry_names(), vec!["vector_add"]);

    let entry = info.entry("vector_add").expect("entry");
    assert_eq!(entry.line, 21);
    let params: Vec<&ParamInfo> = entry.params.iter().collect();
    assert_eq!(params.len(), 4);
    assert_eq!(
        params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "c", "n"]
    );
    assert_eq!(params[0].type_spec, ".u64");
    assert_eq!(params[1].type_spec, ".u64");
    assert_eq!(params[2].type_spec, ".u64");
    assert_eq!(params[3].type_spec, ".u32");
    assert!(info.entry("vector_sub").is_none());
    assert!(info.to_string().contains("vector_add"));
}

#[test]
fn validation_violations_convert_into_error() {
    let source = ".target sm_80\n.entry k(.param .u64 a, .param .u32 a) { ret; }\n";
    let violations: Vec<PtxViolation> = validate_ptx(source).unwrap_err();
    assert!(violations.iter().any(|v| v.message.contains(".version")));
    assert!(violations.iter().any(|v| v.message.contains("duplicate parameter")));

    let err: Error = violations.into();
    assert!(matches!(err, Error::PtxValidation(_)));
    let text = err.to_string();
    assert!(text.starts_with("invalid PTX source:"), "{text}");
    assert!(text.contains("missing required .version"), "{text}");
    assert!(text.contains("line 2"), "{text}");
    assert_eq!(err.cuda_code(), None);
}

#[test]
fn error_display_formats_are_stable() {
    let e = Error::DriverUnavailable("nvcuda.dll: not found".into());
    assert_eq!(
        e.to_string(),
        "CUDA driver library could not be loaded: nvcuda.dll: not found"
    );

    let e = Error::JitCompilation {
        code: 218,
        name: "CUDA_ERROR_INVALID_PTX".into(),
        error_log: "ptxas fatal: bad".into(),
    };
    assert_eq!(
        e.to_string(),
        "CUDA JIT compilation failed (CUDA_ERROR_INVALID_PTX, code 218): ptxas fatal: bad"
    );
    assert_eq!(e.cuda_code(), Some(218));

    let e = Error::KernelNotFound { name: "nope".into() };
    assert_eq!(e.to_string(), "kernel function 'nope' was not found in the module");

    let e = Error::SizeOverflow("boom".into());
    assert_eq!(e.to_string(), "size overflow: boom");

    let e = Error::SizeMismatch("1 vs 2".into());
    assert_eq!(e.to_string(), "size mismatch: 1 vs 2");

    let e = Error::InvalidLaunchConfig("zero grid".into());
    assert_eq!(e.to_string(), "invalid launch configuration: zero grid");

    let e = Error::InvalidArgument("bad name".into());
    assert_eq!(e.to_string(), "invalid argument: bad name");

    let e = Error::PtxCodegen("bad identifier".into());
    assert_eq!(e.to_string(), "PTX code generation error: bad identifier");

    let e = Error::Unsupported("no cuMemGetInfo".into());
    assert_eq!(e.to_string(), "unsupported: no cuMemGetInfo");

    let io = std::io::Error::new(std::io::ErrorKind::NotFound, "missing.ptx");
    let e: Error = io.into();
    assert!(e.to_string().contains("missing.ptx"), "{e}");
}

#[test]
fn generated_ptx_validates_through_public_api() {
    let gen_add = generate_vector_add();
    let gen_mul = generate_vector_mul();
    assert_eq!(gen_add, generate_binary_elementwise("vector_add", BinaryOp::Add, ScalarType::F32).unwrap());
    assert_eq!(gen_mul, generate_binary_elementwise("vector_mul", BinaryOp::Mul, ScalarType::F32).unwrap());

    for ptx in [gen_add.as_str(), gen_mul.as_str()] {
        let info = validate_ptx(ptx).expect("generated PTX validates");
        assert_eq!(info.version, (8, 0));
        assert_eq!(info.target, "sm_80");
        assert_eq!(info.address_size, Some(64));
        assert_eq!(info.entries.len(), 1);
        assert_eq!(info.entries[0].params.len(), 4);
    }

    for op in BinaryOp::ALL {
        for ty in ScalarType::ALL {
            let name = ty.kernel_name(op);
            let ptx = generate_binary_elementwise(name, op, ty).unwrap();
            let info = validate_ptx(&ptx).unwrap();
            assert_eq!(info.entry_names(), vec![name]);
            assert!(ptx.contains(&binary_instruction(op, ty)));
            assert!(ptx.contains(&format!("mul.wide.u32 %rd4, %r2, {};", ty.byte_size())));
            assert!(ptx.is_ascii(), "generated PTX must stay ASCII for ptxas");
        }
    }

    assert!(is_valid_kernel_name("vector_add"));
    assert!(is_valid_kernel_name("_k$1"));
    assert!(!is_valid_kernel_name(""));
    assert!(!is_valid_kernel_name("1k"));
    assert!(!is_valid_kernel_name("a b"));
    let err = generate_binary_elementwise("bad name", BinaryOp::Add, ScalarType::F32).unwrap_err();
    assert!(matches!(err, Error::PtxCodegen(_)));

    assert_eq!(BinaryOp::Add.mnemonic(), "add");
    assert_eq!(BinaryOp::Sub.symbol(), '-');
    assert_eq!(ScalarType::F64.byte_size(), 8);
    assert!(ScalarType::F32.is_float());
    assert!(!ScalarType::S32.is_float());
}

#[test]
fn arg_list_public_api_tracks_argument_count() {
    let mut args = ArgList::new();
    assert!(args.is_empty());
    assert_eq!(args.len(), 0);
    args.push_u32(1);
    args.push_i32(-1);
    args.push_u64(u64::MAX);
    args.push_i64(i64::MIN);
    args.push_f32(0.5);
    args.push_f64(-0.25);
    assert_eq!(args.len(), 6);

    let mut via_trait = ArgList::new();
    1u8.encode(&mut via_trait);
    2u16.encode(&mut via_trait);
    3u32.encode(&mut via_trait);
    4u64.encode(&mut via_trait);
    (-1i8).encode(&mut via_trait);
    (-2i16).encode(&mut via_trait);
    (-3i32).encode(&mut via_trait);
    (-4i64).encode(&mut via_trait);
    1.5f32.encode(&mut via_trait);
    2.5f64.encode(&mut via_trait);
    assert_eq!(via_trait.len(), 10);
}

#[test]
fn dim3_and_launch_config_without_a_device() {
    assert_eq!(Dim3::default(), Dim3::new(1, 1, 1));
    assert_eq!(Dim3::d1(64), Dim3::new(64, 1, 1));
    assert_eq!(Dim3::d2(8, 4), Dim3::new(8, 4, 1));
    assert_eq!(Dim3::new(2, 3, 4).product(), 24);

    let cfg = LaunchConfig::for_1d(1_000_000, 256).unwrap();
    assert_eq!(cfg.grid, Dim3::new(3907, 1, 1)); // ceil(1_000_000 / 256)
    assert_eq!(cfg.block, Dim3::new(256, 1, 1));
    assert_eq!(cfg.threads_per_block(), 256);
    assert_eq!(cfg.total_blocks(), 3907);

    let cfg = LaunchConfig::new(Dim3::d2(4, 2), Dim3::new(16, 16, 1)).with_shared_mem(2048);
    assert_eq!(cfg.shared_mem_bytes, 2048);
    assert_eq!(cfg.total_blocks(), 8);
    assert_eq!(cfg.threads_per_block(), 256);

    assert!(matches!(LaunchConfig::for_1d(0, 256), Err(Error::InvalidLaunchConfig(_))));
    assert!(matches!(LaunchConfig::for_1d(256, 0), Err(Error::InvalidLaunchConfig(_))));
    assert!(matches!(
        LaunchConfig::for_1d(usize::MAX, 1),
        Err(Error::InvalidLaunchConfig(_))
    ));
}

#[test]
fn load_options_defaults_without_gpu() {
    let options = LoadOptions::default();
    assert_eq!(options.optimization_level, None);
    assert_eq!(options.max_registers, None);
    assert!(!options.verbose_log);
    assert!(options.error_log_bytes > 0);
    assert!(options.info_log_bytes > 0);

    let custom = LoadOptions::new()
        .with_optimization_level(3)
        .with_max_registers(48)
        .with_verbose_log(true)
        .with_error_log_bytes(1234)
        .with_info_log_bytes(5678);
    assert_eq!(custom.optimization_level, Some(3));
    assert_eq!(custom.max_registers, Some(48));
    assert!(custom.verbose_log);
    assert_eq!(custom.error_log_bytes, 1234);
    assert_eq!(custom.info_log_bytes, 5678);
}

#[test]
fn ptx_entry_and_param_layout_is_stable() {
    // Layout of the public metadata types (size/alignment) and their fields.
    let entry = cuda_oxide_ptx::EntryInfo {
        name: "k".into(),
        params: vec![ParamInfo {
            name: "p".into(),
            type_tokens: vec![".u64".into()],
            type_spec: ".u64".into(),
            is_pointer: false,
            array_len: None,
        }],
        line: 1,
    };
    assert_eq!(entry.params[0].name, "p");
    assert_eq!(std::mem::size_of::<ScalarType>(), 1);
    assert_eq!(std::mem::size_of::<BinaryOp>(), 1);
    assert_eq!(std::mem::size_of::<Dim3>(), 12);
    assert_eq!(std::mem::size_of::<LaunchConfig>(), 28);
    assert_eq!(
        std::mem::size_of::<PtxViolation>(),
        std::mem::size_of::<usize>() + std::mem::size_of::<String>()
    );
}

#[test]
fn driver_unavailable_error_does_not_panic_when_formatting() {
    // Constructing the error type is pure Rust; whether the real driver is
    // present or not, the message must be readable.
    let err = Error::DriverUnavailable("simulated missing nvcuda.dll".into());
    assert!(err.to_string().contains("simulated missing nvcuda.dll"));
    assert!(err.cuda_code().is_none());
}
