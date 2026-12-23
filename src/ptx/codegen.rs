//! PTX emitter for simple elementwise binary kernels:
//! `c[i] = a[i] <op> b[i]`, with a bounds check so any length is safe.
//!
//! The generated text targets PTX ISA 8.0 and `sm_80`, which is forward
//! compatible with every newer architecture (the CUDA driver JIT compiles it
//! for the actual GPU, e.g. `sm_89` on Ada).
//!
//! ```
//! use cuda_oxide_ptx::ptx::codegen::{generate_binary_elementwise, BinaryOp, ScalarType};
//! use cuda_oxide_ptx::ptx::validate_ptx;
//!
//! let ptx = generate_binary_elementwise("vector_mul", BinaryOp::Mul, ScalarType::F32).unwrap();
//! let info = validate_ptx(&ptx).unwrap();
//! assert_eq!(info.entry_names(), vec!["vector_mul"]);
//! assert!(ptx.contains("mul.f32"));
//! ```

use std::fmt::{self, Write as _};
use std::str::FromStr;

use crate::error::{Error, Result};

/// Binary arithmetic operation applied elementwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 4] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
    ];

    /// The PTX instruction name (without type suffix), e.g. `"add"`.
    pub fn mnemonic(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
        }
    }

    /// The usual mathematical symbol for the operation.
    pub fn symbol(self) -> char {
        match self {
            BinaryOp::Add => '+',
            BinaryOp::Sub => '-',
            BinaryOp::Mul => '*',
            BinaryOp::Div => '/',
        }
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

impl FromStr for BinaryOp {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "add" | "+" => Ok(BinaryOp::Add),
            "sub" | "-" => Ok(BinaryOp::Sub),
            "mul" | "*" => Ok(BinaryOp::Mul),
            "div" | "/" => Ok(BinaryOp::Div),
            other => Err(Error::PtxCodegen(format!(
                "unknown binary operation '{other}' (expected add, sub, mul or div)"
            ))),
        }
    }
}

/// Scalar element type of a generated kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarType {
    F32,
    F64,
    U32,
    S32,
}

impl ScalarType {
    pub const ALL: [ScalarType; 4] = [
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::U32,
        ScalarType::S32,
    ];

    /// PTX type suffix, e.g. `"f32"`.
    pub fn ptx_type(self) -> &'static str {
        match self {
            ScalarType::F32 => "f32",
            ScalarType::F64 => "f64",
            ScalarType::U32 => "u32",
            ScalarType::S32 => "s32",
        }
    }

    /// Size of one element in bytes.
    pub fn byte_size(self) -> u32 {
        match self {
            ScalarType::F32 | ScalarType::U32 | ScalarType::S32 => 4,
            ScalarType::F64 => 8,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, ScalarType::F32 | ScalarType::F64)
    }

    /// Type suffix used by `ld.global` / `st.global`. Integers are loaded as
    /// unsigned bit patterns of the same width; arithmetic then reinterprets
    /// the bits according to the operation's type.
    fn memory_type(self) -> &'static str {
        match self {
            ScalarType::F32 => "f32",
            ScalarType::F64 => "f64",
            ScalarType::U32 | ScalarType::S32 => "u32",
        }
    }

    /// Name of the default PTX kernel generated for this type and operation.
    pub fn kernel_name(self, op: BinaryOp) -> &'static str {
        match (op, self) {
            (BinaryOp::Add, ScalarType::F32) => "vector_add",
            (BinaryOp::Sub, ScalarType::F32) => "vector_sub",
            (BinaryOp::Mul, ScalarType::F32) => "vector_mul",
            (BinaryOp::Div, ScalarType::F32) => "vector_div",
            (BinaryOp::Add, ScalarType::F64) => "vector_add_f64",
            (BinaryOp::Sub, ScalarType::F64) => "vector_sub_f64",
            (BinaryOp::Mul, ScalarType::F64) => "vector_mul_f64",
            (BinaryOp::Div, ScalarType::F64) => "vector_div_f64",
            (BinaryOp::Add, ScalarType::U32) => "vector_add_u32",
            (BinaryOp::Sub, ScalarType::U32) => "vector_sub_u32",
            (BinaryOp::Mul, ScalarType::U32) => "vector_mul_u32",
            (BinaryOp::Div, ScalarType::U32) => "vector_div_u32",
            (BinaryOp::Add, ScalarType::S32) => "vector_add_s32",
            (BinaryOp::Sub, ScalarType::S32) => "vector_sub_s32",
            (BinaryOp::Mul, ScalarType::S32) => "vector_mul_s32",
            (BinaryOp::Div, ScalarType::S32) => "vector_div_s32",
        }
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.ptx_type())
    }
}

impl FromStr for ScalarType {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "f32le" | "float" => Ok(ScalarType::F32),
            "f64" | "f64le" | "double" => Ok(ScalarType::F64),
            "u32" | "u32le" | "uint" => Ok(ScalarType::U32),
            "s32" | "s32le" | "i32" | "int" => Ok(ScalarType::S32),
            other => Err(Error::PtxCodegen(format!(
                "unknown scalar type '{other}' (expected f32, f64, u32 or s32)"
            ))),
        }
    }
}

/// Returns `true` when `name` is a legal PTX identifier for an entry point.
pub fn is_valid_kernel_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$' => {}
        _ => return false,
    }
    name.len() <= 128 && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

/// The PTX instruction used for `op` on `ty`.
pub fn binary_instruction(op: BinaryOp, ty: ScalarType) -> String {
    match (op, ty) {
        (BinaryOp::Div, ScalarType::F32) => "div.rn.f32".to_string(),
        (BinaryOp::Div, ScalarType::F64) => "div.rn.f64".to_string(),
        (BinaryOp::Mul, ty) if !ty.is_float() => format!("mul.lo.{}", ty.ptx_type()),
        (op, ty) => format!("{}.{}", op.mnemonic(), ty.ptx_type()),
    }
}

/// Emits a complete PTX module containing one kernel:
///
/// ```text
/// .visible .entry <kernel_name>(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)
/// // c[i] = a[i] <op> b[i] for every i < n; threads with i >= n return immediately.
/// ```
///
/// `a`, `b` and `c` are device pointers to `n` elements of `ty` (tightly
/// packed, 4 or 8 bytes per element). The kernel only writes `c[i]` for
/// `i < n`, so callers may pass an `n` smaller than the allocated capacity of
/// `c` (handy for tail-guard tests).
///
/// # Errors
///
/// Returns [`Error::PtxCodegen`] when `kernel_name` is not a valid PTX
/// identifier.
pub fn generate_binary_elementwise(
    kernel_name: &str,
    op: BinaryOp,
    ty: ScalarType,
) -> Result<String> {
    if !is_valid_kernel_name(kernel_name) {
        return Err(Error::PtxCodegen(format!(
            "invalid kernel name '{kernel_name}': expected an ASCII identifier ([A-Za-z_$][A-Za-z0-9_$]*, at most 128 characters)"
        )));
    }

    let instruction = binary_instruction(op, ty);
    let mem_ty = ty.memory_type();
    let elem_bytes = ty.byte_size();
    let is_float = ty.is_float();

    // Register aliases: float values live in %f/%fd registers, integers in
    // %r4..%r6 (the b32 file is also used for indices).
    let (va, vb, vc) = if is_float {
        match ty {
            ScalarType::F64 => ("%fd1", "%fd2", "%fd3"),
            _ => ("%f1", "%f2", "%f3"),
        }
    } else {
        ("%r4", "%r5", "%r6")
    };

    let mut ptx = String::new();
    let _ = writeln!(ptx, "//");
    let _ = writeln!(
        ptx,
        "// Generated by cuda-oxide-ptx {} - binary elementwise kernel",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        ptx,
        "//   {kernel_name}: c[i] = a[i] {} b[i]   (type: {ty}, {elem_bytes} bytes per element)",
        op.symbol()
    );
    let _ = writeln!(ptx, "//   a, b, c: device pointers to tightly packed {ty} arrays; n: element count");
    let _ = writeln!(ptx, "//");
    let _ = writeln!(ptx, ".version 8.0");
    let _ = writeln!(ptx, ".target sm_80");
    let _ = writeln!(ptx, ".address_size 64");
    let _ = writeln!(ptx);
    let _ = writeln!(ptx, ".visible .entry {kernel_name}(");
    let _ = writeln!(ptx, "    .param .u64 a,");
    let _ = writeln!(ptx, "    .param .u64 b,");
    let _ = writeln!(ptx, "    .param .u64 c,");
    let _ = writeln!(ptx, "    .param .u32 n");
    let _ = writeln!(ptx, ")");
    let _ = writeln!(ptx, "{{");
    let _ = writeln!(ptx, "    .reg .pred %p<2>;");
    let _ = writeln!(ptx, "    .reg .b32 %r<{}>;", if is_float { 5 } else { 8 });
    let _ = writeln!(ptx, "    .reg .b64 %rd<5>;");
    if ty == ScalarType::F32 {
        let _ = writeln!(ptx, "    .reg .f32 %f<4>;");
    } else if ty == ScalarType::F64 {
        let _ = writeln!(ptx, "    .reg .f64 %fd<4>;");
    }
    let _ = writeln!(ptx);
    let _ = writeln!(ptx, "    // Global thread index: i = blockIdx.x * blockDim.x + threadIdx.x");
    let _ = writeln!(ptx, "    ld.param.u32 %r1, [n];");
    let _ = writeln!(ptx, "    mov.u32 %r2, %ctaid.x;");
    let _ = writeln!(ptx, "    mov.u32 %r3, %ntid.x;");
    let _ = writeln!(ptx, "    mov.u32 %r4, %tid.x;");
    let _ = writeln!(ptx, "    mad.lo.u32 %r2, %r2, %r3, %r4;");
    let _ = writeln!(ptx);
    let _ = writeln!(ptx, "    // Bounds check: tail threads (i >= n) exit without touching memory");
    let _ = writeln!(ptx, "    setp.ge.u32 %p1, %r2, %r1;");
    let _ = writeln!(ptx, "    @%p1 bra.uni L_done;");
    let _ = writeln!(ptx);
    let _ = writeln!(ptx, "    // Base addresses of a, b and c");
    let _ = writeln!(ptx, "    ld.param.u64 %rd1, [a];");
    let _ = writeln!(ptx, "    ld.param.u64 %rd2, [b];");
    let _ = writeln!(ptx, "    ld.param.u64 %rd3, [c];");
    let _ = writeln!(ptx, "    // Byte offset of element i");
    let _ = writeln!(ptx, "    mul.wide.u32 %rd4, %r2, {elem_bytes};");
    let _ = writeln!(ptx, "    add.u64 %rd1, %rd1, %rd4;");
    let _ = writeln!(ptx, "    add.u64 %rd2, %rd2, %rd4;");
    let _ = writeln!(ptx, "    add.u64 %rd3, %rd3, %rd4;");
    let _ = writeln!(ptx);
    let _ = writeln!(ptx, "    // c[i] = a[i] {} b[i]", op.symbol());
    let _ = writeln!(ptx, "    ld.global.{mem_ty} {va}, [%rd1];");
    let _ = writeln!(ptx, "    ld.global.{mem_ty} {vb}, [%rd2];");
    let _ = writeln!(ptx, "    {instruction} {vc}, {va}, {vb};");
    let _ = writeln!(ptx, "    st.global.{mem_ty} [%rd3], {vc};");
    let _ = writeln!(ptx);
    let _ = writeln!(ptx, "L_done:");
    let _ = writeln!(ptx, "    ret;");
    let _ = writeln!(ptx, "}}");
    Ok(ptx)
}

/// Generates the default `vector_add` kernel for `f32` (same kernel as the
/// bundled `src/kernels/vector_add.ptx`, in generated form).
pub fn generate_vector_add() -> String {
    generate_binary_elementwise("vector_add", BinaryOp::Add, ScalarType::F32)
        .expect("built-in kernel name is valid")
}

/// Generates a `vector_mul` kernel for `f32` (`c[i] = a[i] * b[i]`).
pub fn generate_vector_mul() -> String {
    generate_binary_elementwise("vector_mul", BinaryOp::Mul, ScalarType::F32)
        .expect("built-in kernel name is valid")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::{validate_ptx, PtxInfo};

    fn info(ptx: &str) -> PtxInfo {
        validate_ptx(ptx).unwrap_or_else(|e| panic!("generated PTX failed validation: {e:?}\n{ptx}"))
    }

    #[test]
    fn every_op_and_type_combination_validates() {
        for op in BinaryOp::ALL {
            for ty in ScalarType::ALL {
                let name = ty.kernel_name(op);
                let ptx = generate_binary_elementwise(name, op, ty).unwrap();
                let parsed = info(&ptx);
                assert_eq!(parsed.version, (8, 0));
                assert_eq!(parsed.target, "sm_80");
                assert_eq!(parsed.address_size, Some(64));
                assert_eq!(parsed.entry_names(), vec![name]);

                let entry = parsed.entry(name).unwrap();
                let params: Vec<&str> = entry.params.iter().map(|p| p.name.as_str()).collect();
                assert_eq!(params, vec!["a", "b", "c", "n"]);
                assert_eq!(entry.params[3].type_spec, ".u32");

                let inst = binary_instruction(op, ty);
                assert!(ptx.contains(&format!("    {inst} ")), "{name} missing {inst}");
                assert!(ptx.contains(&format!("mul.wide.u32 %rd4, %r2, {};", ty.byte_size())));
                assert!(ptx.contains("setp.ge.u32 %p1, %r2, %r1;"));
                assert!(ptx.contains("@%p1 bra.uni L_done;"));
                assert!(!ptx.is_empty() && ptx.is_ascii());
                assert_eq!(ptx.matches(".entry").count(), 1);
            }
        }
    }

    #[test]
    fn instruction_selection_is_arch_correct() {
        assert_eq!(binary_instruction(BinaryOp::Add, ScalarType::F32), "add.f32");
        assert_eq!(binary_instruction(BinaryOp::Sub, ScalarType::F64), "sub.f64");
        assert_eq!(binary_instruction(BinaryOp::Mul, ScalarType::F32), "mul.f32");
        assert_eq!(binary_instruction(BinaryOp::Mul, ScalarType::U32), "mul.lo.u32");
        assert_eq!(binary_instruction(BinaryOp::Mul, ScalarType::S32), "mul.lo.s32");
        assert_eq!(binary_instruction(BinaryOp::Div, ScalarType::F32), "div.rn.f32");
        assert_eq!(binary_instruction(BinaryOp::Div, ScalarType::F64), "div.rn.f64");
        assert_eq!(binary_instruction(BinaryOp::Div, ScalarType::U32), "div.u32");
        assert_eq!(binary_instruction(BinaryOp::Div, ScalarType::S32), "div.s32");
    }

    #[test]
    fn f32_kernel_uses_f32_registers_and_loads() {
        let ptx = generate_vector_add();
        assert!(ptx.contains(".reg .f32 %f<4>;"));
        assert!(!ptx.contains("%fd"));
        assert!(ptx.contains("ld.global.f32 %f1, [%rd1];"));
        assert!(ptx.contains("add.f32 %f3, %f1, %f2;"));
        assert!(ptx.contains("st.global.f32 [%rd3], %f3;"));
        assert!(ptx.contains("mul.wide.u32 %rd4, %r2, 4;"));
        // Comments contain only ASCII (ptxas rejects surprises in comments).
        assert!(ptx.is_ascii());
    }

    #[test]
    fn f64_kernel_uses_f64_registers_and_eight_byte_stride() {
        let ptx = generate_binary_elementwise("scale64", BinaryOp::Mul, ScalarType::F64).unwrap();
        assert!(ptx.contains(".reg .f64 %fd<4>;"));
        assert!(ptx.contains("ld.global.f64 %fd1, [%rd1];"));
        assert!(ptx.contains("mul.f64 %fd3, %fd1, %fd2;"));
        assert!(ptx.contains("mul.wide.u32 %rd4, %r2, 8;"));
        assert!(ptx.contains(".entry scale64("));
    }

    #[test]
    fn integer_kernel_uses_b32_arithmetic_and_u32_memory_ops() {
        let ptx = generate_binary_elementwise("mul_u32", BinaryOp::Mul, ScalarType::U32).unwrap();
        assert!(ptx.contains(".reg .b32 %r<8>;"));
        assert!(!ptx.contains(".reg .f32"));
        assert!(ptx.contains("ld.global.u32 %r4, [%rd1];"));
        assert!(ptx.contains("mul.lo.u32 %r6, %r4, %r5;"));
        assert!(ptx.contains("st.global.u32 [%rd3], %r6;"));
    }

    #[test]
    fn bundled_vector_add_matches_generated_form() {
        // The bundled handcrafted file is nvcc-style with extra comments, but
        // the generated kernel must stay semantically equivalent: same entry
        // name, same parameters and same core instruction sequence.
        let generated = generate_vector_add();
        let bundled = crate::VECTOR_ADD_PTX;
        let g = info(&generated);
        let b = info(bundled);
        assert_eq!(g.entry_names(), b.entry_names());
        assert_eq!(g.entries[0].params, b.entries[0].params);
        for needle in [
            "setp.ge.u32",
            "add.f32",
            "ld.global.f32",
            "st.global.f32",
            "mul.wide.u32",
        ] {
            assert!(generated.contains(needle), "generated missing {needle}");
            assert!(bundled.contains(needle), "bundled missing {needle}");
        }
    }

    #[test]
    fn invalid_kernel_names_are_rejected() {
        for bad in [
            "",
            "1starts_with_digit",
            "has space",
            "has-dash",
            "semi;colon",
            "unicode_\u{00e9}",
            &"a".repeat(129),
        ] {
            let err = generate_binary_elementwise(bad, BinaryOp::Add, ScalarType::F32).unwrap_err();
            assert!(matches!(err, Error::PtxCodegen(_)), "{bad:?}: {err:?}");
            assert!(err.to_string().contains("invalid kernel name"), "{err}");
        }
    }

    #[test]
    fn unusual_but_legal_kernel_names_are_accepted() {
        for good in ["_kernel", "$k1", "Kernel_2x", "a"] {
            let ptx = generate_binary_elementwise(good, BinaryOp::Add, ScalarType::F32).unwrap();
            assert_eq!(info(&ptx).entry_names(), vec![good]);
        }
    }

    #[test]
    fn parse_helpers_round_trip_display_names() {
        for op in BinaryOp::ALL {
            assert_eq!(op.to_string().parse::<BinaryOp>().unwrap(), op);
            assert_eq!(op.symbol().to_string().parse::<BinaryOp>().unwrap(), op);
        }
        assert_eq!("f32".parse::<ScalarType>().unwrap(), ScalarType::F32);
        assert_eq!("F64".parse::<ScalarType>().unwrap(), ScalarType::F64);
        assert_eq!("u32".parse::<ScalarType>().unwrap(), ScalarType::U32);
        assert_eq!("s32".parse::<ScalarType>().unwrap(), ScalarType::S32);
        assert!("bogus".parse::<BinaryOp>().is_err());
        assert!("bogus".parse::<ScalarType>().is_err());
        assert_eq!("add".parse::<BinaryOp>().unwrap(), BinaryOp::Add);
        assert_eq!("*".parse::<BinaryOp>().unwrap(), BinaryOp::Mul);
    }
}
