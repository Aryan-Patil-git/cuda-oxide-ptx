//! Error and result types shared by the whole crate.

use thiserror::Error;

use crate::ptx::PtxViolation;

/// Convenience alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;

fn format_violations(violations: &[PtxViolation]) -> String {
    if violations.is_empty() {
        return "unknown validation error".to_string();
    }
    violations
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("; ")
}

/// Every way an operation in this crate can fail.
#[derive(Debug, Error)]
pub enum Error {
    /// The CUDA driver shared library (`nvcuda.dll`, `libcuda.so.1`, ...)
    /// could not be found or one of the required symbols is missing.
    #[error("CUDA driver library could not be loaded: {0}")]
    DriverUnavailable(String),

    /// A CUDA Driver API call returned a non-zero `CUresult`.
    #[error("CUDA driver error {code} ({name}): {message}")]
    Cuda {
        code: i32,
        name: String,
        message: String,
    },

    /// The driver's JIT (ptxas) rejected the PTX module. `error_log` contains
    /// the text captured through `CU_JIT_ERROR_LOG_BUFFER`.
    #[error("CUDA JIT compilation failed ({name}, code {code}): {error_log}")]
    JitCompilation {
        code: i32,
        name: String,
        error_log: String,
    },

    /// Static validation of the PTX text failed before it was handed to the
    /// driver. Contains every violation that was found.
    #[error("invalid PTX source: {}", format_violations(.0))]
    PtxValidation(Vec<PtxViolation>),

    /// The PTX code generator was given invalid input.
    #[error("PTX code generation error: {0}")]
    PtxCodegen(String),

    /// A caller supplied value that is not acceptable (bad kernel name,
    /// too many/few kernel arguments, interior NUL, ...).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// A grid/block/shared-memory configuration violates device limits.
    #[error("invalid launch configuration: {0}")]
    InvalidLaunchConfig(String),

    /// `cuModuleGetFunction` could not find the requested kernel.
    #[error("kernel function '{name}' was not found in the module")]
    KernelNotFound { name: String },

    /// A host slice and a device buffer have incompatible lengths.
    #[error("size mismatch: {0}")]
    SizeMismatch(String),

    /// A byte size calculation overflowed `usize`.
    #[error("size overflow: {0}")]
    SizeOverflow(String),

    /// A requested feature is not available on this driver/device.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Filesystem error while loading a `.ptx` file.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<Vec<PtxViolation>> for Error {
    fn from(violations: Vec<PtxViolation>) -> Self {
        Error::PtxValidation(violations)
    }
}

impl Error {
    /// Returns the raw `CUresult` code if this is a driver error.
    pub fn cuda_code(&self) -> Option<i32> {
        match self {
            Error::Cuda { code, .. } | Error::JitCompilation { code, .. } => Some(*code),
            _ => None,
        }
    }
}
