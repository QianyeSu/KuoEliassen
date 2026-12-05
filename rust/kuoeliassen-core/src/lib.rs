//! Pure-Rust numerical core for solving the Kuo-Eliassen meridional circulation equation.
//!
//! All internal 2D fields use C-contiguous `(nlev, nlat)` row-major storage (`k * nlat + j`)
//! so meridional loops run at unit stride for SIMD auto-vectorization.

pub mod banded_lu;
pub mod gradient;
pub mod operator;
pub mod qgpv;
pub mod rhs;
pub mod solver;
pub mod sor;

use std::fmt;

/// Error type returned by Kuo-Eliassen numerical kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeError {
    /// Invalid array shapes or grid dimensions.
    InvalidInput(String),
    /// Banded LU fast-axis dimension exceeded `MAX_BANDED_FAST` (160).
    SizeLimit,
    /// Encountered an exact zero or non-finite pivot during banded LU factorization.
    ZeroPivot,
}

impl fmt::Display for KeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KeError::InvalidInput(msg) => write!(f, "{msg}"),
            KeError::SizeLimit => write!(f, "BANDED_LU_SIZE_LIMIT"),
            KeError::ZeroPivot => write!(f, "BANDED_LU_SIZE_LIMIT"),
        }
    }
}

impl std::error::Error for KeError {}
