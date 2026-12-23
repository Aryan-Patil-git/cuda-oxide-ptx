//! RAII device memory: [`DeviceBuffer<T>`].
//!
//! A `DeviceBuffer<T>` exclusively owns a `cuMemAlloc` allocation and frees
//! it with `cuMemFree` in `Drop`. Elements are plain-old-data (`bytemuck::Pod`
//! types such as `u8`, `f32`, `f64` or `#[repr(C)]` structs that derive
//! `Pod`), which makes host <-> device transfers a simple byte copy with no
//! possibility of invalid bit patterns.

use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use bytemuck::Pod;

use super::{Context, ContextInner, CUdeviceptr};
use crate::error::{Error, Result};

/// Marker trait for element types that can live in a [`DeviceBuffer`].
///
/// It is implemented automatically for every `bytemuck::Pod` type that is
/// also `Send + Sync + 'static` (all primitive numeric types, arrays of them,
/// and `#[repr(C)]` structs deriving `bytemuck::Pod`).
pub trait DevicePod: Pod + Send + Sync + 'static {}

impl<T: Pod + Send + Sync + 'static> DevicePod for T {}

/// Computes the byte size of `len` elements of `elem_size` bytes, rejecting
/// zero-sized element types and `usize` overflow.
pub(crate) fn checked_bytes(len: usize, elem_size: usize) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    if elem_size == 0 {
        return Err(Error::InvalidArgument(
            "zero-sized types cannot be used as DeviceBuffer elements".to_string(),
        ));
    }
    len.checked_mul(elem_size).ok_or_else(|| {
        Error::SizeOverflow(format!(
            "{len} elements x {elem_size} bytes overflows usize"
        ))
    })
}

/// A typed buffer of `len` elements in GPU memory.
///
/// * Allocation is a no-op for `len == 0` (the pointer is `NULL`, nothing is
///   ever copied).
/// * `T` must be [`DevicePod`], so host slices are always properly aligned
///   and contain no invalid bit patterns; `cuMemAlloc` returns 256-byte
///   aligned memory, which satisfies every element alignment.
/// * [`copy_from_host`](Self::copy_from_host) copies a source slice that is
///   at most as long as the buffer; [`copy_to_host`](Self::copy_to_host)
///   requires a destination slice at least as long as the buffer. Passing a
///   host slice of the wrong length is an [`Error::SizeMismatch`] and nothing
///   is copied.
///
/// `DeviceBuffer` is `Send + Sync`: device memory is not tied to a thread,
/// and every operation binds the owning [`Context`] to the calling thread
/// before touching the driver.
pub struct DeviceBuffer<T: DevicePod> {
    ctx: Arc<ContextInner>,
    ptr: CUdeviceptr,
    len: usize,
    byte_len: usize,
    _marker: PhantomData<T>,
}

// SAFETY: `T: DevicePod` is `Send + Sync`, and the buffer only exposes
// operations that bind the context on the calling thread. The kernel launcher
// keeps buffers borrowed until the GPU is finished with them.
unsafe impl<T: DevicePod> Send for DeviceBuffer<T> {}
unsafe impl<T: DevicePod> Sync for DeviceBuffer<T> {}

impl<T: DevicePod> fmt::Debug for DeviceBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("element_type", &std::any::type_name::<T>())
            .field("len", &self.len)
            .field("byte_len", &self.byte_len)
            .field("device_ptr", &format_args!("0x{:x}", self.ptr))
            .finish()
    }
}

impl<T: DevicePod> DeviceBuffer<T> {
    /// Allocates a buffer for `len` elements in `ctx`.
    ///
    /// # Errors
    ///
    /// * [`Error::SizeOverflow`] when `len * size_of::<T>()` does not fit in
    ///   `usize`;
    /// * [`Error::InvalidArgument`] for zero-sized `T` with `len > 0`;
    /// * [`Error::Cuda`] with `CUDA_ERROR_OUT_OF_MEMORY` (or another driver
    ///   error) when the allocation fails.
    pub(crate) fn allocate(ctx: &Context, len: usize) -> Result<Self> {
        let byte_len = checked_bytes(len, std::mem::size_of::<T>())?;
        let mut ptr: CUdeviceptr = 0;
        if byte_len > 0 {
            ctx.inner.make_current()?;
            let driver = ctx.inner.driver();
            // SAFETY: valid out-pointer and non-zero byte count.
            let code = unsafe { (driver.cuMemAlloc)(&mut ptr, byte_len) };
            driver.check_raw(code)?;
        }
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            ptr,
            len,
            byte_len,
            _marker: PhantomData,
        })
    }

    /// Allocates a buffer of `data.len()` elements and copies `data` into it.
    pub fn from_slice(ctx: &Context, data: &[T]) -> Result<Self> {
        let mut buffer = Self::allocate(ctx, data.len())?;
        buffer.copy_from_host(data)?;
        Ok(buffer)
    }

    /// Allocates an uninitialised buffer for `len` elements in `ctx`.
    ///
    /// See [`Context::alloc`] for the error conditions.
    pub fn new(ctx: &Context, len: usize) -> Result<Self> {
        Self::allocate(ctx, len)
    }

    /// Number of elements in the buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer holds zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Size of the allocation in bytes (`len * size_of::<T>()`).
    pub fn size_bytes(&self) -> usize {
        self.byte_len
    }

    /// Raw device address (`CUdeviceptr`) of the allocation; `0` when empty.
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Copies `src` into the start of the device buffer.
    ///
    /// `src.len()` must be `<= self.len()`; only the first `src.len()`
    /// elements are written. Returns [`Error::SizeMismatch`] when `src` is
    /// longer than the buffer. An empty `src` is a no-op.
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        if src.len() > self.len {
            return Err(Error::SizeMismatch(format!(
                "cannot copy {} elements from the host into a device buffer of {} elements",
                src.len(),
                self.len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let bytes = checked_bytes(src.len(), std::mem::size_of::<T>())?;
        self.ctx.make_current()?;
        let driver = self.ctx.driver();
        // SAFETY: `src` is a valid readable host slice of `bytes` bytes and
        // `self.ptr` is a live device allocation of at least that size. The
        // synchronous copy completes before this call returns.
        let code = unsafe {
            (driver.cuMemcpyHtoD)(self.ptr, src.as_ptr() as *const c_void, bytes)
        };
        driver.check_raw(code)
    }

    /// Copies the whole device buffer into the start of `dst`.
    ///
    /// `dst.len()` must be `>= self.len()`; exactly `self.len()` elements are
    /// written. Returns [`Error::SizeMismatch`] when `dst` is too small. An
    /// empty buffer is a no-op.
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<()> {
        if dst.len() < self.len {
            return Err(Error::SizeMismatch(format!(
                "destination slice has {} elements but the device buffer holds {}",
                dst.len(),
                self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        let driver = self.ctx.driver();
        // SAFETY: `dst` is a valid writable host slice with room for
        // `self.byte_len` bytes (checked above) and `self.ptr` points to a
        // live allocation of that size. `T: Pod` accepts every bit pattern.
        let code = unsafe {
            (driver.cuMemcpyDtoH)(dst.as_mut_ptr() as *mut c_void, self.ptr, self.byte_len)
        };
        driver.check_raw(code)
    }

    /// Copies the whole device buffer into a newly allocated `Vec<T>`.
    pub fn copy_to_vec(&self) -> Result<Vec<T>> {
        let mut out = vec![T::zeroed(); self.len];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }
}

impl<T: DevicePod> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.ctx.make_current();
            let driver = self.ctx.driver();
            // SAFETY: `self.ptr` was returned by cuMemAlloc in this context
            // and is freed exactly once. Errors in Drop cannot be reported.
            unsafe {
                (driver.cuMemFree)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_bytes_handles_normal_sizes() {
        assert_eq!(checked_bytes(0, 4).unwrap(), 0);
        assert_eq!(checked_bytes(0, 0).unwrap(), 0);
        assert_eq!(checked_bytes(1, 4).unwrap(), 4);
        assert_eq!(checked_bytes(1 << 20, 4).unwrap(), 4 << 20);
        assert_eq!(checked_bytes(1024, 8).unwrap(), 8192);
        assert_eq!(
            checked_bytes(usize::MAX / 8, 8).unwrap(),
            (usize::MAX / 8) * 8
        );
    }

    #[test]
    fn checked_bytes_rejects_overflow() {
        let err = checked_bytes(usize::MAX, 8).unwrap_err();
        assert!(matches!(err, Error::SizeOverflow(_)));
        assert!(err.to_string().contains("overflow"), "{err}");

        let err = checked_bytes(usize::MAX / 8 + 1, 8).unwrap_err();
        assert!(matches!(err, Error::SizeOverflow(_)));

        let err = checked_bytes(usize::MAX / 4 + 1, 4).unwrap_err();
        assert!(matches!(err, Error::SizeOverflow(_)));
    }

    #[test]
    fn checked_bytes_rejects_zero_sized_elements() {
        let err = checked_bytes(4, 0).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)));
    }

    #[test]
    fn common_types_are_device_pod() {
        fn assert_pod<T: DevicePod>() {}
        assert_pod::<u8>();
        assert_pod::<u32>();
        assert_pod::<u64>();
        assert_pod::<i32>();
        assert_pod::<f32>();
        assert_pod::<f64>();
        assert_pod::<[f32; 4]>();
        assert_eq!(std::mem::size_of::<f32>(), 4);
        assert_eq!(std::mem::size_of::<f64>(), 8);
    }
}
