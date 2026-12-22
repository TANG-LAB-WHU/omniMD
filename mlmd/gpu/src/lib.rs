//! Device runtime shared by omniMD GPU paths (plan W5, ADR-2).
//!
//! One [`Device`] owns a CUDA context, its default stream, a cuBLAS handle and a
//! [`KernelCache`]. CUDA libraries are loaded at run time, so this crate builds
//! and its host-only tests run on machines without a driver; [`Device::new`]
//! then returns an error instead of panicking. Allocations go through the
//! stream-ordered driver allocator (`cuMemAllocAsync`), which already pools.
mod dense;
mod fused;
mod grouped;
mod kernels;
mod nlist;
mod table;
#[doc(hidden)]
pub mod testing;
mod train;
mod train_set;

pub use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    DeviceSlice, DriverError, LaunchConfig, PushKernelArg,
};
pub use dense::{Activation, DenseLayer, DenseNetwork, DenseTape};
pub use fused::{GradientNetwork, LayerParameters, ScalarNetwork};
pub use grouped::{GroupedNetwork, GROUPED_MAX_GROUPS};
#[doc(hidden)]
pub use kernels::check_kernel_sources;
pub use kernels::{CacheStats, KernelCache};
pub use nlist::{
    Cell, NeighborList, NeighborSearch, NeighborStats, COINCIDENT, DEVICE_PACK_ATOMS, MAX_ATOMS,
    TRUNCATED,
};
pub use table::{CellBuffers, CellSegments, CellTable, CELL_LOOKUP};
pub use train::{TrainLayer, TrainNetwork, TrainTape};
pub use train_set::{SetTape, TrainSet};

/// A point in the device's stream of work ([`Device::mark`]). The device
/// stamps it with its own clock when its work gets there, so two marks tell
/// how long the device took over what was issued between them, without the
/// host waiting in between as it must to time a stage with its own clock.
/// A mark is a call like any other: about 5 microseconds of the host to
/// issue and 1.5 of the device where it was measured (`device_times_by_marks`
/// in `tests/costs.rs`).
pub struct Mark(cudarc::driver::CudaEvent);

impl Mark {
    /// Milliseconds on the device's clock from this mark to `later`, a mark
    /// of the same device. Waits for the device to reach both.
    ///
    /// The time is that of the work issued between the two marks only while
    /// the device had work to do: if it was idle when work was issued after
    /// this mark, its wait for the host is part of the time.
    pub fn ms_until(&self, later: &Mark) -> Result<f64> {
        self.0
            .elapsed_ms(&later.0)
            .map(f64::from)
            .map_err(cuda_error("event time"))
    }
}

use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{CudaContext, DeviceRepr, ValidAsZeroBits};
use omnimd_ml_contract::{Error, Result};
use std::fmt::Debug;
use std::sync::Arc;

pub(crate) fn cuda_error<E: Debug>(operation: &'static str) -> impl FnOnce(E) -> Error {
    move |error| Error(format!("CUDA {operation} failed: {error:?}"))
}

/// Element types with device kernels and cuBLAS GEMM.
pub trait Scalar: DeviceRepr + ValidAsZeroBits + Copy + Default + Debug + 'static {
    /// Suffix of the `extern "C"` kernel instantiations (`f32` or `f64`).
    const SUFFIX: &'static str;
    const ONE: Self;
    const ZERO: Self;
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    /// The first `count` values of a buffer of 64-bit words, as they lie in
    /// memory.
    fn from_words(words: &[u64], count: usize) -> Vec<Self>;
    #[doc(hidden)]
    unsafe fn gemm<A: DevicePtr<Self>, B: DevicePtr<Self>, C: DevicePtrMut<Self>>(
        blas: &CudaBlas,
        cfg: GemmConfig<Self>,
        a: &A,
        b: &B,
        c: &mut C,
    ) -> std::result::Result<(), cudarc::cublas::result::CublasError>;
    #[doc(hidden)]
    unsafe fn gemm_strided_batched(
        blas: &CudaBlas,
        cfg: StridedBatchedConfig<Self>,
        a: &CudaSlice<Self>,
        b: &CudaSlice<Self>,
        c: &mut CudaSlice<Self>,
    ) -> std::result::Result<(), cudarc::cublas::result::CublasError>;
    /// `cublas<t>gemmGroupedBatched` with one problem a group; `a`, `b` and
    /// `c` are device arrays of operand addresses.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_grouped(
        handle: cudarc::cublas::sys::cublasHandle_t,
        transa: *const cudarc::cublas::sys::cublasOperation_t,
        transb: *const cudarc::cublas::sys::cublasOperation_t,
        m: *const i32,
        n: *const i32,
        k: *const i32,
        alpha: *const Self,
        a: u64,
        lda: *const i32,
        b: u64,
        ldb: *const i32,
        beta: *const Self,
        c: u64,
        ldc: *const i32,
        groups: i32,
        sizes: *const i32,
    ) -> cudarc::cublas::sys::cublasStatus_t;
}

macro_rules! scalar {
    ($t:ty, $suffix:literal, $grouped:ident) => {
        impl Scalar for $t {
            const SUFFIX: &'static str = $suffix;
            const ONE: Self = 1.0;
            const ZERO: Self = 0.0;
            fn from_f64(value: f64) -> Self {
                value as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn from_words(words: &[u64], count: usize) -> Vec<Self> {
                let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
                bytes
                    .chunks_exact(std::mem::size_of::<$t>())
                    .take(count)
                    .map(|chunk| {
                        let mut raw = [0; std::mem::size_of::<$t>()];
                        raw.copy_from_slice(chunk);
                        <$t>::from_ne_bytes(raw)
                    })
                    .collect()
            }
            unsafe fn gemm<A: DevicePtr<Self>, B: DevicePtr<Self>, C: DevicePtrMut<Self>>(
                blas: &CudaBlas,
                cfg: GemmConfig<Self>,
                a: &A,
                b: &B,
                c: &mut C,
            ) -> std::result::Result<(), cudarc::cublas::result::CublasError> {
                Gemm::<$t>::gemm(blas, cfg, a, b, c)
            }
            unsafe fn gemm_strided_batched(
                blas: &CudaBlas,
                cfg: StridedBatchedConfig<Self>,
                a: &CudaSlice<Self>,
                b: &CudaSlice<Self>,
                c: &mut CudaSlice<Self>,
            ) -> std::result::Result<(), cudarc::cublas::result::CublasError> {
                Gemm::<$t>::gemm_strided_batched(blas, cfg, a, b, c)
            }
            unsafe fn gemm_grouped(
                handle: cudarc::cublas::sys::cublasHandle_t,
                transa: *const cudarc::cublas::sys::cublasOperation_t,
                transb: *const cudarc::cublas::sys::cublasOperation_t,
                m: *const i32,
                n: *const i32,
                k: *const i32,
                alpha: *const Self,
                a: u64,
                lda: *const i32,
                b: u64,
                ldb: *const i32,
                beta: *const Self,
                c: u64,
                ldc: *const i32,
                groups: i32,
                sizes: *const i32,
            ) -> cudarc::cublas::sys::cublasStatus_t {
                cudarc::cublas::sys::$grouped(
                    handle,
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    alpha,
                    a as *const *const $t,
                    lda,
                    b as *const *const $t,
                    ldb,
                    beta,
                    c as *const *mut $t,
                    ldc,
                    groups,
                    sizes,
                )
            }
        }
    };
}
scalar!(f32, "f32", cublasSgemmGroupedBatched);
scalar!(f64, "f64", cublasDgemmGroupedBatched);

/// Shape of one row-major product `c[m×n] = a[m×k] · b[k×n]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulShape {
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

impl MatmulShape {
    fn dims(self) -> Result<(i32, i32, i32)> {
        let fit = |v: usize| i32::try_from(v).ok().filter(|&v| v > 0);
        match (fit(self.m), fit(self.k), fit(self.n)) {
            (Some(m), Some(k), Some(n)) => Ok((m, k, n)),
            _ => Err(Error(format!(
                "matmul dimensions must be in 1..=i32::MAX, got {self:?}"
            ))),
        }
    }

    /// Row-major operands are the transposes of column-major ones, so cuBLAS
    /// computes cᵀ[n×m] = op(b)ᵀ[n×k] · aᵀ[k×m]. With `transpose_b`, `b` is
    /// stored as `[n][k]` and cuBLAS transposes it back.
    fn config<T: Scalar>(self, accumulate: bool, transpose_b: bool) -> Result<GemmConfig<T>> {
        use cudarc::cublas::sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
        let (m, k, n) = self.dims()?;
        Ok(GemmConfig {
            transa: if transpose_b {
                CUBLAS_OP_T
            } else {
                CUBLAS_OP_N
            },
            transb: CUBLAS_OP_N,
            m: n,
            n: m,
            k,
            alpha: T::ONE,
            lda: if transpose_b { k } else { n },
            ldb: k,
            beta: if accumulate { T::ONE } else { T::ZERO },
            ldc: n,
        })
    }
}

fn check_len(name: &str, actual: usize, needed: usize) -> Result<()> {
    if actual < needed {
        return Err(Error(format!(
            "{name} holds {actual} elements, needs {needed}"
        )));
    }
    Ok(())
}

/// Page-locked host memory that results are copied into, kept from one
/// evaluation to the next ([`Device::download_into`]). A copy to pageable
/// memory goes through the driver's own staging buffer, and a fresh `Vec`
/// pays for its pages on every copy: the 1.28 MB of results of 12,288 water
/// atoms (float32 with tables, RTX 4090) took 264 us from the end of the
/// force kernel to the host's next step that way, 142 into a `Vec` used
/// again, and 89 into this buffer (`bench/results/SUMMARY.md`). Its memory
/// is cached on the host, so reading it is as fast as reading a `Vec`.
pub struct HostBuffer<T> {
    /// The context the memory was allocated in, kept alive until the memory
    /// is freed there.
    context: Arc<CudaContext>,
    pointer: *mut T,
    len: usize,
}

// SAFETY: the buffer owns its memory alone, as a `Vec` does, and the device
// writes to it only inside `Device::download_into`, which waits for the copy
// before it returns.
unsafe impl<T: Send> Send for HostBuffer<T> {}
unsafe impl<T: Sync> Sync for HostBuffer<T> {}

impl<T> HostBuffer<T> {
    /// Elements allocated (zero before the first download).
    pub fn capacity(&self) -> usize {
        self.len
    }

    fn release(&mut self) {
        if !self.pointer.is_null() {
            // A failure here leaves nothing to do but to go on.
            let _ = self.context.bind_to_thread();
            let _ = unsafe { cudarc::driver::result::free_host(self.pointer.cast()) };
            self.pointer = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

impl<T> Drop for HostBuffer<T> {
    fn drop(&mut self) {
        self.release();
    }
}

/// The devices the CUDA driver offers. Zero without a driver (its library is
/// not installed, or is the toolkit's stub of it) and when the driver reports
/// no device, as it does when `CUDA_VISIBLE_DEVICES` hides them all; any other
/// failure of the driver is an error.
pub fn device_count() -> Result<usize> {
    use cudarc::driver::sys::cudaError_enum::{CUDA_ERROR_NO_DEVICE, CUDA_ERROR_STUB_LIBRARY};
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Ok(0);
    }
    match CudaContext::device_count() {
        Ok(count) => Ok(count.max(0) as usize),
        Err(DriverError(CUDA_ERROR_NO_DEVICE | CUDA_ERROR_STUB_LIBRARY)) => Ok(0),
        Err(error) => Err(cuda_error("device count")(error)),
    }
}

pub struct Device {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    kernels: KernelCache,
    name: String,
    capability: (i32, i32),
    multiprocessors: u32,
    shared_memory: u32,
}

impl Device {
    /// Opens GPU `ordinal`. Fails (never panics) when the driver, NVRTC or
    /// cuBLAS library cannot be loaded or no such device exists.
    pub fn new(ordinal: usize) -> Result<Self> {
        let missing = unsafe {
            [
                ("CUDA driver", cudarc::driver::sys::is_culib_present()),
                ("NVRTC", cudarc::nvrtc::sys::is_culib_present()),
                ("cuBLAS", cudarc::cublas::sys::is_culib_present()),
            ]
        };
        if let Some((library, _)) = missing.iter().find(|(_, present)| !present) {
            return Err(Error(format!(
                "{library} library not found; install the NVIDIA driver and CUDA 12 toolkit and put its bin directory on the library path"
            )));
        }
        let context = CudaContext::new(ordinal).map_err(cuda_error("context creation"))?;
        // cudarc can attach events to every buffer to order its uses across
        // streams, at the price of extra driver calls around every launch
        // once a second stream exists. No buffer of this crate crosses
        // streams: a handle allocates, uses and frees its buffers on its own
        // stream (see `sibling`).
        // SAFETY: the conditions of `disable_event_tracking` are that
        // invariant.
        unsafe { context.disable_event_tracking() };
        if context.has_async_alloc() {
            // Keep freed pool memory mapped: with the default release
            // threshold of 0 every synchronization hands it back to the OS
            // and the next evaluation pays to map it again.
            use cudarc::driver::sys;
            let mut pool = std::ptr::null_mut();
            let mut threshold = u64::MAX;
            unsafe {
                sys::cuDeviceGetDefaultMemPool(&mut pool, context.cu_device())
                    .result()
                    .map_err(cuda_error("memory pool query"))?;
                sys::cuMemPoolSetAttribute(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                    (&mut threshold as *mut u64).cast(),
                )
                .result()
                .map_err(cuda_error("memory pool configuration"))?;
            }
        }
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(cuda_error("cuBLAS handle creation"))?;
        let capability = context
            .compute_capability()
            .map_err(cuda_error("compute capability query"))?;
        let name = context.name().map_err(cuda_error("device name query"))?;
        let multiprocessors = context
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .map_err(cuda_error("multiprocessor count query"))?;
        let shared_memory = context
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            )
            .map_err(cuda_error("shared memory query"))?;
        let kernels = KernelCache::new(context.clone(), capability);
        Ok(Self {
            context,
            stream,
            blas,
            kernels,
            name,
            capability,
            multiprocessors: multiprocessors.max(1) as u32,
            shared_memory: shared_memory.max(0) as u32,
        })
    }

    /// A second handle on the same GPU context with a stream, a cuBLAS
    /// handle and a kernel cache of its own. Work issued through it is
    /// ordered only against itself, so two threads that each drive one handle
    /// overlap on the device. Buffers must stay with the handle that made
    /// them: nothing orders a buffer's use on one stream against its use or
    /// release on another.
    pub fn sibling(&self) -> Result<Self> {
        let stream = self
            .context
            .new_stream()
            .map_err(cuda_error("stream creation"))?;
        let blas = CudaBlas::new(stream.clone()).map_err(cuda_error("cuBLAS handle creation"))?;
        Ok(Self {
            context: self.context.clone(),
            stream,
            blas,
            kernels: KernelCache::new(self.context.clone(), self.capability),
            name: self.name.clone(),
            capability: self.capability,
            multiprocessors: self.multiprocessors,
            shared_memory: self.shared_memory,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The streaming multiprocessors of the device (128 on an RTX 4090).
    /// The blocks of a kernel that run at once are this many times what one
    /// of them keeps, which the driver tells for a block size and its
    /// shared memory (`CudaFunction::occupancy_max_active_blocks_per_multiprocessor`).
    pub fn multiprocessors(&self) -> u32 {
        self.multiprocessors
    }

    /// The shared memory of one multiprocessor in bytes (102,400 on an RTX
    /// 4090). The blocks it keeps at once share it: each takes its own and
    /// what the driver reserves for a block (1 KB on an RTX 4090).
    pub fn shared_memory_per_multiprocessor(&self) -> u32 {
        self.shared_memory
    }

    /// The version of the cuBLAS library, e.g. 120804 for 12.8.4.
    pub fn blas_version(&self) -> Result<i32> {
        let mut version = 0;
        let status =
            unsafe { cudarc::cublas::sys::cublasGetVersion_v2(*self.blas.handle(), &mut version) };
        grouped::blas_status(status, "version query").map(|()| version)
    }

    /// One row-major product per group, `c = op(a) · b`, plus `c` when
    /// `accumulate`, in one call: `rows[g]` rows in group `g`, `m` outputs
    /// and `k` inputs per row, `a`, `b` and `c` device arrays of the groups'
    /// operand addresses (see `GroupedNetwork`). Needs cuBLAS 12.5.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grouped_matmul<T: Scalar>(
        &self,
        transpose_a: bool,
        m: usize,
        k: usize,
        rows: &[i32],
        (lda, ldb, ldc): (usize, usize, usize),
        accumulate: bool,
        [a, b, c]: [u64; 3],
    ) -> Result<()> {
        let groups = rows.len();
        let int = |v: usize| {
            i32::try_from(v)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| Error(format!("grouped product dimension {v} is out of range")))
        };
        let repeat = |v: usize| int(v).map(|v| vec![v; groups]);
        let (ms, ks) = (repeat(m)?, repeat(k)?);
        let (ldas, ldbs, ldcs) = (repeat(lda)?, repeat(ldb)?, repeat(ldc)?);
        let transa = vec![grouped::operation(transpose_a); groups];
        let transb = vec![grouped::operation(false); groups];
        let alphas = vec![T::ONE; groups];
        let betas = vec![if accumulate { T::ONE } else { T::ZERO }; groups];
        let sizes = vec![1i32; groups];
        let status = unsafe {
            T::gemm_grouped(
                *self.blas.handle(),
                transa.as_ptr(),
                transb.as_ptr(),
                ms.as_ptr(),
                rows.as_ptr(),
                ks.as_ptr(),
                alphas.as_ptr(),
                a,
                ldas.as_ptr(),
                b,
                ldbs.as_ptr(),
                betas.as_ptr(),
                c,
                ldcs.as_ptr(),
                int(groups)?,
                sizes.as_ptr(),
            )
        };
        grouped::blas_status(status, "grouped product")
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        self.capability
    }

    /// Free and total device memory in bytes.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.context
            .mem_get_info()
            .map_err(cuda_error("memory query"))
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn kernels(&self) -> &KernelCache {
        &self.kernels
    }

    pub fn upload<T: DeviceRepr>(&self, host: &[T]) -> Result<CudaSlice<T>> {
        self.stream
            .clone_htod(host)
            .map_err(cuda_error("host-to-device copy"))
    }

    pub fn download<T: DeviceRepr>(&self, device: &CudaSlice<T>) -> Result<Vec<T>> {
        self.stream
            .clone_dtoh(device)
            .map_err(cuda_error("device-to-host copy"))
    }

    /// An empty [`HostBuffer`]: [`Self::download_into`] allocates it.
    pub fn host_buffer<T: DeviceRepr>(&self) -> HostBuffer<T> {
        HostBuffer {
            context: self.context.clone(),
            pointer: std::ptr::null_mut(),
            len: 0,
        }
    }

    /// Copies `device` into the start of `host`, which first grows to fit
    /// it if need be, and waits for the copy; returns the copied elements,
    /// which the caller may also write. A buffer allocated in the context of
    /// another GPU is freed there and allocated again in this one (handles of
    /// one GPU share its context, and so the buffer).
    pub fn download_into<'a, T: DeviceRepr>(
        &self,
        device: &impl DevicePtr<T>,
        host: &'a mut HostBuffer<T>,
    ) -> Result<&'a mut [T]> {
        let len = device.len();
        if len == 0 {
            return Ok(&mut []);
        }
        if host.len < len || *host.context != *self.context {
            // Freed in the context it was allocated in, which the buffer
            // kept alive; the new memory keeps this one alive.
            host.release();
            host.context = self.context.clone();
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| Error(format!("{len} elements do not fit host memory")))?;
            // Flags 0: cached on the host. The default of cudarc's pinned
            // slices, write-combined, makes every host read go to memory.
            self.context
                .bind_to_thread()
                .map_err(cuda_error("context binding"))?;
            let pointer = unsafe { cudarc::driver::result::malloc_host(bytes, 0) }
                .map_err(cuda_error("page-locked host allocation"))?;
            host.pointer = pointer.cast();
            host.len = len;
        }
        // The copy goes in this device's context, whatever the thread had
        // current (cudarc's own copies bind it on every call too).
        self.context
            .bind_to_thread()
            .map_err(cuda_error("context binding"))?;
        {
            let (source, _record) = device.device_ptr(&self.stream);
            // SAFETY: `host` holds at least `len` elements, which nothing
            // else reads or writes until this call returns. The copy goes
            // through the pointer: no reference is formed to memory that it
            // has not written yet (new page-locked memory is uninitialized).
            unsafe {
                cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    host.pointer.cast(),
                    source,
                    len * std::mem::size_of::<T>(),
                    self.stream.cu_stream(),
                )
            }
            .result()
            .map_err(cuda_error("device-to-host copy"))?;
        }
        self.synchronize()?;
        // SAFETY: the copy wrote all `len` elements, and the stream's wait
        // returned after it.
        Ok(unsafe { std::slice::from_raw_parts_mut(host.pointer, len) })
    }

    pub fn zeros<T: DeviceRepr + ValidAsZeroBits>(&self, len: usize) -> Result<CudaSlice<T>> {
        self.stream
            .alloc_zeros(len)
            .map_err(cuda_error("allocation"))
    }

    /// Allocation without the zero fill, for buffers a kernel overwrites
    /// completely before anything reads them.
    ///
    /// # Safety
    /// Every element must be written on the device before it is read.
    pub unsafe fn alloc_uninit<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>> {
        self.stream.alloc(len).map_err(cuda_error("allocation"))
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(cuda_error("stream synchronize"))
    }

    /// A mark at this point of the stream: after everything issued so far,
    /// before anything issued later. Issuing it does not wait for the device.
    pub fn mark(&self) -> Result<Mark> {
        self.stream
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map(Mark)
            .map_err(cuda_error("event"))
    }

    /// Row-major `c = a·b`, or `c += a·b` when `accumulate`. Full-precision
    /// cuBLAS (no TF32) so FP32 results stay comparable to the CPU reference.
    /// Operands may be whole buffers or sub-range views.
    pub fn matmul<T: Scalar>(
        &self,
        a: &impl DevicePtr<T>,
        b: &impl DevicePtr<T>,
        c: &mut impl DevicePtrMut<T>,
        shape: MatmulShape,
        accumulate: bool,
    ) -> Result<()> {
        self.product(a, b, c, shape, accumulate, false)
    }

    /// Row-major `c = a·bᵀ` (or `+=`), with `b` stored as `[n][k]`; the
    /// reverse pass of a layer whose weights are `[k][n]`.
    pub fn matmul_bt<T: Scalar>(
        &self,
        a: &impl DevicePtr<T>,
        b: &impl DevicePtr<T>,
        c: &mut impl DevicePtrMut<T>,
        shape: MatmulShape,
        accumulate: bool,
    ) -> Result<()> {
        self.product(a, b, c, shape, accumulate, true)
    }

    /// Row-major `c[k][n] = aᵀ·b` (or `+=`) for `a[m][k]` and `b[m][n]`: the
    /// weight gradient of a layer from its inputs and its output adjoints.
    pub fn matmul_at<T: Scalar>(
        &self,
        a: &impl DevicePtr<T>,
        b: &impl DevicePtr<T>,
        c: &mut impl DevicePtrMut<T>,
        shape: MatmulShape,
        accumulate: bool,
    ) -> Result<()> {
        use cudarc::cublas::sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
        let (m, k, n) = shape.dims()?;
        check_len("matmul a", a.len(), shape.m * shape.k)?;
        check_len("matmul b", b.len(), shape.m * shape.n)?;
        check_len("matmul c", c.len(), shape.k * shape.n)?;
        // Column-major view: cᵀ[n×k] = bᵀ[n×m] · (aᵀ[k×m])ᵀ.
        let cfg = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_T,
            m: n,
            n: k,
            k: m,
            alpha: T::ONE,
            lda: n,
            ldb: k,
            beta: if accumulate { T::ONE } else { T::ZERO },
            ldc: n,
        };
        unsafe { T::gemm(&self.blas, cfg, b, a, c) }.map_err(cuda_error("cuBLAS GEMM"))
    }

    fn product<T: Scalar>(
        &self,
        a: &impl DevicePtr<T>,
        b: &impl DevicePtr<T>,
        c: &mut impl DevicePtrMut<T>,
        shape: MatmulShape,
        accumulate: bool,
        transpose_b: bool,
    ) -> Result<()> {
        let cfg = shape.config::<T>(accumulate, transpose_b)?;
        check_len("matmul a", a.len(), shape.m * shape.k)?;
        check_len("matmul b", b.len(), shape.k * shape.n)?;
        check_len("matmul c", c.len(), shape.m * shape.n)?;
        // Operand order is swapped for the column-major call; see `config`.
        unsafe { T::gemm(&self.blas, cfg, b, a, c) }.map_err(cuda_error("cuBLAS GEMM"))
    }

    /// `batch` independent row-major products laid out back to back, e.g. one
    /// embedding layer per (center type, neighbor type) pair.
    pub fn matmul_batched<T: Scalar>(
        &self,
        a: &CudaSlice<T>,
        b: &CudaSlice<T>,
        c: &mut CudaSlice<T>,
        shape: MatmulShape,
        batch: usize,
    ) -> Result<()> {
        let gemm = shape.config::<T>(false, false)?;
        let batch_size = i32::try_from(batch)
            .ok()
            .filter(|&b| b > 0)
            .ok_or_else(|| Error(format!("batch must be in 1..=i32::MAX, got {batch}")))?;
        let (sa, sb, sc) = (shape.m * shape.k, shape.k * shape.n, shape.m * shape.n);
        check_len("batched matmul a", a.len(), sa * batch)?;
        check_len("batched matmul b", b.len(), sb * batch)?;
        check_len("batched matmul c", c.len(), sc * batch)?;
        let cfg = StridedBatchedConfig {
            gemm,
            batch_size,
            stride_a: sb as i64,
            stride_b: sa as i64,
            stride_c: sc as i64,
        };
        unsafe { T::gemm_strided_batched(&self.blas, cfg, b, a, c) }
            .map_err(cuda_error("cuBLAS strided batched GEMM"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_major_shape_maps_to_swapped_column_major_call() {
        let cfg = MatmulShape { m: 7, k: 3, n: 5 }
            .config::<f64>(true, false)
            .unwrap();
        assert_eq!((cfg.m, cfg.n, cfg.k), (5, 7, 3));
        assert_eq!((cfg.lda, cfg.ldb, cfg.ldc), (5, 3, 5));
        assert_eq!((cfg.alpha, cfg.beta), (1.0, 1.0));
        let cfg = MatmulShape { m: 7, k: 3, n: 5 }
            .config::<f64>(false, true)
            .unwrap();
        assert_eq!((cfg.lda, cfg.ldb, cfg.ldc), (3, 3, 5));
        assert_eq!(
            MatmulShape { m: 7, k: 3, n: 5 }
                .config::<f32>(false, false)
                .unwrap()
                .beta,
            0.0
        );
        for bad in [(0, 1, 1), (1, 0, 1), (1, 1, i32::MAX as usize + 1)] {
            let shape = MatmulShape {
                m: bad.0,
                k: bad.1,
                n: bad.2,
            };
            assert!(shape.config::<f64>(false, false).is_err(), "{shape:?}");
        }
    }
}
