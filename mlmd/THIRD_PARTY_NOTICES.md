# Third-party notices

omniMD is MIT licensed; the original root LICENSE is retained.
The new Rust code is distributed under the same MIT license.

DeePMD-kit is LGPL-3.0-or-later:
https://github.com/deepmodeling/deepmd-kit/tree/v3.1.3
The FFI declarations follow the official C API v26 header and implementation:
https://github.com/deepmodeling/deepmd-kit/blob/v3.1.3/source/api_c/include/c_api.h
https://github.com/deepmodeling/deepmd-kit/blob/v3.1.3/source/api_c/src/c_api.cc
No DeepMD runtime, pretrained model, source implementation or C header is vendored.
Audited frozen-graph topology profiles derived from public test graphs have
separate LGPL provenance and license files in native/tools/frozen_profiles; see
[profile notices](native/tools/frozen_profiles/README.md).
Runtime distributors remain responsible for the applicable LGPL obligations.

These are the crates that `mlmd/Cargo.lock` holds for the workspace (read at `9ce8412`),
with the license each one states in its Cargo.toml. The file covers every target and the
build and test dependencies, so no single build uses all of them; the versions that
appear twice are both locked. The upstream package notices apply.

- MIT OR Apache-2.0 (also written Apache-2.0 OR MIT, MIT/Apache-2.0 or
  Apache-2.0/MIT): autocfg 1.5.1, bitflags 2.13.2, block-buffer 0.10.4,
  caldyn 0.4.3, cfg-if 1.0.5, cpufeatures 0.2.17, crossbeam-deque 0.8.8,
  crossbeam-epoch 0.9.21, crossbeam-utils 0.8.23, crypto-common 0.1.7,
  cudarc 0.19.10, digest 0.10.7, either 1.19.0, getrandom 0.2.17, itoa 1.0.18,
  lazy_static 1.5.1, libc 0.2.190, log 0.4.34, log-once 0.4.1,
  matrixmultiply 0.3.11, ndarray 0.15.6, num-bigint 0.4.8, num-complex 0.4.6,
  num-integer 0.1.47, num-traits 0.2.19, once_cell 1.21.4, permutation 0.4.1,
  pest 2.7.15, pest_derive 2.7.15, pest_generator 2.7.15, pest_meta 2.7.15,
  ppv-lite86 0.2.21, proc-macro2 1.0.107, py_literal 0.4.0, quote 1.0.47,
  rand 0.8.8, rand_chacha 0.3.1, rand_core 0.6.4, rand_distr 0.4.3,
  rand_xorshift 0.3.0, rawpointer 0.2.1, rayon 1.12.0, rayon-core 1.13.0,
  serde 1.0.229, serde_core 1.0.229, serde_derive 1.0.229, serde_json 1.0.154,
  sha2 0.10.9, soa_derive 0.13.0, soa_derive_internal 0.13.4, special 0.10.3,
  syn 2.0.119, syn 3.0.9, thiserror 2.0.21, thiserror-impl 2.0.21,
  thread_local 1.1.10, typenum 1.20.1, ucd-trie 0.1.7, version_check 0.9.5,
  windows-link 0.2.1, windows-targets 0.53.5, and the eight import-library crates
  of windows-targets at 0.53.1 (windows_aarch64_gnullvm, windows_aarch64_msvc,
  windows_i686_gnu, windows_i686_gnullvm, windows_i686_msvc, windows_x86_64_gnu,
  windows_x86_64_gnullvm, windows_x86_64_msvc)
- MIT: generic-array 0.14.7, libm 0.2.16, npyz 0.9.1, zmij 1.0.23
- ISC: libloading 0.8.8 (the C API adapter), libloading 0.9.0 (brought by cudarc)
- Unlicense OR MIT: byteorder 1.5.0, memchr 2.8.3
- (MIT OR Apache-2.0) AND Unicode-3.0: unicode-ident 1.0.27
- BSD-2-Clause OR Apache-2.0 OR MIT: zerocopy 0.8.63, zerocopy-derive 0.8.63
- Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT:
  wasi 0.11.1+wasi-snapshot-preview1

cudarc is used by the GPU runtime only (`omnimd-gpu`, features `gpu` and
`native-gpu`). ndarray, rayon, soa_derive, special and others come with the path
dependencies omnimd-core and omnimd-sim.

NVIDIA libraries are loaded at run time, and only for a CUDA device. None of them is
in this repository; they stay under NVIDIA's own license terms (for the libraries of the
toolkit the [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html)).

- GPU runtime (`omnimd-gpu`, through cudarc): the CUDA driver library, NVRTC and cuBLAS.
- Bounded native CUDA path (feature `cuda` or `native-cuda`): the CUDA driver library
  and NVRTC.
- C API adapter on a CUDA device: the CUDA driver library, and the CUDA runtime and
  CUPTI libraries whose paths the options give.

Native implementation provenance and its generated-fixture notices are documented
in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).

The dataset importer uses npyz 0.9.1 (MIT) and py_literal 0.4.0 (MIT OR Apache-2.0),
with their locked parser dependencies; upstream crate licenses remain applicable.

The model-deviation statistics follow the absolute population convention described
by DeepMD 3.1.3 `deepmd/infer/model_devi.py` (LGPL-3.0-or-later). The Rust moments,
streaming workflow and stdlib replay are independently written; no upstream
implementation is copied or vendored for this feature.

scripts/local/windows-link-gnu is a modified copy of windows-link 0.2.1 (Copyright
Microsoft Corporation, MIT OR Apache-2.0,
https://github.com/microsoft/windows-rs): one `#[link]` attribute is changed, as a
comment in its src/lib.rs says. Its license texts are kept beside it, and only the
scripts in that directory use it.
