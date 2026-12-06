# Quosep QCUDA

QCUDA is the optional NVIDIA GPU backend layer for Quosep. The initial dense state-vector backend is implemented; host-side state-vector and control-buffer allocations use fallible reservation. Real-device differential validation and performance measurements are still pending.

The initial target is a dense complex-f64 state-vector backend implementing QSim's `ExecutionBackend` contract. CUDA support is opt-in:

- Default build: no CUDA dependency, toolkit, or GPU required.
- `cuda` feature: enables the CUDA Driver and NVRTC implementation using `cudarc`.

## Device discovery

Enumerate visible CUDA devices and inspect their properties before selecting a
backend device:

```rust
use quosep_qcuda::CudaDeviceInfo;

for device in CudaDeviceInfo::enumerate()? {
    println!(
        "{}: {} (compute capability {}.{}, {:.2} GiB free / {:.2} GiB total)",
        device.ordinal,
        device.name,
        device.compute_capability.0,
        device.compute_capability.1,
        device.free_memory_bytes as f64 / 1024_f64.powi(3),
        device.total_memory_bytes as f64 / 1024_f64.powi(3),
    );
}
```

Use `CudaDeviceInfo::query(ordinal)` to inspect a single device. Device
enumeration requires a working CUDA Driver; it is not a CPU-only operation.
Memory availability is a point-in-time snapshot and can change immediately
after the query.

## Initial backend

- Stable ID: `nvidia.cuda.statevector`
- Mode: `ExecutionMode::StateVector`
- Output: `ExecutionOutput::StateVector`
- Qubit indexing: qubit 0 is the least-significant state-vector index bit, matching QSim.
- Gates: I, X, Y, Z, H, S, Sdg, T, Tdg, Rx, Ry, Rz, CZ, SWAP.
- Controls: positive and negative controls.
- Repeated executions reuse host-side state/control staging buffers and the host result-transfer buffer. Device state/control buffers retain their high-water capacity and grow only when a later circuit needs more space; executions sharing one backend are serialized around that workspace. The returned `Vec<Complex64>` remains caller-owned and is allocated for each execution.
- Measurement, reset, trajectory, and shots are not supported.

Enable the `cuda` feature and create the backend only when a CUDA device and compatible runtime are available:

```rust
use quosep_qcuda::CudaBackend;
use quosep_qsim::{BackendId, BackendRegistry};

let backend = CudaBackend::new(0)?;
let mut registry = BackendRegistry::new();
registry.register(
    BackendId::new("nvidia.cuda.statevector")?,
    backend,
)?;
```

Then pass the caller-owned registry to QPlanner for explicit selection, or dispatch through QSim by backend ID. The initial automatic QPlanner policy does not rank external backends.

## Build and test

Default CPU-only build (no CUDA dependency or backend exports):

```sh
cargo test
```

Compile the CUDA backend and run its host-side tests (no GPU required for these tests):

```sh
cargo test --features cuda
cargo check --features cuda
```

Run the ignored differential test on a CUDA-equipped machine:

```sh
cargo test --features cuda -- --ignored
```

## Benchmarks

Run the state-vector benchmark on a machine with a compatible NVIDIA driver
and NVRTC runtime:

```sh
cargo bench --features cuda --bench statevector
```

Pass a CUDA device ordinal after `--` to select a non-default device:

```sh
cargo bench --features cuda --bench statevector -- 1
```

The harness compares QSim's CPU reference implementation with QCUDA for
8-, 12-, and 16-qubit circuits. It reports backend initialization separately,
then measures the first execution with an empty workspace and repeated
executions after workspace reuse. Repeated timings are medians of five samples
of ten executions each, after two warmup executions. The measurements include
host/device transfers and output allocation, so they represent end-to-end
backend execution rather than kernel-only time.

These benchmarks require actual CUDA hardware and are intentionally not part
of CPU-only CI. Results depend on the GPU, driver, power state, and system load;
do not compare results from different machines as if they were controlled
measurements. No performance claim is made until the harness has been run on
real hardware.

A CUDA-enabled runtime requires a compatible NVIDIA driver and NVRTC library.
The crate uses CUDA 13.3 bindings with dynamic loading; CUDA libraries are not
required at link time.

## Design

See the [QCUDA specification](https://github.com/quosep/docs/blob/main/specifications/qcuda.md).
