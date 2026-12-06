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

Performance harnesses are maintained centrally in
[quosep/benchmarks](https://github.com/quosep/benchmarks), rather than in this
implementation repository. On a CUDA-capable NVIDIA machine with a compatible
driver and NVRTC runtime, run the QCUDA suite from that repository:

```sh
cargo bench --manifest-path qcuda/Cargo.toml --bench qcuda
```

The suite covers state-vector workloads, checks CUDA results against QSim's
CPU reference before timing, and reports end-to-end execution costs. See the
benchmark repository's README for workload definitions and measurement
guidance. GPU execution and timing are local/manual; CPU-only CI does not
provide a CUDA device.

## Design

See the [QCUDA specification](https://github.com/quosep/docs/blob/main/specifications/qcuda.md).
