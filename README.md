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
8-, 12-, and 16-qubit circuits. It varies circuit depth (2 and 8 layers) and
workload shape:

- `single-qubit`: H and parameterized Ry gates on every qubit.
- `entangling`: H and Rz gates on every qubit, with CZ gates between pairs.
- `controlled`: H gates and singly controlled X gates, alternating positive
  and negative control polarity.

Each result reports total gate count, controlled-gate count, and total control
count. A backend is initialized once per qubit count; the first workload
reports initialization and its first execution with an empty workspace. Later
workloads use the same backend after a warmup execution, so their measured
workspace buffers have already been prepared. Repeated CUDA timings are
medians of three samples of three executions each. CPU timings use three
samples of one execution each to keep large state-vector reference runs
manageable. Before timing each workload, the harness compares the CUDA state vector with
QSim's CPU result and aborts if the maximum amplitude error exceeds
`1e-9`. The measurements include host/device transfers and returned state
allocation, so they represent end-to-end backend execution rather than
kernel-only time.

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
