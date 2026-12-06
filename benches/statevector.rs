use num_complex::Complex64;
use quosep_qci::{Circuit, Gate, GateOperation, Operation, Parameter};
use quosep_qcuda::{CudaBackend, CudaDeviceInfo};
use quosep_qsim::{
    run_statevector, ExecutionBackend, ExecutionMode, ExecutionOutput, ExecutionRequest,
};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

const LAYERS: usize = 8;
const WARMUP_RUNS: usize = 2;
const SAMPLES: usize = 5;
const ITERATIONS_PER_SAMPLE: usize = 10;

fn build_circuit(num_qubits: u32) -> Circuit {
    let mut circuit = Circuit::new(num_qubits);

    for layer in 0..LAYERS {
        for qubit in 0..num_qubits {
            circuit
                .operations
                .push(Operation::Gate(GateOperation::new(Gate::H, vec![qubit])));
        }

        for qubit in 0..num_qubits {
            let angle = (layer as f64 + qubit as f64) * 0.037;
            circuit.operations.push(Operation::Gate(GateOperation {
                gate: Gate::Ry,
                targets: vec![qubit],
                params: vec![Parameter::angle_radians(angle)],
                controls: Vec::new(),
                op_id: None,
            }));
        }

        for qubit in (0..num_qubits.saturating_sub(1)).step_by(2) {
            circuit.operations.push(Operation::Gate(GateOperation::new(
                Gate::Cz,
                vec![qubit, qubit + 1],
            )));
        }
    }

    circuit
}

fn median_ns_per_execution<F>(
    mut execute: F,
    iterations: usize,
    samples: usize,
) -> Result<f64, Box<dyn Error>>
where
    F: FnMut() -> Result<(), Box<dyn Error>>,
{
    let mut measurements = Vec::with_capacity(samples);

    for _ in 0..samples {
        let started = Instant::now();
        for _ in 0..iterations {
            execute()?;
        }
        measurements.push(started.elapsed().as_secs_f64() * 1.0e9 / iterations as f64);
    }

    measurements.sort_by(f64::total_cmp);
    Ok(measurements[measurements.len() / 2])
}

fn execute_cpu(circuit: &Circuit) -> Result<(), Box<dyn Error>> {
    let state: Vec<Complex64> = run_statevector(black_box(circuit))?;
    black_box(state);
    Ok(())
}

fn execute_cuda(
    backend: &CudaBackend,
    circuit: &Circuit,
    request: ExecutionRequest,
) -> Result<(), Box<dyn Error>> {
    match backend.execute(black_box(circuit), request)? {
        ExecutionOutput::StateVector(state) => {
            black_box(state);
        }
        other => return Err(format!("unexpected CUDA output: {other:?}").into()),
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let device_ordinal = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(0);

    let device = CudaDeviceInfo::query(device_ordinal)?;
    println!(
        "CUDA device {}: {} (compute capability {}.{})",
        device.ordinal, device.name, device.compute_capability.0, device.compute_capability.1
    );
    println!(
        "Circuit: {} layers; warmup: {}; samples: {}; executions/sample: {}",
        LAYERS, WARMUP_RUNS, SAMPLES, ITERATIONS_PER_SAMPLE
    );
    println!();

    let request = ExecutionRequest::new(ExecutionMode::StateVector, 0);

    for num_qubits in [8, 12, 16] {
        let circuit = build_circuit(num_qubits);

        // Use a fresh backend per circuit size so every cold measurement starts
        // with an empty workspace. Keep initialization outside the cold timing.
        let initialization_started = Instant::now();
        let backend = CudaBackend::new(device_ordinal)?;
        let initialization_ns = initialization_started.elapsed().as_secs_f64() * 1.0e9;

        let cold_started = Instant::now();
        execute_cuda(&backend, &circuit, request)?;
        let cold_ns = cold_started.elapsed().as_secs_f64() * 1.0e9;

        for _ in 0..WARMUP_RUNS {
            execute_cuda(&backend, &circuit, request)?;
        }

        let cuda_ns = median_ns_per_execution(
            || execute_cuda(&backend, &circuit, request),
            ITERATIONS_PER_SAMPLE,
            SAMPLES,
        )?;
        let cpu_ns =
            median_ns_per_execution(|| execute_cpu(&circuit), ITERATIONS_PER_SAMPLE, SAMPLES)?;

        println!(
            "{num_qubits} qubits ({} operations):",
            circuit.operations.len()
        );
        println!(
            "  CUDA backend initialization: {:.3} ms",
            initialization_ns / 1.0e6
        );
        println!(
            "  CUDA first execution / cold workspace: {:.3} ms",
            cold_ns / 1.0e6
        );
        println!(
            "  CUDA repeated execution / warm workspace: {:.3} ms",
            cuda_ns / 1.0e6
        );
        println!("  QSim CPU reference: {:.3} ms", cpu_ns / 1.0e6);
        println!("  CPU / CUDA warm ratio: {:.2}x", cpu_ns / cuda_ns);
        println!();
    }

    Ok(())
}
