use num_complex::Complex64;
use quosep_qci::{Circuit, Control, Gate, GateOperation, Operation, Parameter};
use quosep_qcuda::{CudaBackend, CudaDeviceInfo};
use quosep_qsim::{
    run_statevector, ExecutionBackend, ExecutionMode, ExecutionOutput, ExecutionRequest,
};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

const LAYER_COUNTS: [usize; 2] = [2, 8];
const WARMUP_RUNS: usize = 1;
const SAMPLES: usize = 3;
const CUDA_ITERATIONS_PER_SAMPLE: usize = 3;
const CPU_ITERATIONS_PER_SAMPLE: usize = 1;
const QUBIT_COUNTS: [u32; 3] = [8, 12, 16];
const MAX_STATE_ERROR: f64 = 1.0e-9;

#[derive(Clone, Copy)]
enum WorkloadKind {
    SingleQubit,
    Entangling,
    Controlled,
}

impl WorkloadKind {
    const ALL: [Self; 3] = [Self::SingleQubit, Self::Entangling, Self::Controlled];

    fn name(self) -> &'static str {
        match self {
            Self::SingleQubit => "single-qubit",
            Self::Entangling => "entangling",
            Self::Controlled => "controlled",
        }
    }
}

fn build_circuit(num_qubits: u32, layers: usize, kind: WorkloadKind) -> Circuit {
    let mut circuit = Circuit::new(num_qubits);

    for layer in 0..layers {
        for qubit in 0..num_qubits {
            circuit
                .operations
                .push(Operation::Gate(GateOperation::new(Gate::H, vec![qubit])));
        }

        match kind {
            WorkloadKind::SingleQubit => {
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
            }
            WorkloadKind::Entangling => {
                for qubit in (0..num_qubits.saturating_sub(1)).step_by(2) {
                    circuit.operations.push(Operation::Gate(GateOperation::new(
                        Gate::Cz,
                        vec![qubit, qubit + 1],
                    )));
                }
                for qubit in 0..num_qubits {
                    let angle = (layer as f64 + qubit as f64) * 0.021;
                    circuit.operations.push(Operation::Gate(GateOperation {
                        gate: Gate::Rz,
                        targets: vec![qubit],
                        params: vec![Parameter::angle_radians(angle)],
                        controls: Vec::new(),
                        op_id: None,
                    }));
                }
            }
            WorkloadKind::Controlled => {
                for target in 1..num_qubits {
                    let mut gate = GateOperation::new(Gate::X, vec![target]);
                    gate.controls.push(Control {
                        qubit: target - 1,
                        value: (layer + target as usize).is_multiple_of(2),
                    });
                    circuit.operations.push(Operation::Gate(gate));
                }
            }
        }
    }

    circuit
}

fn operation_counts(circuit: &Circuit) -> (usize, usize, usize) {
    circuit.operations.iter().fold(
        (0, 0, 0),
        |(gates, controlled_gates, controls), operation| match operation {
            Operation::Gate(gate) => (
                gates + 1,
                controlled_gates + usize::from(!gate.controls.is_empty()),
                controls + gate.controls.len(),
            ),
            _ => (gates, controlled_gates, controls),
        },
    )
}

fn validate_statevectors(
    cpu: &[Complex64],
    cuda: &[Complex64],
) -> Result<f64, Box<dyn Error>> {
    if cpu.len() != cuda.len() {
        return Err(format!(
            "state-vector length mismatch: CPU {}, CUDA {}",
            cpu.len(),
            cuda.len()
        )
        .into());
    }

    let mut max_error = 0.0_f64;
    for (index, (cpu_amplitude, cuda_amplitude)) in cpu.iter().zip(cuda).enumerate() {
        let error = (*cpu_amplitude - *cuda_amplitude).norm();
        if !error.is_finite() {
            return Err(format!("non-finite state-vector error at amplitude {index}").into());
        }
        max_error = max_error.max(error);
    }

    if max_error > MAX_STATE_ERROR {
        return Err(format!(
            "CUDA result differs from QSim: max amplitude error {max_error:e} exceeds {MAX_STATE_ERROR:e}"
        )
        .into());
    }

    Ok(max_error)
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

fn execute_cpu(circuit: &Circuit) -> Result<Vec<Complex64>, Box<dyn Error>> {
    Ok(run_statevector(black_box(circuit))?)
}

fn execute_cuda(
    backend: &CudaBackend,
    circuit: &Circuit,
    request: ExecutionRequest,
) -> Result<Vec<Complex64>, Box<dyn Error>> {
    match backend.execute(black_box(circuit), request)? {
        ExecutionOutput::StateVector(state) => Ok(state),
        other => Err(format!("unexpected CUDA output: {other:?}").into()),
    }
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
        "qubits: {:?}; layers: {:?}; warmup: {}; samples: {}; CUDA executions/sample: {}; CPU executions/sample: {}",
        QUBIT_COUNTS,
        LAYER_COUNTS,
        WARMUP_RUNS,
        SAMPLES,
        CUDA_ITERATIONS_PER_SAMPLE,
        CPU_ITERATIONS_PER_SAMPLE
    );
    println!(
        "Timings include transfers and returned state allocation; correctness tolerance: {MAX_STATE_ERROR:e}."
    );
    println!();

    let request = ExecutionRequest::new(ExecutionMode::StateVector, 0);

    for num_qubits in QUBIT_COUNTS {
        // One backend per qubit count avoids recompiling the kernel for every
        // workload. The first case measures an empty workspace; later cases
        // measure the same backend after its buffers have been initialized.
        let initialization_started = Instant::now();
        let backend = CudaBackend::new(device_ordinal)?;
        let initialization_ns = initialization_started.elapsed().as_secs_f64() * 1.0e9;
        let mut first_execution = true;

        for layers in LAYER_COUNTS {
            for kind in WorkloadKind::ALL {
                let circuit = build_circuit(num_qubits, layers, kind);
                let (gate_count, controlled_gate_count, control_count) = operation_counts(&circuit);

                let cold_ns = if first_execution {
                    let started = Instant::now();
                    let _ = execute_cuda(&backend, &circuit, request)?;
                    first_execution = false;
                    Some(started.elapsed().as_secs_f64() * 1.0e9)
                } else {
                    None
                };

                let mut checked_cuda_state = None;
                for _ in 0..WARMUP_RUNS {
                    let state = execute_cuda(&backend, &circuit, request)?;
                    if checked_cuda_state.is_none() {
                        checked_cuda_state = Some(state);
                    }
                }

                let cpu_check = execute_cpu(&circuit)?;
                let max_error = validate_statevectors(
                    &cpu_check,
                    checked_cuda_state
                        .as_deref()
                        .expect("at least one warmup execution is configured"),
                )?;

                let cuda_ns = median_ns_per_execution(
                    || {
                        black_box(execute_cuda(&backend, &circuit, request)?);
                        Ok(())
                    },
                    CUDA_ITERATIONS_PER_SAMPLE,
                    SAMPLES,
                )?;
                let cpu_ns = median_ns_per_execution(
                    || {
                        black_box(execute_cpu(&circuit)?);
                        Ok(())
                    },
                    CPU_ITERATIONS_PER_SAMPLE,
                    SAMPLES,
                )?;

                println!(
                    "{num_qubits} qubits | {} layers | {} | {gate_count} gates | {controlled_gate_count} controlled gates | {control_count} controls",
                    layers,
                    kind.name()
                );
                if let Some(cold_ns) = cold_ns {
                    println!(
                        "  CUDA initialization: {:.3} ms; first execution (empty workspace): {:.3} ms",
                        initialization_ns / 1.0e6,
                        cold_ns / 1.0e6
                    );
                }
                println!("  CUDA reused workspace: {:.3} ms", cuda_ns / 1.0e6);
                println!("  QSim CPU reference: {:.3} ms", cpu_ns / 1.0e6);
                println!("  CPU / CUDA ratio: {:.2}x", cpu_ns / cuda_ns);
                println!("  Max CPU/CUDA amplitude error: {max_error:.3e}");
                println!();
            }
        }
    }

    Ok(())
}
