use cudarc::driver::PushKernelArg;
use num_complex::Complex64;
use quosep_qci::{Circuit, Gate, Operation};
use quosep_qsim::{
    BackendCapabilities, ExecutionBackend, ExecutionMode, ExecutionOutput, ExecutionRequest,
    SimulationError,
};
use std::sync::LazyLock;
use thiserror::Error;

const BACKEND_ID: &str = "nvidia.cuda.statevector";

static CAPABILITIES: LazyLock<BackendCapabilities> = LazyLock::new(|| BackendCapabilities {
    supported_gates: vec![
        Gate::I,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx,
        Gate::Ry,
        Gate::Rz,
        Gate::Cz,
        Gate::Swap,
    ],
    max_gate_arity: 2,
    supports_controls: true,
    max_control_count: usize::MAX,
    supported_controlled_gates: vec![
        Gate::I,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx,
        Gate::Ry,
        Gate::Rz,
        Gate::Cz,
        Gate::Swap,
    ],
    supports_negative_controls: true,
    supports_measurement: false,
    supports_reset: false,
    supported_features: Vec::new(),
});

fn validate_request_contract(
    circuit: &Circuit,
    request: ExecutionRequest,
) -> Result<(), SimulationError> {
    match CAPABILITIES.validate_circuit(circuit) {
        Err(SimulationError::BackendMeasurementUnsupported(operation))
            if matches!(request.mode, ExecutionMode::StateVector) =>
        {
            Err(SimulationError::UnsupportedOperationForMode {
                operation,
                mode: request.mode,
            })
        }
        Err(SimulationError::BackendResetUnsupported(operation))
            if matches!(request.mode, ExecutionMode::StateVector) =>
        {
            Err(SimulationError::UnsupportedOperationForMode {
                operation,
                mode: request.mode,
            })
        }
        Err(error) => Err(error),
        Ok(()) => match request.mode {
            ExecutionMode::StateVector => Ok(()),
            ExecutionMode::Trajectory | ExecutionMode::Shots { .. } => {
                Err(SimulationError::UnsupportedExecutionMode { mode: request.mode })
            }
        },
    }
}

fn collect_control_data_into(
    circuit: &Circuit,
    controls: &mut Vec<u64>,
) -> Result<(), CudaBackendError> {
    let control_count = circuit
        .operations
        .iter()
        .try_fold(0usize, |total, operation| {
            let count = match operation {
                Operation::Gate(gate) => gate.controls.len(),
                Operation::Barrier { .. }
                | Operation::Measure { .. }
                | Operation::Reset { .. }
                | Operation::IfElse { .. } => {
                    0
                }
            };
            total.checked_add(count).ok_or_else(|| {
                CudaBackendError::HostAllocation("control buffer size overflow".to_owned())
            })
        })?;

    // Keep a non-null device pointer even when the circuit has no controls.
    controls.clear();
    if controls.capacity() < control_count.max(1) {
        controls
            .try_reserve_exact(control_count.max(1))
            .map_err(|error| CudaBackendError::HostAllocation(error.to_string()))?;
    }

    if control_count == 0 {
        controls.push(0);
        return Ok(());
    }

    for operation in &circuit.operations {
        if let Operation::Gate(gate) = operation {
            for control in &gate.controls {
                controls.push((u64::from(control.qubit) << 1) | u64::from(control.value));
            }
        }
    }

    Ok(())
}

fn gate_code(gate: Gate) -> u32 {
    match gate {
        Gate::I => 0,
        Gate::X => 1,
        Gate::Y => 2,
        Gate::Z => 3,
        Gate::H => 4,
        Gate::S => 5,
        Gate::Sdg => 6,
        Gate::T => 7,
        Gate::Tdg => 8,
        Gate::Rx => 9,
        Gate::Ry => 10,
        Gate::Rz => 11,
        Gate::Cz => 12,
        Gate::Swap => 13,
    }
}

#[derive(Debug, Error)]
pub enum CudaBackendError {
    #[error("CUDA driver error: {0}")]
    Driver(String),
    #[error("CUDA kernel compilation error: {0}")]
    Compile(String),
    #[error("state vector for {0} qubits exceeds host indexing limits")]
    StateVectorTooLarge(u32),
    #[error("host state-vector allocation failed: {0}")]
    HostAllocation(String),
    #[error("CUDA workspace lock was poisoned by a previous panic")]
    WorkspacePoisoned,
}

impl From<cudarc::driver::DriverError> for CudaBackendError {
    fn from(error: cudarc::driver::DriverError) -> Self {
        Self::Driver(format!("{error:?}"))
    }
}

impl From<cudarc::nvrtc::CompileError> for CudaBackendError {
    fn from(error: cudarc::nvrtc::CompileError) -> Self {
        Self::Compile(format!("{error:?}"))
    }
}

/// Information about an NVIDIA CUDA device.
///
/// Memory values are a snapshot taken when the information is queried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    /// CUDA device ordinal.
    pub ordinal: usize,
    /// Human-readable device name.
    pub name: String,
    /// Compute capability as (major, minor).
    pub compute_capability: (i32, i32),
    /// Free device memory in bytes at query time.
    pub free_memory_bytes: usize,
    /// Total device memory in bytes.
    pub total_memory_bytes: usize,
}

impl CudaDeviceInfo {
    /// Enumerates CUDA devices visible to the current process.
    ///
    /// This initializes a temporary primary context for each device to query
    /// its properties. A device that cannot create a context or report its
    /// properties causes the enumeration to return an error.
    pub fn enumerate() -> Result<Vec<Self>, CudaBackendError> {
        let count = cudarc::driver::CudaContext::device_count()?;
        let count = usize::try_from(count).map_err(|_| {
            CudaBackendError::Driver("CUDA returned a negative device count".to_owned())
        })?;

        let mut devices = Vec::new();
        devices
            .try_reserve_exact(count)
            .map_err(|error| CudaBackendError::HostAllocation(error.to_string()))?;

        for ordinal in 0..count {
            let context = cudarc::driver::CudaContext::new(ordinal)?;
            let name = context.name()?;
            let compute_capability = context.compute_capability()?;
            let (free_memory_bytes, total_memory_bytes) = context.mem_get_info()?;

            devices.push(Self {
                ordinal,
                name,
                compute_capability,
                free_memory_bytes,
                total_memory_bytes,
            });
        }

        Ok(devices)
    }

    /// Queries one CUDA device by ordinal.
    pub fn query(ordinal: usize) -> Result<Self, CudaBackendError> {
        let context = cudarc::driver::CudaContext::new(ordinal)?;
        let name = context.name()?;
        let compute_capability = context.compute_capability()?;
        let (free_memory_bytes, total_memory_bytes) = context.mem_get_info()?;

        Ok(Self {
            ordinal,
            name,
            compute_capability,
            free_memory_bytes,
            total_memory_bytes,
        })
    }
}

#[derive(Default)]
struct Workspace {
    host_state: Vec<f64>,
    host_controls: Vec<u64>,
    host_result: Vec<f64>,
    device_state: Option<cudarc::driver::CudaSlice<f64>>,
    device_controls: Option<cudarc::driver::CudaSlice<u64>>,
}

/// Dense complex-f64 state-vector backend running gate kernels on an NVIDIA GPU.
///
/// Create it only after confirming that a compatible CUDA driver and NVRTC
/// runtime are available. Kernel compilation happens once during construction.
/// A backend reuses its device buffers and serializes executions that share
/// this workspace.
pub struct CudaBackend {
    _context: std::sync::Arc<cudarc::driver::CudaContext>,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    _module: std::sync::Arc<cudarc::driver::CudaModule>,
    apply_gate: cudarc::driver::CudaFunction,
    device_ordinal: usize,
    workspace: std::sync::Mutex<Workspace>,
}

impl CudaBackend {
    /// Initializes a CUDA context and compiles the state-vector gate kernel.
    pub fn new(device_ordinal: usize) -> Result<Self, CudaBackendError> {
        let context = cudarc::driver::CudaContext::new(device_ordinal)?;
        let stream = context.default_stream();
        let ptx = cudarc::nvrtc::compile_ptx(include_str!("../kernels/statevector.cu"))?;
        let module = context.load_module(ptx)?;
        let apply_gate = module.load_function("apply_gate")?;

        Ok(Self {
            _context: context,
            stream,
            _module: module,
            apply_gate,
            device_ordinal,
            workspace: std::sync::Mutex::new(Workspace::default()),
        })
    }

    pub fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    fn execute_statevector(&self, circuit: &Circuit) -> Result<Vec<Complex64>, CudaBackendError> {
        let dimension = 1usize
            .checked_shl(circuit.num_qubits)
            .ok_or(CudaBackendError::StateVectorTooLarge(circuit.num_qubits))?;
        let scalar_count = dimension
            .checked_mul(2)
            .ok_or(CudaBackendError::StateVectorTooLarge(circuit.num_qubits))?;

        let mut workspace = self
            .workspace
            .lock()
            .map_err(|_| CudaBackendError::WorkspacePoisoned)?;
        let Workspace {
            host_state,
            host_controls,
            host_result,
            device_state,
            device_controls,
        } = &mut *workspace;

        if host_state.capacity() < scalar_count {
            host_state
                .try_reserve_exact(scalar_count.saturating_sub(host_state.len()))
                .map_err(|error| CudaBackendError::HostAllocation(error.to_string()))?;
        }
        host_state.resize(scalar_count, 0.0);
        host_state.fill(0.0);
        host_state[0] = 1.0;

        if device_state
            .as_ref()
            .is_none_or(|buffer| buffer.len() < scalar_count)
        {
            *device_state = Some(self.stream.alloc_zeros(scalar_count)?);
        }
        self.stream.memcpy_htod(
            host_state,
            device_state.as_mut().expect("state buffer initialized"),
        )?;

        collect_control_data_into(circuit, host_controls)?;
        if device_controls
            .as_ref()
            .is_none_or(|buffer| buffer.len() < host_controls.len())
        {
            *device_controls = Some(self.stream.alloc_zeros(host_controls.len())?);
        }
        self.stream.memcpy_htod(
            host_controls,
            device_controls
                .as_mut()
                .expect("control buffer initialized"),
        )?;

        if host_result.capacity() < scalar_count {
            host_result
                .try_reserve_exact(scalar_count.saturating_sub(host_result.len()))
                .map_err(|error| CudaBackendError::HostAllocation(error.to_string()))?;
        }
        host_result.resize(scalar_count, 0.0);

        let mut control_offset = 0usize;
        for operation in &circuit.operations {
            match operation {
                Operation::Gate(gate) if gate.gate != Gate::I => {
                    let gate_id = gate_code(gate.gate);
                    let target0 = gate.targets[0];
                    let target1 = gate.targets.get(1).copied().unwrap_or(0);
                    let theta = gate
                        .params
                        .first()
                        .map(|parameter| parameter.value)
                        .unwrap_or(0.0);
                    let control_count = gate.controls.len();
                    let state_buffer = device_state.as_mut().expect("state buffer initialized");
                    let control_buffer = device_controls
                        .as_ref()
                        .expect("control buffer initialized");
                    let mut builder = self.stream.launch_builder(&self.apply_gate);
                    builder.arg(state_buffer);
                    builder.arg(&dimension);
                    builder.arg(&gate_id);
                    builder.arg(&target0);
                    builder.arg(&target1);
                    builder.arg(&theta);
                    builder.arg(control_buffer);
                    builder.arg(&control_offset);
                    builder.arg(&control_count);
                    // The kernel uses a fixed grid and a grid-stride loop so
                    // state-vector dimensions are not truncated to u32.
                    unsafe {
                        builder.launch(cudarc::driver::LaunchConfig {
                            grid_dim: (1024, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    }
                    control_offset += control_count;
                }
                Operation::Gate(gate) => {
                    control_offset += gate.controls.len();
                }
                Operation::Barrier { .. } => {}
                Operation::Measure { .. } | Operation::Reset { .. } | Operation::IfElse { .. } => {
                    unreachable!("request preflight rejects non-unitary and dynamic operations")
                }
            }
        }

        self.stream.memcpy_dtoh(
            device_state.as_ref().expect("state buffer initialized"),
            host_result,
        )?;
        let (amplitudes, remainder) = host_result.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        Ok(amplitudes
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect())
    }
}

impl ExecutionBackend for CudaBackend {
    fn capabilities(&self) -> &BackendCapabilities {
        &CAPABILITIES
    }

    fn validate_request(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<(), SimulationError> {
        validate_request_contract(circuit, request)
    }

    fn execute(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<ExecutionOutput, SimulationError> {
        self.validate_request(circuit, request)?;
        self.execute_statevector(circuit)
            .map(ExecutionOutput::StateVector)
            .map_err(|error| SimulationError::BackendExecutionFailed {
                backend: BACKEND_ID.to_owned(),
                message: error.to_string(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quosep_qci::{GateOperation, Parameter};

    #[test]
    fn control_data_uses_non_null_sentinel_for_uncontrolled_circuits() {
        let circuit = Circuit::new(2);
        let mut controls = Vec::new();
        collect_control_data_into(&circuit, &mut controls).unwrap();
        assert_eq!(controls, vec![0]);
    }

    #[test]
    fn control_data_reuses_existing_host_capacity() {
        let circuit = Circuit::new(2);
        let mut controls = Vec::with_capacity(8);
        collect_control_data_into(&circuit, &mut controls).unwrap();
        let capacity = controls.capacity();
        let pointer = controls.as_ptr();

        collect_control_data_into(&circuit, &mut controls).unwrap();

        assert_eq!(controls, vec![0]);
        assert_eq!(controls.capacity(), capacity);
        assert_eq!(controls.as_ptr(), pointer);
    }

    #[test]
    fn control_data_preserves_order_and_polarity() {
        use quosep_qci::Control;

        let mut circuit = Circuit::new(3);
        let mut gate = GateOperation::new(Gate::X, vec![2]);
        gate.controls = vec![
            Control {
                qubit: 0,
                value: true,
            },
            Control {
                qubit: 1,
                value: false,
            },
        ];
        circuit.operations.push(Operation::Gate(gate));

        let mut controls = Vec::new();
        collect_control_data_into(&circuit, &mut controls).unwrap();
        assert_eq!(controls, vec![1, 2]);
    }

    #[test]
    fn gate_codes_are_stable_and_dense() {
        let gates = [
            Gate::I,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::H,
            Gate::S,
            Gate::Sdg,
            Gate::T,
            Gate::Tdg,
            Gate::Rx,
            Gate::Ry,
            Gate::Rz,
            Gate::Cz,
            Gate::Swap,
        ];
        for (expected, gate) in gates.into_iter().enumerate() {
            assert_eq!(gate_code(gate), expected as u32);
        }
    }

    #[test]
    fn capabilities_cover_qci_unitary_gate_set() {
        assert_eq!(CAPABILITIES.supported_gates.len(), 14);
        assert_eq!(CAPABILITIES.max_gate_arity, 2);
        assert!(CAPABILITIES.supports_controls);
        assert!(CAPABILITIES.supports_negative_controls);
        assert!(!CAPABILITIES.supports_measurement);
        assert!(!CAPABILITIES.supports_reset);
    }

    #[test]
    fn request_preflight_accepts_unitary_statevector_circuit() {
        let mut circuit = Circuit::new(2);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
        circuit.operations.push(Operation::Gate(GateOperation {
            gate: Gate::Rx,
            targets: vec![1],
            params: vec![Parameter::angle_radians(0.25)],
            parameter_values: vec![],
            controls: vec![],
            op_id: None,
        }));
        assert!(validate_request_contract(
            &circuit,
            ExecutionRequest::new(ExecutionMode::StateVector, 0)
        )
        .is_ok());
    }

    #[test]
    fn request_preflight_rejects_measurement_and_reset() {
        let mut measured = Circuit::new(1);
        measured.num_clbits = 1;
        measured.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        assert!(matches!(
            validate_request_contract(
                &measured,
                ExecutionRequest::new(ExecutionMode::StateVector, 0)
            ),
            Err(SimulationError::UnsupportedOperationForMode {
                operation: 0,
                mode: ExecutionMode::StateVector
            })
        ));

        let mut reset = Circuit::new(1);
        reset.operations.push(Operation::Reset {
            qubit: 0,
            op_id: None,
        });
        assert!(matches!(
            validate_request_contract(&reset, ExecutionRequest::new(ExecutionMode::StateVector, 0)),
            Err(SimulationError::UnsupportedOperationForMode {
                operation: 0,
                mode: ExecutionMode::StateVector
            })
        ));
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and a compatible CUDA/NVRTC runtime"]
    fn gpu_statevector_matches_qsim_reference_for_gates_and_controls() {
        use quosep_qci::Control;
        use quosep_qsim::run_statevector;

        let mut circuit = Circuit::new(3);
        for gate in [
            (Gate::I, 0),
            (Gate::X, 0),
            (Gate::Y, 1),
            (Gate::Z, 2),
            (Gate::H, 0),
            (Gate::S, 1),
            (Gate::Sdg, 2),
            (Gate::T, 0),
            (Gate::Tdg, 2),
        ] {
            circuit
                .operations
                .push(Operation::Gate(GateOperation::new(gate.0, vec![gate.1])));
        }
        for (gate, qubit, angle) in [
            (Gate::Rx, 0, 0.731),
            (Gate::Ry, 1, -1.217),
            (Gate::Rz, 2, 2.413),
        ] {
            circuit.operations.push(Operation::Gate(GateOperation {
                gate,
                targets: vec![qubit],
                params: vec![Parameter::angle_radians(angle)],
                parameter_values: vec![],
                controls: vec![],
                op_id: None,
            }));
        }
        let mut controlled_x = GateOperation::new(Gate::X, vec![2]);
        controlled_x.controls.push(Control {
            qubit: 0,
            value: true,
        });
        controlled_x.controls.push(Control {
            qubit: 1,
            value: false,
        });
        circuit.operations.push(Operation::Gate(controlled_x));
        let mut controlled_cz = GateOperation::new(Gate::Cz, vec![0, 2]);
        controlled_cz.controls.push(Control {
            qubit: 1,
            value: true,
        });
        circuit.operations.push(Operation::Gate(controlled_cz));
        let mut controlled_swap = GateOperation::new(Gate::Swap, vec![0, 1]);
        controlled_swap.controls.push(Control {
            qubit: 2,
            value: false,
        });
        circuit.operations.push(Operation::Gate(controlled_swap));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::Tdg, vec![2])));

        let backend = CudaBackend::new(0).unwrap();
        let request = ExecutionRequest::new(ExecutionMode::StateVector, 0);
        let actual = match backend.execute(&circuit, request).unwrap() {
            ExecutionOutput::StateVector(state) => state,
            other => panic!("unexpected CUDA output: {other:?}"),
        };
        let expected = run_statevector(&circuit).unwrap();

        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (*actual - *expected).norm() < 1.0e-9,
                "amplitude {index}: {actual:?} != {expected:?}"
            );
        }
    }

    #[test]
    fn request_preflight_rejects_trajectory_and_shots() {
        let circuit = Circuit::new(1);
        assert!(matches!(
            validate_request_contract(
                &circuit,
                ExecutionRequest::new(ExecutionMode::Trajectory, 0)
            ),
            Err(SimulationError::UnsupportedExecutionMode {
                mode: ExecutionMode::Trajectory
            })
        ));
        assert!(matches!(
            validate_request_contract(
                &circuit,
                ExecutionRequest::new(
                    ExecutionMode::Shots {
                        shots: 8,
                        output: quosep_qsim::ShotOutput::Detailed,
                    },
                    0
                )
            ),
            Err(SimulationError::UnsupportedExecutionMode {
                mode: ExecutionMode::Shots { .. }
            })
        ));
    }
}
