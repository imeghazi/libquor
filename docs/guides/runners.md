# Runners: executing one point or several

A runner executes the backend-agnostic `QCircuit` on one backend (numpy, Qiskit Aer, IBM hardware, MyQLM, PennyLane, Matcha). Algorithms only talk to runners through the contract below, so the same algorithm runs on any of them and gives the same results. Only the speed changes.

## The contract

| Method | Who implements it | Role |
|---|---|---|
| `compile(circuit)` | each runner | Flatten and translate the circuit into the backend's format, once per run. Symbolic parameters stay symbolic. |
| `execute_compiled(compiled, params, shots)` | `BaseRunner` (final) | Sample at **one point** (`params`: a dict) or at **several points** (`params`: a list of dicts). |
| `_execute(compiled, params, shots)` | each runner | Sample at one point and return a counts dict. |
| `_execute_points(compiled, params_list, shots)` | `BaseRunner`; overridable | Sample at several points. By default, `_execute` once per point. |
| `expectation_value_compiled(compiled, params, hamiltonian)` | each runner | ⟨ψ\|H\|ψ⟩ at one point. |

A new runner implements `compile`, `_execute` and `expectation_value_compiled`, and nothing more: `execute_compiled` with a list of points works for it as is, one point after the other.

## `execute_compiled`: one point or several

```python
counts      = runner.execute_compiled(compiled, {"t0": 0.3, "t1": 1.2}, shots)   # -> Counts
counts_list = runner.execute_compiled(compiled, [params_1, params_2], shots)     # -> list[Counts]
```

**The guarantee:**

> A list of points gives **exactly** what one call per point would give, in order: the same samples, each `Counts` with its keys in the same order.

Whether the points run one after the other or together is the runner's choice, made in `_execute_points`; the result does not depend on it. A list therefore does **not** mean a batched execution: by default it is a loop.

The conformance tests (`tests/runners/test_conformance.py`) check it on every backend:
- for each point, the distribution against the reference simulator;
- for the numpy runner, the exact identity with one call per point under the same `np.random` seed.

`execute_compiled` also checks `shots > 0` for every runner.

### `Counts`

`Counts` is a plain `dict[str, int]` (`{"0101": 12, …}`), so everything that reads counts keeps working, JSON included. It has one extra attribute:

- `counts.bits`: the outcomes as a `(len(counts), n_bits)` `uint8` array, aligned with the keys and in the same order (`bits[u, j]` = character `j` of the u-th bitstring).

A problem can decode these bits directly, without parsing the strings (see [Modeling a Problem](build_problem.md#costing-samples-costs-and-costs_from_bits)). Runners that sample bits (numpy) provide them; for the others, they are computed from the keys on first access.

### Running several points together: `NumpyFastRunner`

A runner that can run several points faster than one by one overrides `_execute_points`, keeping the guarantee. `NumpyFastRunner` does it for **product-state circuits** (no multi-qubit gates, such as FVQE's p = 1 RY ansatz). Both of its paths go through the same function, `_simulate_density`:

- one point: `_simulate_density(circuit, shots, [params])`;
- several points: `_simulate_density(circuit, shots, params_list)`.

`_simulate_density` keeps each qubit in its own state, with one value per point:
1. each single-qubit gate is applied to all the points at once;
2. it draws `np.random.random((B, shots, q))` in one call, which is the same sequence of random numbers as B single-point calls;
3. it lists each point's distinct outcomes in numeric order of the bitstring, with a single `np.unique`.

One point and several points share one implementation, so the guarantee holds by construction. Entangling circuits go through the statevector, one point after the other.

A future override could, for instance, send all the parameter bindings of a list to Aer in a single job. The algorithms would not change.

## The same pattern for algorithms: `evaluate`

`VariationalAlgorithm.evaluate` follows the same rule:

```python
result  = algo.evaluate(theta)            # one point  -> EvalResult
results = algo.evaluate([θ1, θ2, …])      # several    -> list[EvalResult], in order
```

- Each algorithm implements `_evaluate(thetas)` for a `(B, n_params)` array.
  - **FVQE and CVaR-VQE:** one `execute_compiled` with the list of points, then one `problem.costs_from_bits` on the `bits` of all the `Counts`, then each point's objective (`_result`; CVaR-VQE only redefines `_result`).
  - **QAOA and VQE:** they optimize on expectation values, not samples, and compute them one point after the other.
- **`_optimize`** counts one circuit execution per point, so `n_circuit_executions_history` is unchanged.
- **`ParameterShift`** builds its 2n shifted points in the order (+0, −0, +1, −1, …) and passes them to the evaluator in a single call.

FVQE's sums add the terms in the order of the keys (`np.cumsum` is sequential), so the values are the same floats as a loop over the counts.

### Before and after

One FVQE iteration with q parameters evaluates 2q + 1 points:

```text
before                                       after
──────                                       ─────
evaluate(θ)                                  evaluate(θ)                       1 execute_compiled
for i in range(q):                           ParameterShift → evaluate(2q pts)   1 execute_compiled
    evaluate(θ + π/2 eᵢ)  ┐ 2q calls to          │ (list of points)
    evaluate(θ − π/2 eᵢ)  ┘ execute_compiled     ▼
        │                                    list[Counts] (with .bits)
        ▼                                        │
    counts → problem.costs(strings)              ▼
    (decode each string)                     problem.costs_from_bits(bits)
                                             (one vectorized decode)
```

The results are identical; with `NumpyFastRunner`:

| TSP, Miller encoding, 200 shots, per FVQE iteration | before | after | speed-up |
|---|---|---|---|
| m = 14 (31 qubits) | 0.162 s | 0.015 s | ×10.6 |
| m = 24 (70 qubits) | 0.691 s | 0.054 s | ×12.9 |
| m = 29 (93 qubits) | 1.18 s | 0.090 s | ×13.1 |
| m = 42 (151 qubits) | 3.19 s | 0.238 s | ×13.4 |

These timings include the problem side: in `quantum-or-problems`, `TSPProblem.costs_from_bits` decodes Miller with numba (`fast` extra). With a runner that runs the points one by one, only the problem side speeds things up.
