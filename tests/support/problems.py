"""
Tiny problems with known optima, implementing every algorithm mixin.

Kept small (<= 5 qubits) so each algorithm test runs in well under a second on
the statevector runners.
"""

import itertools

import numpy as np

from quantum_or_lib.algorithms.optimizers._base import BaseOptimizer
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.mixins.ilp import ILPMixin
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.mixins.qmf import QMFMixin
from quantum_or_lib.core.mixins.vqe import VQEMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem
from quantum_or_lib.primitives.encodings import mark_basis_state, unmark_basis_state
from quantum_or_lib.primitives.mixers import xy_mixer


class _Base(QuantumOptimizationProblem):
    """Common boilerplate: decision qubits only, brute-force exact solve."""

    n = 0

    @property
    def num_decision_qubits(self):
        return self.n

    @property
    def num_decision_variables(self):
        return self.n

    @property
    def num_qubits(self):
        return self.n

    def get_ancillas(self):
        return []

    def draw_solution(self, solution, filepath, optimal_solution=None):
        pass

    def decode(self, bitstring):
        # Runners differ on counts keys when not every qubit is measured
        # (see tests/runners/test_conformance.py); decision bits come first.
        return bitstring[: self.n]

    def is_feasible(self, bitstring, threshold=None):
        return True

    def solve_exactly(self):
        best = min(("".join(b) for b in itertools.product("01", repeat=self.n)), key=self.cost)
        return {"solution": best, "cost": self.cost(best)}


class MaxCut(_Base, QAOAMixin, VQEMixin, FVQEMixin, ILPMixin):
    """
    Max-cut on a 4-node graph, phrased as a minimisation with positive costs
    (FVQE needs cost > 0): cost(x) = 1 + |E| - cut(x).

    Optimal cut = 4 of the 5 edges (cost 2), e.g. 0101 / 1010.
    """

    n = 4
    EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]

    def __init__(self, name="maxcut4", instance_id=None):
        super().__init__(name, instance_id)

    def cut(self, x):
        return sum(x[i] != x[j] for i, j in self.EDGES)

    def cost(self, solution):
        return 1 + len(self.EDGES) - self.cut(solution)

    def get_cost_hamiltonian(self):
        # cut = sum (1 - Z_i Z_j)/2  ->  cost = 1 + |E|/2 + 1/2 sum Z_i Z_j
        terms = [(1 + len(self.EDGES) / 2, "I" * self.n)]
        for i, j in self.EDGES:
            s = ["I"] * self.n
            s[i] = s[j] = "Z"
            terms.append((0.5, "".join(s)))
        return terms

    def get_hamiltonian(self):
        return self.get_cost_hamiltonian()

    def get_ansatz(self):
        return ry_brickwork_ansatz

    def get_ilp_model(self):
        import pyomo.environ as pyo

        m = pyo.ConcreteModel()
        m.x = pyo.Var(range(self.n), domain=pyo.Binary)
        m.e = pyo.Var(range(len(self.EDGES)), domain=pyo.Binary)  # edge is cut
        m.c = pyo.ConstraintList()
        for k, (i, j) in enumerate(self.EDGES):
            m.c.add(m.e[k] <= m.x[i] + m.x[j])
            m.c.add(m.e[k] <= 2 - m.x[i] - m.x[j])
        m.obj = pyo.Objective(
            expr=1 + len(self.EDGES) - sum(m.e[k] for k in range(len(self.EDGES))),
            sense=pyo.minimize,
        )
        return m

    def decode_ilp_solution(self, variables):
        return "".join(str(round(variables[f"x_{i}"])) for i in range(self.n))


class PickOne(_Base, QAOAMixin):
    """
    Choose exactly one of 4 items with weights W (one-hot constraint), solved
    with an XY mixer from a one-hot initial state. Optimum: 0100 (weight 1).
    """

    n = 4
    W = [3.0, 1.0, 2.0, 4.0]

    def __init__(self, name="pick-one", instance_id=None):
        super().__init__(name, instance_id)

    def is_feasible(self, bitstring, threshold=None):
        return bitstring[: self.n].count("1") == 1

    def cost(self, solution):
        penalty = 0 if solution.count("1") == 1 else 100
        return sum(w for w, c in zip(self.W, solution) if c == "1") + penalty

    def get_cost_hamiltonian(self):
        # sum_i w_i x_i with x_i = (1 - Z_i)/2
        return [(sum(self.W) / 2, "IIII")] + [
            (-w / 2, "I" * i + "Z" + "I" * (self.n - 1 - i)) for i, w in enumerate(self.W)
        ]

    def get_mixer_hamiltonian(self):
        return xy_mixer(self.n, range(self.n), topology="ring")

    def get_qaoa_state_preparation(self):
        qc = QCircuit(self.n)
        qc.x(self.n - 1)
        return qc


class GroverSearch(_Base, QMFMixin):
    """
    3 decision qubits, 1 MCX ancilla, 1 phase-flip qubit (last).
    cost(x) = int(x, 2) XOR 0b101, so the unique minimum (cost 0) is 101.
    """

    n = 3
    TARGET = 0b101

    def __init__(self, name="grover3", instance_id=None):
        super().__init__(name, instance_id)

    @property
    def num_qubits(self):
        return self.n + 2

    def get_ancillas(self):
        return [self.n]

    def cost(self, solution):
        return int(solution[: self.n], 2) ^ self.TARGET

    def get_grover_oracle(self, threshold=None):
        qc = QCircuit(self.num_qubits, name="Oracle")
        dec, anc, flag = list(range(self.n)), [self.n], self.n + 1
        for x in itertools.product("01", repeat=self.n):
            b = "".join(x)
            if threshold is not None and not self.cost(b) < threshold:
                continue
            # mark_basis_state is LSB-first: decision qubit 0 holds bitstring[0],
            # i.e. the most significant bit of int(b, 2) -> reverse the register.
            v = int(b, 2)
            reg = list(reversed(dec))
            mark_basis_state(qc, v, reg)
            qc.mcx(dec, flag, anc)
            unmark_basis_state(qc, v, reg)
        return qc

    @staticmethod
    def feasibility(bitstring, threshold):
        return threshold is None or GroverSearch().cost(bitstring) < threshold



class SingleEvaluation(BaseOptimizer):
    """
    Optimizer stand-in for runner tests: evaluates theta0 once and returns it.
    Runner tests check correctness (energies, samples), not convergence, and on
    slow backends (IBM transpilation, myQLM sampling) every evaluation counts.
    """

    def optimize(self, evaluator, theta0, num_iterations, callback=None, **_):
        theta = np.asarray(theta0, dtype=float)
        result = evaluator(theta)
        if callback is not None:
            callback(theta, result)
        return theta

    def config_repr(self):
        return "SingleEvaluation"
