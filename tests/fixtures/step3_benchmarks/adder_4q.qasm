OPENQASM 2.0;
include "qelib1.inc";
// Unrolled 4-qubit Clifford+T ripple-carry step (Cuccaro MAJ/UMA style Toffoli block)
qreg q[4];
creg c[1];

cx q[2], q[1];
cx q[2], q[0];
// Decomposed CCX q[0], q[1], q[2]
h q[2];
cx q[1], q[2];
tdg q[2];
cx q[0], q[2];
t q[2];
cx q[1], q[2];
tdg q[2];
cx q[0], q[2];
t q[1];
t q[2];
h q[2];
cx q[0], q[1];
t q[0];
tdg q[1];
cx q[0], q[1];

// Carry propagation to q[3]
cx q[2], q[3];
t q[3];
s q[3];
measure q[2] -> c[0];
if (c == 1) x q[3];
