OPENQASM 2.0;
include "qelib1.inc";
// Unrolled 3-qubit Clifford+T Trotterized Ising step (ZZ couplings + transverse X)
qreg q[3];
creg c[1];

// ZZ(q[0], q[1])
cx q[0], q[1];
t q[1];
cx q[0], q[1];

// ZZ(q[1], q[2])
cx q[1], q[2];
tdg q[2];
cx q[1], q[2];

// Transverse X field approximation in Clifford+T
h q[0];
t q[0];
h q[0];

h q[1];
t q[1];
h q[1];

h q[2];
tdg q[2];
h q[2];

measure q[2] -> c[0];
if (c == 1) x q[0];
