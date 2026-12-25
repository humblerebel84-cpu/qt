OPENQASM 2.0;
include "qelib1.inc";
// Unrolled 3-qubit Clifford+T Quantum Fourier Transform (QFT-3)
qreg q[3];
creg c[3];

h q[0];
t q[1];
cx q[1], q[0];
tdg q[0];
cx q[1], q[0];
t q[0];
s q[1];

h q[1];
t q[2];
cx q[2], q[1];
tdg q[1];
cx q[2], q[1];
t q[1];

h q[2];
// Swap q[0] and q[2]
cx q[0], q[2];
cx q[2], q[0];
cx q[0], q[2];

measure q[0] -> c[0];
measure q[1] -> c[1];
if (c == 1) z q[2];
