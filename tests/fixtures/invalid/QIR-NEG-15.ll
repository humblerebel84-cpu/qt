; Lowered QIR (LLVM 22 opaque pointers) for ltc v1.0 golden fixture.
; Named metadata and instruction attachments reference numbered MDNodes (!0-!21),
; which qir_ltc_projection_jcs_v1 normalizes away before RFC 8785 JCS hashing.

declare void @__quantum__ltc__code_convert(ptr, i32, i32)
declare void @__quantum__ltc__patch_rotate(ptr)
declare void @__quantum__ltc__remote_seam_merge(ptr, ptr, ptr, i32)
declare i1 @__quantum__ltc__t_inject(ptr, ptr)
declare void @__quantum__ltc__cond_s(ptr, i1)

define ptr @distributed_t_gadget_tail(ptr %q_comp, ptr %q_comm, ptr %fac, ptr %batch) {
entry:
  call void @__quantum__ltc__code_convert(ptr %q_comm, i32 2, i32 9), !ltc.branch !10, !ltc.cyc !11, !ltc.suffix !12, !ltc.comp !13
  call void @__quantum__ltc__patch_rotate(ptr %q_comm), !ltc.branch !10, !ltc.cyc !14, !ltc.suffix !15, !ltc.comp !13
  call void @__quantum__ltc__remote_seam_merge(ptr %q_comp, ptr %q_comm, ptr %batch, i32 9), !ltc.branch !16, !ltc.cyc !11, !ltc.suffix !17, !ltc.comp !13
  %m_bit = call i1 @__quantum__ltc__t_inject(ptr %q_comp, ptr %fac), !ltc.branch !16, !ltc.cyc !18, !ltc.suffix !19, !ltc.comp !13
  call void @__quantum__ltc__cond_s(ptr %q_comp, i1 %m_bit), !ltc.branch !20, !ltc.cyc !11, !ltc.suffix !21, !ltc.comp !13
  ret ptr %q_comp
}

declare void @foo(ptr byval(i64))

define void @bad_byval(ptr %q) {
entry:
  call void @foo(ptr byval(i64) %q)
  ret void
}

!qir.ltc.version  = !{!0}
!qir.ltc.profile  = !{!1}
!qir.ltc.admitted = !{!2}
!qir.ltc.policy   = !{!3}
!qir.ltc.stall    = !{!4}
!qir.ltc.envelope = !{!5}
!qir.ltc.classes  = !{!6}
!qir.ltc.lut      = !{!7, !8, !9}

!0 = !{!"1.0"}
!1 = !{!"sha256:9f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e1", i32 9, i64 1000, i64 1220, i64 4100, i32 32}
!2 = !{!"sha256:9f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e1", i32 9, i32 400, i32 14, i32 9, i32 9, i64 100000000, i32 2, double 6.400000e-03, double 3.600000e-03, !"lut_sc_grid_2d_d9", !"sha256:4b11a8c04b11a8c04b11a8c04b11a8c04b11a8c04b11a8c04b11a8c04b11a8c0"}
!3 = !{!"oldest_direct", !"full_seam_batch", !"async_below_watermark", i32 200, double 9.400000e-01, double 9.620000e-01, double 8.500000e-01, double 2.500000e+04, !"depolarizing_0.25", double 2.500000e+02}
!4 = !{!"timeout", i32 900, double 1.000000e-03, null, !"builtin.timeout_v1", !"link_0"}
!5 = !{i32 3, i32 1, i32 2, !6, !"relocate_clean", !"bulk_edge_corner"}
!6 = !{!"ancilla", !"coupler", !"data"}
!7 = !{i32 0, !"clean", i32 9, i32 18, double 1.200000e-09, double 4.000000e-06, i64 6566}
!8 = !{i32 1, !"bulk_1_data", i32 8, i32 20, double 3.800000e-09, double 1.100000e-05, i64 7120}
!9 = !{i32 2, !"edge_1_coupl", i32 7, i32 22, double 1.200000e-08, double 3.400000e-05, i64 7890}

!10 = !{!"pauli_deferred"}
!11 = !{i32 9}
!12 = !{double 7.529000e-05}
!13 = !{i32 0}
!14 = !{i32 27}
!15 = !{double 7.218000e-05}
!16 = !{!"hard_barrier"}
!17 = !{double 6.684000e-05}
!18 = !{i32 18}
!19 = !{double 1.513000e-05}
!20 = !{!"clifford_sinkable", i32 9}
!21 = !{double 1.710000e-06}
