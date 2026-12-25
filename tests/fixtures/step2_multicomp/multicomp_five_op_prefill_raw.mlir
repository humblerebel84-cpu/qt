#profile = #ltc.profile_fingerprint<
  profile_hash = "sha256:9f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e1",
  machine = "sc_grid_2d",
  d = 9 : i32,
  ctrl_fw = "qblox-2.4.1",
  dec_fw = "deltaflow2-3.1.0",
  p_phys = 1.0e-3 : f64,
  tau_se_ns = 1000 : i64,
  t_io_ns = 1220 : i64,
  t_dec0_ns = 4100 : i64,
  D_hw_max_cyc = 32 : i32,
  lambda_fault_per_cyc = 3.3e-10 : f64,
  n_detect_cyc = 4 : i32,
  t_solve_wc_ns = 3500 : i64,
  barrier_set = ["live_cond_meas", "non_clifford", "reset"],
  t_dec_table = [
    [3, 6, 1672],
    [5, 10, 2602],
    [7, 14, 4652],
    [9, 18, 6566]
  ]
>

#envelope = #ltc.defect_envelope<
  k_max = 3 : i32,
  k_resid = 1 : i32,
  c_max = 2 : i32,
  classes = ["ancilla", "coupler", "data"],
  reroute_mode = "relocate_clean",
  template_scope = "bulk_edge_corner"
>

#budget = #ltc.error_budget<
  eps_max = 1.0e-3 : f64,
  alpha_cut = 1.0e-5 : f64,
  beta_fault = 1.0e-4 : f64,
  sweep_objective = "min_eps_wc",
  sweep_candidates = [
    [7, 250], [7, 400],
    [9, 250], [9, 400]
  ]
>

#policy = #ltc.rendezvous_policy<
  select = "oldest_direct",
  batch_commit = "full_seam_batch",
  distill_trigger = "async_below_watermark",
  watermark_pairs = 200 : i32,
  f0_nominal = 0.940 : f64,
  f_cross = 0.962 : f64,
  f_discard = 0.850 : f64,
  tau_coh_us = 25000.0 : f64,
  decay_model = "depolarizing_0.25",
  link_rate_hz = 250.0 : f64
>

#stall_model = #ltc.stall_model<
  mode = "prefill",
  W_max_cyc = #ltc.none,
  gamma_timeout = #ltc.none,
  gamma_stall = #ltc.none,
  plugin_id = "builtin.prefill_v1",
  contention_group = "link_0"
>

#admitted = #ltc.admitted_contract<
  profile_hash = "sha256:9f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e1",
  admitted_d = 9 : i32,
  admitted_pool = 400 : i32,
  D_buf_cyc = 14 : i32,
  H_max_cyc = 9 : i32,
  spec_cap_cyc = 9 : i32,
  T_prog_cyc = 99 : i64,
  M_max = 2 : i32,
  eps_wc = 0.0 : f64,
  eps_slack = 0.0 : f64,
  template_lut_sym = @lut_sc_grid_2d_d9,
  witness_hash = ""
>

module attributes {
  ltc.version = "1.0",
  ltc.schedule_verified = false,
  ltc.active_patches = 20 : i32,
  ltc.resid_tmpl_id = 1 : i32,
  ltc.profile = #profile,
  ltc.envelope = #envelope,
  ltc.budget = #budget,
  ltc.policy = #policy,
  ltc.stall_model = #stall_model,
  ltc.admitted = #admitted
} {
  ltc.template_lut @lut_sc_grid_2d_d9 [
    #ltc.tmpl<id = 0, kind = "clean", d_eff = 9, w_cut = 18, p_cyc = 1.2e-9, d_eps_drop = 4.0e-6, t_dec_ns = 6566>,
    #ltc.tmpl<id = 1, kind = "bulk_1_data", d_eff = 8, w_cut = 20, p_cyc = 3.8e-9, d_eps_drop = 1.1e-5, t_dec_ns = 7120>,
    #ltc.tmpl<id = 2, kind = "edge_1_coupl", d_eff = 7, w_cut = 22, p_cyc = 1.2e-8, d_eps_drop = 3.4e-5, t_dec_ns = 7890>
  ]

  func.func @multicomp_five_op_prefill(
      %q0_comm : !ltc.lqubit<family="q412", d=2, orient="iso">,
      %q0_comp : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %q1_comp : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %fac0 : !ltc.factory_slot<kind="magic_t", phase="isolated">,
      %fac1 : !ltc.factory_slot<kind="magic_t", phase="isolated">,
      %batch0 : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>,
      %batch1 : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {

    %q0_conv = ltc.code_convert %q0_comm {
      src_d = 2 : i32, dst_d = 9 : i32,
      latency_cyc = 9 : i32, error_cost = 1.4e-6 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="q412", d=2, orient="iso">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="zx">

    %q1_rot = ltc.patch_rotate %q1_comp {
      latency_cyc = 9 : i32, error_cost = 2.5e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 1 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q0_rot = ltc.patch_rotate %q0_conv {
      latency_cyc = 9 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="zx">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q0_mrg = ltc.remote_seam_merge %q0_comp, %q0_rot, %batch0 {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q0_t, %m_bit0 = ltc.t_inject %q0_mrg, %fac0 {
      latency_cyc = 18 : i32, error_cost = 1.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.factory_slot<kind="magic_t", phase="isolated">)
     -> (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)

    %q1_t, %m_bit1 = ltc.t_inject %q1_rot, %fac1 {
      latency_cyc = 18 : i32, error_cost = 1.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 1 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.factory_slot<kind="magic_t", phase="isolated">)
     -> (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)

    %q0_c = ltc.cond_clifford "S" %q0_t if %m_bit0 {
      latency_cyc = 9 : i32, error_cost = 0.0 : f64,
      branch_class = #ltc.branch<"clifford_sinkable">,
      max_sink_cyc = 9 : i32,
      component_id = 0 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    cf.cond_br %m_bit1,
      ^bb_then(%q1_t : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">),
      ^bb_else(%q1_t : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)

  ^bb_then(%q1_then : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    %q1_tail = ltc.patch_rotate %q1_then {
      latency_cyc = 9 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 1 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    cf.br ^bb_exit(%q1_tail : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)

  ^bb_else(%q1_else : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    cf.br ^bb_exit(%q1_else : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)

  ^bb_exit(%q1_final : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    %q_out = ltc.remote_seam_merge %q0_c, %q1_final, %batch1 {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 1 : i32, eps_suffix = 0.0 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    return %q_out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
