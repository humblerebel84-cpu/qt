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
  eps_max = 1.0e-2 : f64,
  alpha_cut = 1.0e-5 : f64,
  beta_fault = 1.0e-4 : f64,
  sweep_objective = "min_eps_wc",
  sweep_candidates = [
    [7, 150], [7, 300],
    [9, 200], [9, 400],
    [11, 300], [11, 600],
    [13, 400], [13, 800]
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
  mode = "timeout",
  W_max_cyc = 5000 : i32,
  gamma_timeout = 1.0e-3 : f64,
  gamma_stall = #ltc.none,
  plugin_id = "builtin.timeout_v1",
  contention_group = "link_0"
>

#admitted = #ltc.admitted_contract<
  profile_hash = "sha256:9f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e1",
  admitted_d = 9 : i32,
  admitted_pool = 400 : i32,
  D_buf_cyc = 14 : i32,
  H_max_cyc = 9 : i32,
  spec_cap_cyc = 9 : i32,
  T_prog_cyc = 100000000 : i64,
  M_max = 2 : i32,
  eps_wc = 6.40e-3 : f64,
  eps_slack = 3.60e-3 : f64,
  template_lut_sym = @lut_sc_grid_2d_d9,
  witness_hash = "sha256:4b11a8c04b11a8c04b11a8c04b11a8c04b11a8c04b11a8c04b11a8c04b11a8c0"
>

module attributes {
  ltc.version = "1.0",
  ltc.schedule_verified = true,
  ltc.active_patches = 50 : i32,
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

  func.func @distributed_t_gadget_tail(
      %q_comp : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %q_comm : !ltc.lqubit<family="q412", d=2, orient="iso">,
      %fac    : !ltc.factory_slot<kind="magic_t", phase="isolated">,
      %q_a1   : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %q_a2   : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %q_a3   : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %batch_0 : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>,
      %batch_1 : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>,
      %batch_2 : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>,
      %batch_3 : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {

    %q_link = ltc.code_convert %q_comm {
      src_d = 2 : i32, dst_d = 9 : i32,
      latency_cyc = 9 : i32, error_cost = 1.4e-6 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 2.3042e-4 : f64
    } : (!ltc.lqubit<family="q412", d=2, orient="iso">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="zx">

    %q_aligned = ltc.patch_rotate %q_link {
      latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 2.2731e-4 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="zx">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q_m0 = ltc.remote_seam_merge %q_comp, %q_aligned, %batch_0 {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 2.2197e-4 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q_m1 = ltc.remote_seam_merge %q_m0, %q_a1, %batch_1 {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 1.7026e-4 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q_m2 = ltc.remote_seam_merge %q_m1, %q_a2, %batch_2 {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 1.1855e-4 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q_merged = ltc.remote_seam_merge %q_m2, %q_a3, %batch_3 {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 6.684e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    %q_t, %m_bit = ltc.t_inject %q_merged, %fac {
      latency_cyc = 18 : i32, error_cost = 1.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 1.513e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.factory_slot<kind="magic_t", phase="isolated">)
     -> (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)

    %q_out = ltc.cond_clifford "S" %q_t if %m_bit {
      latency_cyc = 9 : i32, error_cost = 0.0 : f64,
      branch_class = #ltc.branch<"clifford_sinkable">,
      max_sink_cyc = 9 : i32,
      component_id = 0 : i32, eps_suffix = 1.71e-6 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    return %q_out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
