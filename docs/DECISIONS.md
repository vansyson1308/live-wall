# Decisions

- **D-001 (2026-12-19) Software first, hardware last.** No projector or classroom camera yet. All
  milestones up to M5 are verified on synthetic data with exact ground truth; M6 is bring-up.
- **D-002 Instrument before product.** Gates are set so the system is more precise than the smallest
  injected step of the study (ACCEPTANCE.md §0). Product gates come from Study A results.
- **D-003 Constrained sketch→simulation.** Template library + extracted parameters, deterministic
  physics; no free-form code generation shown to students. Reason: sketch→code success 48% (78% with
  text) [Perception Before Simulation, arXiv 2611.41871]; constrained generation safer than
  unconstrained [doi:10.1088/1361-6552/aea25e].
- **D-004 WildTrack3D offline only.** 1.28 B params, 5.13 GB checkpoint, speed not reported, SAM
  licence. Used for reference labels (after agreement check vs manual labels) and as the heavy end
  of the latency–accuracy front. Not in the live loop unless a measured run meets AC-3.1.
- **D-005 If the base floor > 60 ms on available hardware:** report the floor, add a motion-prediction
  condition (projector-camera prediction reported ~37% error reduction for free-flight objects,
  Knibbe et al. 2015), and restrict threshold claims to the measurable range.
- **D-006 MAGE: open.** Referenced by the owner together with WildTrack3D; no paper of that name
  matched in arXiv/Undermind searches (candidates found: MAGE avatar generator arXiv 2505.06411;
  Mage-VL streaming VLM). Waiting for the exact link before assigning a role.
- **D-007 Projector feedback is a first-class test (S4).** Render-aware masking alone loses the real
  ball when an overlay overlaps it; the baseline fails AC-1.10 by design to make this visible.
