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
- **D-008 (2026-12-19) Independent review of the M0 harness; all 15 findings fixed.** Main ones:
  `proj_mask` leaked ground truth (now a closed-loop projector built from the system's own output);
  coasts were self-labelled and unscored (now everything shown is scored, a miss = inf); speed was
  scored offline instead of as displayed; sensor noise repeated every 6 frames (now fresh per frame,
  seeded per frame so clips are deterministic even when interleaved); one fixed trajectory per scene
  (now parameters drawn per seed); a missing physics estimate was skipped (now inf); the
  glass-to-glass test gave the decoder its corners and averaged errors (now self-locating decoder,
  per-event P95, blended frames); latency judged on any machine (now reference laptop only).
- **D-009 Every software gate must be reachable.** `python -m livewall feasibility` runs simple
  reference implementations (not shipped) and writes reports/FEASIBILITY.md. Recalibrated on that
  evidence: AC-2.6 0.10 → 0.12 (reference 0.091), AC-2.8 0.10 → 0.15 m/s (reference 0.135: 2 px heel
  noise along the camera's depth axis). All other values unchanged; each is reached by a reference.
- **D-010 Score what the wall shows.** The tracker's `predicted` flag never changes a score; a
  coasting prediction that is wrong is a false lock, a frame with nothing shown is a miss.
- **D-011 Walk-the-graph truth = midpoint of the two heels' floor contacts; students face the wall;
  speed changes are smooth (0.8 s raised cosine, peak ~2.4 m/s²).** A point-mass walker with instant
  speed changes made the velocity gate unreachable by any causal estimator.
- **D-012 Anti-gaming.** Protected files (PROTECTED.sha256, owner/QC regenerate with
  `python -m livewall protect`), import boundary (system code may not import synth/metrics/bench),
  hidden seeds (QC runs `--seed-start 1000`, results printed, never written), and a ratchet
  (reports/RATCHET.json: gates passing at the last sign-off may not regress).
