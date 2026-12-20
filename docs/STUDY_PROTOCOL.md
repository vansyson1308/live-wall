# Study protocol (draft v0.1, for preregistration after the adult pilot)

## 1. Gap and contribution
An Undermind deep review (2026-12-18, ~140 papers on latency/registration thresholds) found:
- thresholds depend on what is judged: detection, performance, agency are different points
  (e.g. full-body CAVE: performance/simultaneity affected above 75 ms, agency down above 125 ms
  [Waltemate 2016, doi:10.1145/2993369.2993381]; avatar control critical latency ~80 ms medium/fast,
  ~120 ms slow motion, with performance impaired before perception [Hoyet 2019,
  doi:10.1109/AIVR46125.2019.00066]);
- graphics attached to a moving physical surface are far stricter: 3.87 ms to avoid perceptible
  misalignment in dynamic facial projection at 0.5 m/s [Peng 2023, doi:10.1109/ISMAR59233.2023.00064];
- **no child thresholds and no camera–projector classroom thresholds exist.**
Learning research shows real-time own-motion graphs help and a 20–30 s delay removes most of the
gain [Brasell 1987, doi:10.1002/TEA.3660240409; Duijzer 2019, doi:10.1007/S10648-019-09471-7], but
nothing maps the region between ~50 ms and 20 s. Contribution: the first threshold map for
children in embodied projected physics, by criterion (detection / performance / agency), motion
type and speed, and attached vs. detached overlays — plus its consequence for learning (Study B).

## 2. Study A — thresholds (lab-in-classroom, within-subject)
**Participants.** Pilot: 12 adults (procedure, timing). Main: lower-secondary students (grades 7–9),
target n = 40 (precision-based: threshold estimates with 95% CI half-width ≈ 15% of the mean,
to be re-computed from pilot variance before preregistration).
**Factors.**
- Movement: *walk* (body) vs. *throw/roll* (ball).
- Overlay: *attached* (trail/arrow drawn on the object) vs. *detached* (graph panel beside it).
- Speed band: slow vs. fast (walk 0.5 vs 1.2 m/s; ball ~1.5 vs ~4 m/s).
- Manipulated variable: added latency (log steps from +0 to +400 ms) or spatial offset (0–16 cm),
  in separate blocks; jitter tested in a later, smaller block.
**Tasks and criteria (stated explicitly, measured separately).**
1. *Detection* — 2AFC: "which of the two runs was the wall slower / misplaced?"; 1-up/3-down
   staircase → 79.4% point (STAIR gates validate the procedure in simulation).
2. *Performance* — walk to match a target x(t) graph; score = RMSE between target and walked graph;
   fit performance vs. latency, report the latency at which RMSE rises by a pre-set margin.
3. *Agency/causality* — 7-point "I made the graph move" rating at fixed levels (method of constant
   stimuli, randomized), plus comfort.
**Reporting.** Thresholds per criterion × movement × overlay × speed, with the measured base floor
(glass-to-glass) added: total = floor + injected. Distributions, not only means.

## 3. Study B — learning consequence (classroom, cluster-level)
2 × 2 between classes: display latency *below* vs. *above* the Study A detection threshold ×
*own motion* vs. *watching a peer's motion*; prediction-before-observation in all conditions
[Crouch 2004, doi:10.1119/1.1707018]. Outcome: kinematics-graph understanding pre/post/delayed
(e.g. TUG-K items adapted to Vietnamese, back-translated), plus transfer items. Observer roles for
non-active students follow STEP [Enyedy 2017, doi:10.24251/HICSS.2017.254].

## 4. Apparatus
LiveWall in study mode: injectors (`inject.py`) exact and logged (AC-5.4, AC-5.5); base latency
measured before each session (LATENCY_MEASUREMENT.md); tracking error checked on a calibration
throw/walk each session.

## 5. Analysis (preregistered)
Psychometric fits (Weibull/logistic, lapse-rate free parameter) per participant; hierarchical model
across participants with movement, overlay and speed as fixed effects. Exclusions defined before
data: failed catch trials > 20%, tracking failure in > 10% of trials.

## 6. Ethics and consent (Vietnam)
Minors: consent of the legal representative, and of the child when aged 7 or older for disclosure of
personal information, per Law 91/2025/QH15 as summarised by the Ministry of Public Security
(bocongan.gov.vn); confirm with counsel before the main study. No face recognition; tracks stored,
video only if separately consented; data stored in Vietnam; withdrawal at any time.

## 7. Partner roles
Institute: ethics review route, school access, co-authorship, GPU for offline WildTrack3D labelling.

## Spatial-error budget (D-015)
The spatial error a child sees is the sum of three measured parts, each with its own gate: scale
from accidental rulers (AC-2.9..2.15; refuses above ±5%), tracking on the wall plane (AC-1.x), and
depth when the ball leaves the plane (AC-2.16..2.19). Injected error levels (from 1 cm) are only
interpretable once the session log records all three for that classroom; trials in sessions whose
auto-scale refused, or whose off-plane flag fired, are analysed separately.

## Staircase stop rule and estimator (preregistered, Q-5, D-020)
1-up/3-down on a multiplicative scale (converges on 79.4% correct). Step ×1.5 until the 2nd reversal,
then ×1.2. A run ends at its trial budget, 80 trials per condition (one lesson block), never later;
the reversal count does not end a run. Threshold = geometric mean of an even number of reversals made
with the final ×1.2 step (the coarse-step reversals are dropped); fewer than 2 such reversals → no
estimate (reported as missing, not imputed). Simulated accuracy (AC-3.5): median |relative error|
0.080 over 200 simulated observers.
