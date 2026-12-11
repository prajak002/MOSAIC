# RBO-Dyn v2: experimental protocol, data splits and acceptance criteria

**Status: PROPOSED, not frozen** (see `RBO_DYN_V2_ARCH.md` §0 and §8).
- Thresholds below are fixed at freeze. Any later change must go in §7 with its reason, and is reported as a
  deviation.
- The test set is **single-use**. If the primary gate fails, the result is reported as negative. A v3 would need test
  data that v2 has not touched.

## 1. Units of analysis

**Group** = (object, marker-configuration date). Markers were re-mounted between dates, so calibration does not
transfer across groups.

Eligible groups have ≥ 4 F/T sequences, or ≥ 3 F/T sequences plus same-date non-F/T sequences. From the index:

| Group | F/T seqs | Same-date non-F/T | Split plan (before D1/D2 exclusions) |
|---|---|---|---|
| globe 07-18 | 5 | 0 | Cal 1 / ID 3 / Test 1 |
| laptop 07-18 | 5 | 0 | Cal 1 / ID 3 / Test 1 |
| foldingrule 07-26 | 6 (one has no F/T file) | 0 | Cal 1 / ID 3 / Test 2 → after the missing file, Cal 1 / ID 2 / Test 2 |
| pliers 08-02 | 6 | 0 | Cal 1 / ID 3 / Test 2 |
| treasurebox 08-02 | 6 | 0 | Cal 1 / ID 3 / Test 2 |
| tripod 08-02 | 6 | 0 | Cal 1 / ID 3 / Test 2 |
| rubikscube 09-22 | 6 (one has no F/T file) | 0 | Cal 1 / ID 3 / Test 2 → Cal 1 / ID 2 / Test 2 |
| clamp 08-02 | 4 | 0 | Cal 1 / ID 2 / Test 1 |
| cardboardbox 08-02 | 4 | 0 | Cal 1 / ID 2 / Test 1 |
| microwave 08-02 | 4 | 0 | Cal 1 / ID 2 / Test 1 |
| ikeasmall 08-05 | 5 | 7 | Cal = the non-F/T sequences / ID 3 / Test 2 |
| cabinet 08-21 | 6 | 20 | Cal = the non-F/T sequences / ID 4 / Test 2 |

Groups with fewer sequences are not used, and are listed in the report:
- ikea 07-21 and 07-22 (2 each);
- book 07-30, 07-31 and 08-01;
- clamp 08-03, cardboardbox 08-03, microwave 08-03, rubikscube 08-02.

Planned test pool: 19 sequences over 12 objects, before exclusions.

## 2. Split construction (run once, before any v2 fit)

1. **D1, calibration-free integrity check** on every sequence of the eligible groups. The criteria are v1's own:
   - clock gaps ≤ 50 ms;
   - all markers present;
   - longest frozen mocap ≤ 0.25 s;
   - an F/T file exists;
   - ≥ 20 `tool_driven` samples on at least one joint, using v1's contact and force thresholds;
   - index flags: `joint_model` flags are allowed only in **Cal**, never in ID or Test (the joint is being
     recalibrated anyway); `abnormal_contact` flags are excluded everywhere; `camera_only` and `ft_orientation`
     flags are excluded from Test.

   D1 uses no dynamics fit.
2. **Random assignment.** Within each group, D1-passing sequences are assigned to Cal/ID/Test with `numpy` seed
   **20261211**, following the plan in §1. The result is written to `splits_v2.json`, with the protocol hash and git
   state.
3. **D2, kinematic consistency.** After calibration, for each ID and Test sequence:
   - fit q per frame to the calibrated joint (the observation operator `h`);
   - median residual must be ≤ 5 mm and ≤ 3°.

   Sequences that fail D2 are **dropped and never replaced**. This rules out choosing the test set after seeing the
   data. D2 checks only geometric consistency: it uses no forces and no model prediction.
4. The **sealed loader** enforces Test isolation (ARCH §6). The only operations permitted on Test before the final
   evaluation are D1, D2 and computing `h`, and each is logged.

**Isolation rules (all enforced or audited):**

| Data | May be used for |
|---|---|
| Cal | Joint geometry, marker offsets, filter-window choice |
| ID | Physical parameters, friction-family ladder, B1/B4 training, all hyperparameters (nested leave-one-ID-sequence-out within objects), input normalization |
| Test | Only the final evaluation, run **once**, plus D1/D2 |

- Held-out mocap trajectories are never used to tune anything.
- The test-time initial state `(q, q̇)(t₀)` is taken from Test mocap. That is the definition of the prediction task,
  and it is identical for every model.

## 3. Verification gates (must pass before identification or test)

| Gate | Test | Pass |
|---|---|---|
| **V1** twin = engine | Fast twin vs MuJoCo, on ID-sequence inputs (real wrench + real base motion), random θ inside bounds, 2 s open loop | max \|Δq\| ≤ 1e-3 rad or 1e-3 m on 95% of windows |
| **V2** synthetic recovery | Simulate each ID sequence's real inputs with a known θ\* (drawn from bounds), add noise matched to the Cal residuals, run `ident.py` | For parameters the ladder marks identifiable, θ\* lies inside the 95% profile interval in ≥ 90% of draws. The ladder must not mark a parameter identifiable when its true effect was set to 0. |

If V1 or V2 fails, the code is fixed. Iterating here is allowed because no real-data fit is involved, and the
iterations are logged.

## 4. Data gates

| Gate | Criterion | Pass |
|---|---|---|
| **G0v2** data sufficiency | After D1 and D2 | ≥ 4 objects each with ≥ 1 valid Test **and** ≥ 2 valid ID sequences, and ≥ 8 Test sequences in total. If not, **stop** and report. |
| **G1v2** calibration | Per group, on Cal (bootstrap) | Axis direction 95% CI ≤ 3°; revolute axis-line 95% CI ≤ 10 mm; D2 residual on Cal itself ≤ 3 mm / 2°. Failing groups are dropped. Also report the calibrated model against the dataset URDF. |
| **G2v2** identifiability | Ladder outcome per joint (ARCH §3.4) | **Reporting gate**, with one condition: ≥ 3 objects must have at least one identifiable dissipative parameter (f_c, f_s or b) or an identifiable `s`. Otherwise physics contributes no identified content, and the study stops before Test. |

## 5. Primary evaluation (one-shot, on Test)

**Task: windowed open-loop force replay.**
- Windows start every 0.25 s, at times where the tool is within contact distance or moving samples lie within 0.5 s
  ahead.
- Horizons H ∈ {0.5, 1, 2} s. **The primary horizon is H = 1 s.**

**Metric: normalized joint RMSE,** `nRMSE = RMSE(q) / std(q)`.
- The std is computed per joint over that joint's **ID** sequences.
- One number per Test sequence: the mean over its windows and joints.

**Primary gate G3v2 (MOSAIC vs baselines).** All of the following must hold at H = 1 s:
1. The paired difference `nRMSE(B1) − nRMSE(B4)` per Test sequence has a 95% bootstrap CI above 0.
   - Bootstrap: 10,000 resamples, sequences resampled within objects, and objects resampled.
2. The same holds for `nRMSE(B2b) − nRMSE(B4)`.
3. **Per-object consistency:** B4 has a lower median nRMSE than both B1 and B2b on ≥ ⌈2/3⌉ of the evaluated objects.
4. B4 is not residual-dominated (ARCH §4).

**Physics-attribution gate G4v2** (needed for any claim that *the physical model*, not the residual, is responsible):
- `nRMSE(B2b) − nRMSE(B3)` 95% CI > 0, **and** B3 beats B1 on ≥ half of the objects.

| Outcome | Claim allowed |
|---|---|
| G3 pass, G4 pass | "MOSAIC's moving-base physical model predicts held-out force-driven motion better than learned and conventional engines" |
| G3 pass, G4 fail | "A hybrid helps; physical generalization not shown" |
| G3 fail | Negative result, reported with full per-object tables |

**Reported, not gated:**
- H = 0.5 s and 2 s;
- full-sequence open loop;
- final-state error;
- part pose (mm/°) through forward kinematics;
- error split by sample class (including `unexplained_acceleration` windows);
- ablations A1–A3;
- ladder decisions and parameter intervals per joint;
- all excluded sequences, with their reasons;
- the v1 Gate 0 history and its original criteria.

**Per-object reporting is mandatory.** Every table gives per-object rows before any pooled number.

## 6. Statistical power note

There are at most about 19 Test sequences, and probably fewer after D2. Wide intervals are expected. The gate is
deliberately strict (paired CI plus per-object majority), so a pass is meaningful. A fail at this sample size will be
described as "not demonstrated", not as "disproved".

## 7. Deviations log

| Date | Change | Reason | Seen Test data? |
|---|---|---|---|
| — | — | — | — |
