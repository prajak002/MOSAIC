# RBO-Dyn Gate 0: results (2026-12-11)

**Verdict: FAIL under the pre-registered criteria.**
- 2 of 78 sequences are usable for dynamics, both `microwave`.
- The gate needs at least 3 objects with at least 4 sequences each.
- The failure is caused by the data, not by the code. After the loader bugs were fixed (section 2), the verdict did not
  change. A relaxed post-hoc variant (section 4) still fails.

Raw outputs:
- `results/gate0_summary.json`: run 2, the official run.
- `results/gate0_summary_run1_prefix.json`: run 1, before the bug fixes.
- Diagnostics: `results/diag_lag.json`, `results/diag_fk.json`.

## 1. Run 2: counts (criteria unchanged from `RBO_DYN_ARCH.md` §5)

| Status | Sequences |
|---|---|
| clean | 2 (microwave01, treasurebox21; treasurebox21's base moves, so it is not usable for dynamics) |
| quarantine (index flag) | 1 (microwave04) |
| fail | 73 |
| error | 2 (foldingrule23 and rubikscube29: the index says F/T was used, but no F/T file is in the archive) |

Failure reasons (a sequence can have several):

| Reason | Sequences |
|---|---|
| `urdf_mismatch` | 52 |
| `force_sign_check` | 50 |
| `unexplained_motion` | 21 |
| `no_tool_driven_motion` | 10 |
| `mocap_dropout` | 1 |

Separately, **48 of the 76 loadable sequences have a base that moves** more than 10 mm or 3°. People held or shifted
the object while they actuated it.

## 2. Bugs fixed between run 1 and run 2 (code only; no criterion changed)

- **Mocap rows with a missing marker crashed the loader.** These are rare rows: 2 in book22, 1 in pliers25, 9 in
  tripod25. They are now dropped, and the count is stored as `mocap_rows_dropped`.
- **The tripod object model was never installed.** Zenodo's `tripod.tar` is really gzip, and the fetcher opened it as
  a plain tar. The fetcher now auto-detects the compression (`r|*`).

## 3. Diagnostics: why the failures are real

**Force sign (`diag_lag.py`).**
- A clock-lag scan of ±0.4 s gives no consistent lag; the best lags scatter randomly. Timing does not explain the sign
  failures.
- *Prismatic joints:* the Coulomb term comes out positive in 32 of 32 fits and damping negative in 25 of 32, often with
  R² of 0.6–0.9. This is velocity-weakening (Stribeck-like) friction in drawers and the clamp. It is not a wrench sign
  error. The pre-registered model, with linear damping `b ≥ 0`, is **wrong for these joints**.
- *Small revolute objects* (Rubik's cube, treasure box, cardboard box, globe): I_eff is about 1e-3 kg·m², R² is about
  0.1, and the sign of I is random. These joints are **unidentifiable** at the F/T noise level.

**URDF mismatch (`diag_fk.py`).** For each frame, the joint values were refitted freely to mocap.
- The residual barely changes, for example clamp23 stays at 7.7 mm and 6.3°, and microwave05 at 21 mm.
- So the error is in the dataset's **URDF geometry** (joint placement and marker offsets), not in its joint states.
- Six sequences (globe24/25, book23, clamp25/26, ikea23/25 rb2) are about 180° off even with a free joint value. That
  means a marker was mounted flipped relative to the URDF of that date.

## 4. Post-hoc variants (diagnostic only; not a gate result)

| Variant | Usable sequences per object | Objects with ≥ 4 |
|---|---|---|
| v1, pre-registered | microwave 2 | 0 (FAIL) |
| b left free; I > 0 required only where R² ≥ 0.5 | globe 1, book 2, cardboardbox 3, microwave 2 | 0 (FAIL) |
| … plus the URDF check dropped (joint geometry re-estimated from mocap) | microwave 5, cardboardbox 3, ikeasmall 3, book 2, cabinet 2, … | 1 (FAIL) |
| … plus the base-static rule dropped | 7 objects with ≥ 4 | PASS, but only by moving to floating-base dynamics, which the design excludes (§6) |

## 5. What this means

RBO's F/T subset does not support the planned claim, which was fixed-base, single-joint, force-driven identification
compared with learned dynamics. Two things block it:
1. Most interactions move the base.
2. The joint models need re-estimation.

Rescuing it would take all of the following:
- (a) per-sequence joint geometry estimated from mocap (Gate 2 work, done early);
- (b) a friction model with Stribeck/Coulomb terms instead of `b ≥ 0`;
- (c) generalized forces in a moving base frame, with the base motion treated as an input.

Those are three design changes made **after** seeing the data. They would have to be pre-registered again as a v2,
with a fresh held-out protocol, and stated as such in any paper.
