# Middle Stage Plan: December 2026 to April 2027

Companion to [00-main-plan.md](00-main-plan.md). That file lists *what* each phase contains; this file adds **dates**, the **interim report and demo**, the **evaluation design**, and the **user evaluation** that the FYP course expects (Topic 6, "The Middle Stage and Methodologies"; Topic 7, "Writing Interim Report and the Interim Review"):

- the prototype is finished by **end of February**, then improved until **April**;
- the prototype is **evaluated**: users test it, performance is measured, and the other non-functional requirements are checked;
- the methodology is **build-and-test**: the build is written up as the *solution design*, the test as the *evaluation design*.

## Course deadlines (Topic 7)

| Deliverable | Date |
|---|---|
| **Interim report** | **Saturday 16 January 2027** |
| **Interim demo** (supervisor + second examiner) | **Before 5 February 2027**, date arranged with them |
| Final presentation | 16 April 2027 (tentative) |
| Final report | Week of 30 April 2027 (tentative) |

The other dates in this file are a team proposal built around these four.

---

## 1. Where we stand (11 December 2026)

| Item | Status |
|---|---|
| Phase 0 (shared code, YOLO26 checks) | Done |
| Phase 1 (data and baselines) | Done, one seed, 50 epochs, local RTX 5060 Ti |
| Code for later phases (attention, distillation, NWD, edge loss, pruning, INT8, demo tabs) | Written and unit-tested, **not yet run as experiments** |
| Proposal draft (`proposal/proposal.md`, PR #5) | Chapters 1–3 drafted. It becomes the **base of the interim report** (section 3) |

Problems found in Phase 1 that must be handled **before** comparing variants:

1. **Plan A:** the crab class is never detected, although it has the most training boxes; the validation score also peaks within the first ten epochs (overfitting).
2. **Plan B:** the teacher (mAP@0.5 0.647) is only 1.2 points above the student (0.635) and is worse on sandstorm images, so distillation has little room.
3. **Tooling gaps:** `weather/prune.py` does not finish yet (needed in Phase 6), and a results row is matched without its number of epochs, so a rerun with another length logs nothing (see `CLAUDE.md`). Fix the second before Phase 5.
4. **Open decisions:** D6 (accuracy targets), D7 (owners of A, B, D), D8 (where weights go), D10 (which split is reported).

### Phase 2 quick wins: preliminary results (11 December 2026)

Seed 0 only, 50 epochs unless stated, local RTX 5060 Ti, commit `ae874bc2`, run with `python -m scripts.trainAllPlans --phase 2 --epochs 50 --project runs`; rows in `results/*.csv`. One seed cannot pass the claim rule of section 5 (gain > 1 point **and** > std over 3 seeds), so these are exploration numbers for the interim report, not claims.

| Plan | Run | Main metric | Phase 1 reference | Reading |
|---|---|---|---|---|
| A | `cbam-a` (U2) | val mAP50 0.601 (crab 0.000) | `baseline-50ep` 0.597 (crab 0.000) | +0.4, within one-seed noise |
| A | `enhance-baseline` (U1, enhanced train and val images) | val mAP50 0.592 (crab 0.000) | 0.597 | −0.5; enhancement does **not** recover crab (D14 stands) |
| B | `teacher-100ep` (YOLO26m) | fold 0 mAP50 0.638 | `teacher` 50 ep 0.647 | Twice the epochs does not help: the medium teacher is saturated |
| B | `student-100ep` (YOLO26n) | 0.630 | `student` 50 ep 0.635 | Same |
| B | `distill-lambda0` (teacher loaded, distillation weight 0) | 0.628 | `student` 0.635 | Control behaves like the plain student, as expected |
| C | `p2` (S1) | val mAP50 0.267, AP_small 0.078 | `baseline` 0.291, 0.083 | −2.4; only layers 0–16 start pretrained, 50 epochs may be too few |
| C | `baseline@960` (input 960 px, batch 8) | val mAP50 0.390, **AP_small 0.138** | 0.291, 0.083 | **+9.9 mAP50, AP_small +66 % relative**; GFLOPs 5.4 → 12.5 |
| D | `E2` (weighted BCE + weighted IoU) | S-measure 0.851 COD10K / 0.852 CAMO | `E1` 0.853 / 0.854 | S flat; E-mean +2.7 / +1.9, weighted F +2.3 / +1.5, MAE slightly lower |

What this means for Phase 3:

- **A:** neither quick win fixes crab, which supports D14 (the model memorises static crab positions in the training clips). The 5 classes other than crab carry the comparison; report crab separately rather than hide it.
- **B:** with the YOLO26m teacher only about 1 point above the student, distillation cannot show a clear gain. Options for the team: a larger teacher (YOLO26l or x; `weather/train.py` fixes `teacherScale = "m"` today), or report distillation per weather where the teacher leads (fog +6.9, rain +7.0 and snow +3.1 points in Phase 1; sandstorm −10.2). Decide before running distillation on all folds.
- **C:** input size is by far the largest lever. Comparing variants fairly needs one shared image size, so the team must decide whether every Plan C run (baseline and variants) moves to 960 px; that also doubles the cost and must be timed against the ≥ 30 FPS target.
- **D:** keep E2 as the base for E3 (edge branch); its gains are in E-measure and weighted F, not S-measure.

### Plan C input size over 3 seeds (20 December 2026)

Seeds 1 and 2 of `baseline` (640 px) and `baseline@960` (960 px, batch 8) were added on commit `28ad8322`; seed 0 is the row above for 960 px and the Phase 1 `baseline` row (`8b527eca`) for 640 px, which ran the same baseline code. 50 epochs, `val`, NMS-free head, local RTX 5060 Ti. Mean ± std over seeds 0, 1 and 2:

| Metric | 640 px | 960 px | Gain |
|---|---|---|---|
| mAP50 | 0.295 ± 0.003 | 0.393 ± 0.004 | +9.8 |
| mAP50-95 | 0.161 ± 0.002 | 0.229 ± 0.002 | +6.8 |
| AP_small | 0.084 ± 0.002 | 0.138 ± 0.001 | +5.4 |

The gain passes the claim rule of section 5 (> 1 point and > std) on every metric. Speed at 960 px (GFLOPs 5.4 → 12.5) is still not measured against the ≥ 30 FPS target, so whether all Plan C runs move to 960 px stays a team decision for G2.

---

## 2. Timeline

| Weeks | Dates | Phase | Main work | Gate / milestone |
|---|---|---|---|---|
| 1 | 14–20 Dec | Close-out of Phase 1 | Inspect Plan A crab labels and images; choose Plan B's stronger teacher (longer training or `yolo26s/l`); fix results-row matching; settle D6–D10 at one team meeting; set up the interim report file from the proposal | Decisions logged in `decisions.md` |
| 2–3 | 21 Dec – 3 Jan | 2 Quick wins | A: U1, U2 · B: teacher on all folds, λ = 0 check · C: S1, image size · D: E2. These are the **preliminary results** of the interim report | **G2** on 3 Jan |
| 4–5 | 4–16 Jan | Interim report (+ Phase 3 runs overnight) | Write the new parts listed in section 3; each member writes their own Appendix C report; Phase 3 runs start on the GPU in the background | **Interim report: Sat 16 Jan** |
| 6–7 | 17–31 Jan | 3 New modules + interim demo | A: U3, U4 · B: W3 · C: S2–S4 · D: E3. Demo shows all four tabs with baseline vs best-so-far; rehearse (section 4) | **G3** on 31 Jan: redesign point (below) |
| 7–8 | by 5 Feb | Interim demo | Book the slot with the supervisor and second examiner in week 5 | **Interim demo: before 5 Feb** |
| 8–10 | 1–21 Feb | 4 Custom objectives | A: U5, U6 · B: W4–W6 · C: S5, S6 · D: E4–E6; act on interim feedback | **G4** on 21 Feb |
| 11 | 22–28 Feb | **Prototype freeze** | Each plan fixes its proposed method; demo runs from a fresh clone | **Prototype complete: 28 Feb** |
| 12–14 | 1–21 Mar | 5 Final runs + 6 Speed | Three seeds (five folds for B) overnight; ablations; export and speed benchmark; pruning and INT8 (B) | **G5/G6** on 21 Mar |
| 13–15 | 8–28 Mar | User evaluation | Prepare in week 12, run sessions in weeks 13–14, analyse in week 15 (section 6) | Results table and notes |
| 16–18 | 29 Mar – 16 Apr | Final report draft + presentation | Failure-case gallery, results chapter, slides, two rehearsals | **Final presentation: 16 Apr** |
| 19–20 | 17–30 Apr | Final report | Act on presentation feedback; proof-read; buffer for late runs | **Final report: week of 30 Apr** |

Holidays inside this window (Christmas, Lunar New Year in early February, Easter at the end of March) are not removed from the table: queue long runs overnight or over the holiday instead. Weeks 4–5 are mostly writing, so keep the GPU busy with Phase 3 runs at night.

**Redesign point at G3.** Topic 6 expects designs to change. At G3 each owner keeps only the modules whose gain is larger than about one mAP point (or 0.01 S-measure for D) on the one-seed exploration run. Dropped modules stay in the report as negative results; they are not rerun with three seeds.

**Compute.** One overnight run of all four Phase 1 baselines took about 3 h 40 min on the RTX 5060 Ti. Phase 5 is roughly 3 seeds × 2 models × 4 plans plus 5 folds for B, so book the GPU from week 12 and use the existing scheduled task (`scripts/trainAllPlans.py`). Members with their own GPU run their own exploration runs.

---

## 3. Interim report (due 16 January)

Topic 7 places the interim report between the proposal and the final report: the introduction and background change a little, the **methodology changes a lot**, and a progress report is added. Start from `proposal/proposal.md`.

| Part | What Topic 7 asks | Starting point | New work |
|---|---|---|---|
| Cover, abstract, contents | Abstract ≤ 200 words: why the project started, what this report is for | Proposal cover | Write the abstract |
| Ch 1 Introduction | Updated aim and objectives; if nothing changed, say so | Proposal 1.1–1.3 | One paragraph on changes (for example the clip-level Brackish split, D13), agreed with the supervisor |
| Ch 2 Literature review | Extended, specific to the problem: why each technique is relevant and how it is applied | Proposal 2.1–2.2 (26 references) | Add papers found since; tie each one to the plan that uses it |
| Ch 3A Requirements, technologies, gap | Revised functional and non-functional requirements | Proposal 3.2 | Update with what Phase 1 showed |
| Ch 3B System design | Architecture, UI, database, modules, algorithms, data structures | Proposal 3.3 | **Major upgrade:** one diagram per proposed method; module table with input/output; demo UI screenshot; results-CSV and manifest schemas; state that no database is used |
| Ch 3C Implementation issues | **New:** languages, libraries, integration | `CLAUDE.md` findings | Python, PyTorch, Ultralytics 8.4.175 pin; local GPU + Colab + Drive + Hugging Face; custom layers and pretrained transfer; validation not NMS-free by default; DAWN class renumbering; Brackish frame leak and re-split |
| Ch 3D Evaluation plan | **New:** performance evaluation, user evaluation, experiments | Sections 5 and 6 of this file | Copy and tighten |
| Conclusion | Short | — | Write |
| Appendix A Progress report | Tasks completed and ongoing, each tied to an objective, with % done | Section 1 of this file | Write |
| Appendix B Revised plan | Remaining work only | Section 2 of this file (from week 4) | Copy |
| Appendix C1–C4 Member reports | Each member, 1–2 pages: information box; tasks assigned and status; key successes and failures | — | **Each member writes their own** |

Preliminary results come from Phase 1 baselines plus whatever Phase 2 rows exist by 3 January; label them as one-seed exploration numbers.

---

## 4. Interim demo (before 5 February)

Topic 7: a time-limited session with the supervisor and second examiner, showing the prototype, the results, and a Q&A where **each member answers for their own part**.

- **Prepare:** a one-slide overview of the aim and objectives; one sentence on what the prototype is for; a short run-through of the demo (one image per tab, baseline vs best-so-far, webcam); a results slide per plan.
- **Do not demo everything.** Pick the parts that show the idea working.
- **Expected questions, one owner each:** why YOLO26 and not an older YOLO; why crab is not detected (A); why distil when the teacher is barely better (B); why AP_small is so low and what P2/NWD should change (C); why segmentation instead of boxes (D); is 30 FPS met; why the Brackish split was redone.
- **Rehearse twice** in week 7 with a timer.

---

## 5. Evaluation design (the "test" part)

The project is a **quantitative, experimental** study: in every plan the baseline is the control group and the proposed method is the experimental group, and the only factor that changes is the method. Everything else is held fixed (split, image size, epochs, augmentation, pretrained start, Ultralytics 8.4.175), as set in section 6 of the main plan.

| Plan | Hypothesis | Control | Experimental | Primary metric | Also reported |
|---|---|---|---|---|---|
| A | Attention (and enhancement) improves underwater detection without dropping below 30 FPS | `yolo26n` | best of U1–U4 | mAP@0.5:0.95 on Brackish (clip split) | per class (crab), turbidity curve, URPC/DUO, FPS |
| B | Distillation lets the small student recover part of the teacher's accuracy | `yolo26n` trained alone | `yolo26n` + distillation | mAP@0.5:0.95, 5 folds | per weather, size and FPS after pruning and INT8 |
| C | Multi-scale fusion, attention and NWD improve small-object detection | `yolo26n` | S6 combined model | AP_small (COCO) on VisDrone val | overall mAP, leave-one-out ablation, FPS |
| D | Edge guidance improves camouflaged segmentation, mainly at boundaries | E1 encoder-decoder | full CamoEdge (E6) | S-measure on COD10K and CAMO | boundary F, MAE, E-measure, per category |

**Rules for a claim.** A result counts as an improvement only when the three-seed mean difference is larger than both one mAP point and the standard deviation of either group. Otherwise the report says "no clear difference". Numeric targets per plan are set in week 1 (D6) from the baselines, not afterwards.

**Non-functional requirements** (from Chapter 3.2 of the proposal):

| Requirement | How it is tested | When |
|---|---|---|
| ≥ 30 FPS end to end | `common/benchmark.py`: batch 1, FP16, 640 px, 50 warm-up, 300 timed | Phase 6 (a first figure for the interim demo) |
| Lightweight | Parameters and GFLOPs in every results row | Every run |
| Reproducible | A teammate clones the repo fresh, installs `requirements.txt`, and reproduces one headline row and starts the demo | Weeks 11 and 18 |
| Resumable | Kill a run mid-epoch and resume it | Once, week 2 |
| Data terms respected | No dataset files or Plan B/C weights in git (`git ls-files` check) | Each gate |

---

## 6. User evaluation of the demo (the "invite users" part)

The detection plans are judged by numbers, but Topic 6 also asks for users to test the prototype. The users of the demo are the people listed in Chapter 3.2: researchers, application developers and demo visitors.

- **Participants:** 8–12 people outside the team (classmates, ideally a few with computer-vision background). Ask the supervisor whether an HKMU ethics form or consent form is needed **before** inviting anyone.
- **Tasks** (one session, about 15 minutes each): open the demo; upload a given image in each tab; switch between baseline and proposed; run the webcam; find one failure case.
- **Quantitative:** task success rate and time per task; System Usability Scale (SUS) questionnaire; a blind A/B choice on 10 image pairs ("which output is better?") where one side is the baseline and one the proposed model.
- **Qualitative:** three open questions (what was confusing, what was useful, what would you change), summarised by theme.
- **Output:** a short results table and a list of changes, which feeds the final report.

---

## 7. What to do this week

- [ ] Team meeting: confirm owners of A, B and D (D7), the dates in this file, and D6, D8 and D10 (D9 decided 2026-12-20: the repository stays public).
- [ ] Ask the supervisor: does the interim report replace a separate proposal submission; is an ethics or consent form needed for the user evaluation; when can the interim demo be held.
- [ ] Plan A: look at the crab labels and a sample of crab images; record the finding in `decisions.md`.
- [ ] Plan B: train a stronger teacher on fold 0 and compare it with the 0.647 teacher.
- [ ] Agree on the results-row matching fix (match on `epochs=`) so that Phase 5 reruns are logged.
- [ ] Copy `proposal/proposal.md` into an interim report file with the Topic 7 headings (section 3).
