# Protocol of the main comparison

What I asked, which rules I had fixed before I saw a result, and what came afterwards. Until all scoring was
done, the plan was only on my own computer and I had not registered it anywhere. No third party can confirm
when I wrote it, so the dates here are my word.

The scores in `outcomes/adaptation/` and `outcomes/stress/` come from my runs of December 2026, with torch
2.14.1, NumPy 2.2.6 and 4 threads. The networks give the same numbers only with these. Repeating TUJI1 and
UMinho with 2 threads and newer packages moved their means by up to 0.02 m, DANN on UMinho by 0.24 m, and
changed one verdict (AdaBN on TUJI1, to equivalent). The other methods did not move.

## Fixed on 2026-12-01, before any adaptation method had run

**The comparison.** `radiomap_drift/scenarios/adaptation.json` lists the tasks. A task has a map, an
unlabelled pool from the changed condition, and test scans from that condition whose positions only the
scoring reads. Where the data allow it, it also has test scans without the change, which give the cost of the
shift. That cost is an estimate, not a test.

**Question 1, against a classic method.** CORAL and optimal transport are compared with KNN after histogram
equalization (HEQ), and DANN, AdaBN and TENT with an MLP after HEQ, under each of the four shifts. That makes
20 comparisons. Each ends as better, worse, equivalent or inconclusive.

**Question 2, against its own locator.** Does a method lower the error of the same locator without adaptation
by at least 0.5 m under all four shifts? Seven methods are asked, HEQ included. A method counts only if it
passes everywhere, so its p-value is the largest of the four. I expected a no: over the months of LIB the
pre-check below had found shifts of only 0.13 to 0.51 m. Two variants were named after the pre-check and
decide nothing: without the months in the library, and without the survey of 2021. The answer is no for all
seven methods, and in both variants too (`against_own_locator.csv`).

**The margin** is 0.5 m. It is my judgement of the smallest difference in mean error worth acting on. I set it
on 2026-11-30, after the pre-check below. The plan also defended it as smaller than the spacing of every map,
which is wrong for TUJI1 (0.42 m).

**Statistics.** The error of a shift is the mean over its tasks of the mean error of each task. Errors of the
networks are first averaged over five seeds, scan by scan. The bootstrap draws places with replacement within
a floor, 10,000 times with seed 20261130, and one draw serves all tasks and methods of a shift. From the
differences come percentile intervals of 95 % and one-sided p-values against ±0.5 m; a comparison is
equivalent if both sides reject. Holm's correction runs over the 40 one-sided and over the 20 equivalence
p-values of question 1, and over the seven methods of question 2, all at 0.05.

**Settings.** None was tuned on the target.

| Part | Setting |
|---|---|
| KNN | Euclidean distance to the mean scan of a point; plain mean of k points |
| k | 1, 3, 5, 7 or 9, by the error on 20 % of the points held out of the map, five times; ties go to the smaller k. HEQ has its own k, CORAL and OT take that of KNN |
| HEQ | mid-ranks of the levels within a scan, turned into normal quantiles; needs no pool |
| CORAL | every AP standardized on each side, identity added to both covariances |
| OT | entropic transport from pool to map, strength 0.1 on the median cost, 1000 iterations |
| MLP | 256 and 128 units with batch normalization, one class per point; position from the five most probable points; weight decay and epochs chosen on the held-out points |
| DANN | one domain layer of 64 units, weight 1, the reversal schedule of the paper; epochs and decay of the MLP |
| AdaBN | means and variances measured again on the pool |
| TENT | one Adam step of 1e-3 per batch of 128, on the test scans themselves |

Papers: HEQ: Fang, Wang, Tsao, [IEEE TVT 2015](https://doi.org/10.1109/TVT.2014.2385814). CORAL: Sun, Feng,
Saenko, [AAAI 2016](https://doi.org/10.1609/aaai.v30i1.10306). OT: Courty et al., [IEEE TPAMI
2017](https://doi.org/10.1109/TPAMI.2016.2615921), with POT (Flamary et al., JMLR 2021). DANN: Ganin et al.,
JMLR 2016. AdaBN: Li et al., [Pattern Recognition 2018](https://doi.org/10.1016/j.patcog.2018.03.005). TENT:
Wang et al., ICLR 2021. Differences to the strongest AP: Hossain et al., [IEEE TMC
2013](https://doi.org/10.1109/TMC.2011.243).

**Also promised beforehand**, without deciding anything: the median and the 90th percentile of the errors and
the median over the tasks (`typical_errors.csv`), how many tasks a method gains or loses by more than the
margin (`tasks_gained_or_lost.csv`), and the answers with a single seed of the networks
(`one_seed_at_a_time.csv`). A check stops the scoring if KNN without a shift is not at least 30 % better than
always answering the centre of the map.

The plan also says that every file of predictions is published with the results. They are not here;
`radiomap-drift run` makes them again.

**What I had already seen.** Plain KNN with k = 3 on a few test sets (S20 to A12 on TUJI1, one later month of
LIB, two later surveys of UMinho), and a pre-check of the size of the shifts with the same KNN on training
scans and pools. The pre-check decided which shifts to study: a change of facing in OpenHPS (+2 and +5 %),
another phone in LIB (-7 %), a LIB map with both facings against left and right (-15 %) and ESP32 channel
measurements that located no better than chance after a day were left out. I wrote that rule down after seeing
the numbers. I had also compared KNN with and without the z-score of each scan, so the z-score is reported as
exploratory only.

## Corrected afterwards

- 2026-12-01: The first run placed map points at coordinates rounded to 1 mm. They are now the mean of the
  coordinates of their scans, as planned, and everything was run again. No estimate moves by a millimetre.
- The plan did not say what TENT does with a last batch of a single scan, which has no variance. Before the
  run I decided to join it to the batch before.
- The estimates of the networks can lie a few micrometres outside the map, because their probabilities are
  32-bit numbers. The check allows 0.01 mm for that.
- The plan says that OT moves a test scan like its nearest pool scan. The version of POT that I ran uses the
  continuous map of the fitted potentials. The results are those of the continuous map.
- The plan calls the 0.1 of OT the default of its paper. It is my own choice.
- The plan says that all test scans of LIB lie at points of the map. Only a third do (13,824 of 41,472 under
  the change of facing, 13,248 of 39,744 over the months); the others are 1.00 m from one.

The scoring was recomputed with a separately written program and other bootstrap seeds. All answers of the two
questions agreed.

## Added later, exploratory

Apart from the z-score and the tuning, which the plan had listed as exploratory, I decided on these after I
had seen the main results. They are in `scenarios/stress.json` and `outcomes/stress/` and change no answer
above. Where it says "reading fixed", I wrote down what an outcome would mean before I ran it.

| Table | Date | What it does |
|---|---|---|
| `tuning` | 2026-12-05, reading fixed | OT, DANN and TENT with other settings, and the best of them chosen with the test labels, as an upper bound |
| `tuning`, "without domain loss" | 2026-12-05, reading fixed | DANN with its adversarial part switched off, because DANN had failed on UMinho |
| `other_margins` | 2026-12-22 | question 2 with margins from 0.1 to 1 m |
| `pool_cuts` | 2026-12-22, reading fixed | CORAL, OT and AdaBN with a pool from half of the points. Which half a LIB scan between two points belongs to was added after the run and before I saw a score |
| `distances_to_map` | 2026-12-22 | how far the test scans lie from the map and from the pool |
| `neighbours_together` | 2026-12-23, reading fixed | the bootstrap draws squares of 3 or 5 m in place of single places, because errors of neighbours go together |
| `bootstrap_seeds` | 2026-12-23, after `neighbours_together` | how often a verdict changes with 55 other seeds |
| `unheard_level` | 2026-12-23, reading fixed | -105 or -100 dBm for an unheard AP |
| `zscore_instead` | 2026-12-01, reading fixed | the z-score of each scan against HEQ and against no scaling |
| `one_phone_as_target` | December 2026 | the A12 apart from the other phones |
| `phone_difference` | 2026-12-01 | on training scans only: what costs more, the levels of the other phone or the set of APs it reports |

Results that go against what I expected or would have liked:

- An unheard level of -100 dBm makes plain KNN 0.19 m better on TUJI1 than the -110 dBm I used everywhere.
- The z-score is 0.56 m better than HEQ with KNN on TUJI1, so HEQ is not the strongest of the simple scalings
  there.
- With the networks of seed 0 only, 17 of the 20 verdicts of question 1 stay the same, with the other seeds 19
  or 20.
- With squares of 3 m, 4 of the 20 verdicts become inconclusive, with 5 m 5. At 3 m the two of AdaBN depend on
  the bootstrap seed. LIB has only 20 and 9 squares per floor, so an unchanged verdict there says little.
- A pool from one side of the building harms the scans of that very side: with it CORAL and OT end 7.15 and
  11.20 m worse than KNN on UMinho, and AdaBN 3.06 m worse than the MLP. On the other side CORAL and OT gain
  nothing there either. With random halves they keep their gain, but on UMinho all of it comes from the last
  three surveys: with the other half as pool it is -0.03 and 0.01 m in the six of 2019. AdaBN keeps its gain
  in both.

## Other analyses, whose code is not here

- A map scanned by several phones (2026-12-22, reading fixed). On TUJI1, leaving out the APs a scan does not
  report gains 0.40 m [0.28, 0.52] with a map from one phone and 0.72 m [0.61, 0.83] when every point is
  scanned by a random one of four phones. I had expected mixing to hurt; it helps. With a map from the user's
  own phone the gain is 0.09 m [-0.01, 0.20], too little to tell. Differences to the strongest AP go the other
  way: the gain falls from 0.54 to 0.09 m.
- Verdicts with tuned settings. If OT, DANN and TENT take the setting that is best on the test labels, 2 of
  the 20 verdicts of question 1 change: OT on TUJI1 becomes equivalent, DANN on UMinho better.
- Before and after a jump. The error without adaptation jumps after month 11 in LIB and after 2019 in UMinho.
  On UMinho OT gains 5.66 m in the last three surveys and 0.50 m in the six of 2019. The numbers follow from
  `errors_by_task.csv`.
- Listed as exploratory in the plan and not run on the main comparison: an older variant of HEQ, HEQ per
  place, mapping onto the training distribution, a probabilistic locator, features from ratios of levels,
  correcting a constant offset with the pool, measurements of my own, and the computing cost of each method.
  Also not run beyond the pre-check: the change of facing in OpenHPS and the second phone in month 25 of LIB,
  both meant as controls that hardly shift, and the ESP32 channel measurements.
