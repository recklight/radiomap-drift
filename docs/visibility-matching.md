# Visibility-calibrated matching

A rule for the distance between a scan and a map point when the phone of the scan does not report every AP
that the phone of the map does. The code is `radiomap_drift/matching/missing_aps.py`, the tasks and tests are
in `scenarios/missing_aps.json`, the tables in `outcomes/missing_aps/`.

## Why

Take two phones of TUJI1 and only the training scans. If the second phone's levels replace those of the first
at the same points, KNN locates as well as before, to within 0.11 m. If instead the first phone keeps its
levels but loses the APs that the second did not report there, the error rises, for a map of the S20 and the
A12 as the later phone from 2.50 to 7.06 m. So it is in all 20 pairs (`outcomes/stress/phone_difference.csv`):
the damage comes from the missing APs. KNN writes -110 dBm for them and charges the full difference, at the
right point most of all. I have looked at this in the building of TUJI1 only.

## The rule

Everything comes from the scans of the map and an unlabelled pool of the new phone. An AP that no scan of the
map heard is dropped. The mean scan of a map point counts an unheard AP as -110 dBm.

1. *Overall ratio* `g`: APs heard per scan in the pool, divided by the same for the map.
2. *By level.* In bins of 2 dB from -110 to -8 dBm, count how many readings the pool has and how many it
   would have if its phone heard like that of the map. The share is `(found + 20 g) / (expected + 20)`,
   and the shares are then replaced by the closest non-decreasing sequence, since a stronger AP should not
   be missed more often. This is the curve `c`.
3. *By AP.* `r = (found + 5 m) / (expected + 5)`, where `m` is what the curve gives on average for the
   readings of this AP on the map.
4. *Probability* that the new phone reports AP `j` at a point with mean level `v`:
   `p = c(v) * r / m`, kept between 0 and 1.
5. *Spread* `s`: the standard deviation of repeated scans at one point, pooled over the points and the
   APs that every scan of the point heard. If there are no such points, 5 dB.
6. *Distance.* An AP that the scan reports costs the squared level difference, as in KNN. One that it does
   not report costs `min(-2 s^2 ln(1 - p), (v + 110)^2)`, and nothing if the point never heard it either.
7. The position is the mean of the `k` nearest points, with the `k` that KNN chose on the map.

With `p = 1` the cost is that of KNN, so the rule never charges more than KNN does. With `p = 0` it leaves the
AP out. The rule can only help where the new phone reports less than the phone of the map. The constants 20, 5
and 5 dB were written down before the first complete development run.

Also in the scenario:

- `reported_only`: leave out every AP the scan does not report.
- `strongest_ap`: compare the differences to the strongest AP of the scan, over the APs that scan and point
  share, at least three (Hossain et al. 2013). `all_pairs` uses the differences between all pairs,
  `rank_order` the rank correlation.
- `vcm_share_only`: step 3 alone, with `p = r` at every level. `knn_weighted` and `vcm_weighted`: neighbours
  weighted by the inverse distance.
- `vcm_then_coral`: fill every missing AP with its mean at the `k` points nearest by this rule, then CORAL.
  `vcm_or_coral`: `vcm_then_coral` if `g > 1`, otherwise the rule.

## What was fixed beforehand

I wrote two plans, both on 2026-12-01, each before its scoring. Until all scoring was done they were only on
my own computer and registered nowhere, so no third party can confirm the dates. Margin, bootstrap and
correction are those of [protocol.md](protocol.md).

| Plan | Question | Difference (m) | Supported |
|---|---|---|---|
| first | better than KNN by more than 0.5 m between the phones of TUJI1 | -0.73 [-0.81, -0.66] | yes |
| first | not worse than KNN by 0.5 m: LIB, facing | -0.44 [-0.54, -0.33] | yes |
| first | the same: LIB, months | -0.60 [-0.74, -0.46] | yes |
| first | the same: UMinho, months | -1.93 [-2.67, -1.24] | yes |
| first | better by more than 0.5 m than each of five other methods on TUJI1 | -0.25 to `reported_only`, -0.14 to `strongest_ap` | no |
| first | better than KNN by more than 0.5 m on UJIIndoorLoc | -1.27 [-2.13, -0.49] | no (p = 0.053) |
| second | better than KNN by more than 0.5 m on DLULIB | 0.00 | no |
| second | better than KNN by more than 0.5 m on Tampere | -0.49 [-0.77, -0.22] | no |
| second | `vcm_or_coral` not worse than the rule by 0.5 m on TUJI1, UJIIndoorLoc, DLULIB and Tampere | +1.30 on Tampere | no |

Beforehand I gave the first question even odds, expected the three about no loss to pass and the fifth to
fail, and expected a gain on Tampere. About UJIIndoorLoc and DLULIB I made no firm prediction.

How much weight each row can carry:

- I had seen all results of the main comparison when I started, and I chose the direction because every method
  had failed between the phones of TUJI1. The rule was developed on the training scans of TUJI1, LIB and
  UMinho. For LIB and UMinho those come from the same sessions as the test scans, so these rows are close to
  in-sample. TUJI1 tests at new points, but in the same building with the same phones.
- UJIIndoorLoc, DLULIB and Tampere had played no part in the development. Before the first plan I had seen one
  KNN error on one floor of UJIIndoorLoc (building 0, floor 1); that floor is left out.
- The UJIIndoorLoc test hangs on the bootstrap seed. With eight other seeds the corrected p lies between 0.047
  and 0.055 and is below 0.05 twice (`campus_seeds.csv`). There one random generator runs through the data
  sets in turn. Started anew for each data set, as in the main tables, the same eight seeds pass four times
  (not in the table). Neither count is a chance of passing: the p lies on the threshold, and eight seeds only
  show that it does. These seeds were added after the scoring. The answer is the one with the seed of the
  plan.
- The DLULIB test tested nothing. The second plan took empty cells for "not heard"; the workbooks write
  -100 dBm. Every AP counted as heard, and the rule equals KNN. I noticed after the scoring.
- The rule for switching came from development on LIB, where it was seen to help.

## The data sets that are not in the main comparison

- *UJIIndoorLoc*: one task per building and floor, 12 in all. The map is the training part, the scans are the
  581 of the validation part whose phone took no part in mapping, about three months later. There are too few
  of them for a separate pool, so the pool is the test scans. 175 of the 581 come from one phone.
  `months_campus` has the scans of the two phones that did take part.
- *DLULIB*: one task per phone and floor, 30 in all, with a map of the other phones of its group.
- *Tampere*: one task per device and floor with at least 20 test scans, 5 pool scans and 100 scans of other
  devices, 46 in all. The map holds the scans of all other devices, from both parts. The pools have 5 to 48
  scans.

## Planned beforehand, deciding nothing

Both plans listed these next to the tests. Verdicts are corrected within their table and count less than the
tests above.

- `against_others.csv`, `vcm_share_only`: one share per AP, whatever its level, does as well as the whole
  rule. On all five data sets of the first plan the two are equivalent (-0.11 to +0.03 m), and on Tampere,
  without a test, they are 0.03 m apart. The curve still enters there as the value that an AP with few
  readings is pulled to. Beyond that it contributes next to nothing on these data. In five of the seven shifts
  most of the gain does not need the scans of the new phone either, see the end of the next section.
- `against_others.csv`, CORAL and OT: when people face the other way the rule is worse than CORAL, by 0.75 m
  [0.65, 0.86]. OT is 0.66 m [0.55, 0.76] ahead there, which the correction leaves inconclusive. Between the
  phones of TUJI1, on UJIIndoorLoc and on Tampere the rule is far better than both.
- `vcm_against_heq.csv`: against HEQ the rule loses 0.17 m [0.09, 0.25] on DLULIB and gains 0.60 m
  [0.33, 0.87] on Tampere. On UJIIndoorLoc it gains 0.29 m [-0.36, 0.90], too little to tell
  (`against_others.csv`).
- `one_phone_as_target.csv`: with the A12 of TUJI1 as the later phone the error falls from 6.09 to 3.65 m (4
  tasks), with the others from 3.49 to 3.18 m (16 tasks).
- `mean_errors.csv`: every method with its interval. `knn_weighted`, `vcm_weighted`, `all_pairs` and
  `rank_order` are only described, and so is `months_campus`, where the rule brings KNN from 8.12 to 6.64 m
  but is 4.92 m worse in one of the 11 tasks. On scans without a shift, with the map as its own pool, the rule
  is as good as KNN. On DLULIB the change of phone costs KNN nothing in the first place (4.05 m with and
  without it).
- `errors_by_task.csv`: the rule is more than 0.1 m worse than KNN in 2 of 96 tasks with people facing the
  other way, 2 of 9 on UMinho, 4 of 12 and 2 of 11 on UJIIndoorLoc (`phones_campus`, `months_campus`) and 9 of
  46 on Tampere.
- `switching.csv`: on the 12 tasks of Tampere that switched, `vcm_or_coral` is 4.97 m worse than the rule. On
  LIB under the change of facing, where I had found it, it is 0.53 m better over all tasks.
- `days_together.csv`: scans of one device on one day drawn together. The interval of the rule on Tampere
  widens from [-0.77, -0.22] to [-1.11, -0.07].
- UJIIndoorLoc without each of its nine phones in turn: the gain stays between 1.11 and 1.47 m (code not
  here).
- Tampere by size of the pool: with fewer than 10 scans the error falls from 6.83 to 6.22 m, with more from
  7.98 to 7.57 m (code not here).

The first plan also listed three explorations that I have not run: a probability of its own for every map
point, pools of 10, 50 and 100 scans on the test data, and the rule as input to the MLP.

## Added after the scoring, exploratory

- `phones_dlulib_minus100`: the DLULIB tasks with -100 dBm as not heard (2026-12-01). The rule is 0.18 m
  [0.10, 0.25] better than KNN, but HEQ, `reported_only` and `strongest_ap` are better than the rule,
  `strongest_ap` by 0.74 m, and so is `vcm_then_coral`, by 0.32 m.
- `leave_one_device_out.csv`: Tampere without each task in turn. One device with a pool of 9 scans gains
  8.75 m. Without it the mean gain is 0.31 m, not 0.49 m. I looked because I had seen that task. In 12 of the
  46 tasks the rule is worse than KNN.
- `older_rules.csv`: `reported_only` and `strongest_ap` against KNN. Both help on TUJI1, by 0.48 and 0.59 m,
  and both do harm on Tampere, by 1.45 and 12.08 m. Their rows in `days_together.csv` are from 2026-12-23.
- `campus_seeds.csv`: the test on UJIIndoorLoc with eight other seeds, see above.
- Does the rule gain more where the new phone hears less (code not here)? Rank correlation over the tasks
  between `g` and the difference to KNN: 0.91 on TUJI1, 0.65 and 0.90 on LIB (facing, months), 0.82 on UMinho,
  0.58 on UJIIndoorLoc, 0.33 on DLULIB with -100 dBm as not heard, and only 0.24 [0.06, 0.40] on Tampere.

### Does it need the scans of the new phone? (2026-12-26, code not here)

Often not for most of the gain. I kept the charge of step 6 and changed only where `p` comes from. The map's
own scans, whose positions are known, also tell how often an AP is reported where it should be: each scan is
held against the others of its point, or against the nearest other point if there are none. One such rate per
AP gives 80 % of the rule's gain over KNN on TUJI1, all of it over the months of LIB, 78 % on UMinho and 74 %
on UJIIndoorLoc, but 36 % when people face the other way and none on Tampere. On DLULIB it is better than the
rule. The same rate from the new phone, with the positions of its pool given away, moves the mean by only
-0.15 to +0.02 m (not run on UJIIndoorLoc, whose pool is the test scans). The rule is ahead of that one too,
by 0.25 m for facing, 0.43 m on UMinho and 0.47 m on Tampere, so knowing the phone's rate does not explain the
gap there. I have not looked for the reason.

The last column drops every AP that the new phone reports in at most 10 % of the scans that should have it and
runs KNN on the rest, after Górak and Luckner ([Sensors 2018](https://doi.org/10.3390/s18113595)). I tried
three versions and show the closest. The rule minus each, in metres:

| Shift | Map, per AP | Map, per AP and point | Dropping APs |
|---|---|---|---|
| TUJI1, phone | -0.15 [-0.21, -0.09] | -0.14 [-0.19, -0.08] | -0.73 [-0.81, -0.66] |
| LIB, facing | -0.28 [-0.33, -0.23] | -0.28 [-0.33, -0.23] | -0.39 [-0.48, -0.29] |
| LIB, months | -0.00 [-0.07, 0.07] | +0.05 [0.02, 0.09] | -0.04 [-0.11, 0.03] |
| UMinho, months | -0.42 [-0.60, -0.24] | -0.41 [-0.60, -0.24] | -0.33 [-0.57, -0.11] |
| UJIIndoorLoc, phone and months | -0.33 [-0.91, 0.26] | -0.42 [-0.92, 0.07] | -0.78 [-1.59, -0.10] |
| DLULIB, phone, -100 dBm as not heard | +0.16 [0.06, 0.25] | +0.25 [0.17, 0.34] | -0.18 [-0.25, -0.10] |
| Tampere, device | -0.61 [-0.86, -0.36] | -0.61 [-0.86, -0.35] | -0.35 [-0.59, -0.11] |

The line, set before the run: at least 0.2 m better than every version of both ideas, with an interval that
excludes zero, on three of the six data sets, where LIB needs both shifts. The rule makes it on two, UMinho
and Tampere. Against dropping alone it would be four, and also against a third version of the map's rate, by
level and AP as in steps 2 and 3, which is not in the table.

This is exploratory: I had seen these test data and the results of the rule. The intervals are about other
places, not other phones or buildings, and the 42 comparisons behind this are not corrected. On UMinho the
rule is ahead of the closest version of dropping in only 4 of 9 surveys. The rates of the map follow the idea
of Park et al. ([INFOCOM 2011](https://doi.org/10.1109/INFCOM.2011.5935166)) and are not a copy of their
method.

## Development

Development on the training scans compared step 2 alone, step 3 alone, a linear cost, other spreads, weighted
neighbours and pools of 10, 50 and 100 scans. The rule as written above was the one put down before those
runs. A combination with optimal transport was developed as well and not taken further.

## Running it again

The stored positions come from runs with 8 threads. When I repeated them with 4, KNN and the rule put every
scan on the same position. In three of the 300 tasks nine scans moved:

- CORAL in building 1, floor 1 of UJIIndoorLoc: 5 of 92 scans in `phones_campus`, 3 of them also with
  `vcm_then_coral`, and 3 of 51 in `months_campus`.
- `strongest_ap` on Tampere, HUAWEI Y360-U61 on the floor at 7.4 m: 1 of 111 scans.

For each of them the points that compete for the last place among the neighbours are equally far apart from
rounding. I have not confirmed why the two runs settle it differently. The mean error over a shift moves by at
most 0.02 m, the ends of its interval by at most 0.025 m, and no verdict changes. The tables keep the stored
values, and `radiomap-drift score missing_aps` names the rows that differ.

## Limits

- The rule assumes one new phone whose pool covers about the area of the map. UJIIndoorLoc mixes two to nine
  phones in a pool, and the pools of Tampere are small.
- Where a point has several scans and only some heard an AP, the -110 dBm in its mean pulls down the level at
  which the probability is read.
- Among the external sets, DLULIB has only 17 APs, and its phones and users cannot be told apart.
