# radiomap-drift

Wi-Fi positioning compares a scan with a radio map that somebody walked months ago, with another phone,
perhaps facing the other way. Here I measure on public data how much a k-nearest-neighbour locator (KNN) loses
by that, and how much unsupervised domain adaptation wins back: CORAL, optimal transport (OT), DANN, AdaBN and
TENT. The yardstick is histogram equalization of each scan (HEQ), which is old and needs no new scans.

The short answer: no method gains half a metre under all four shifts I tested. Four of them gain 1.1 to 2.2 m
when people face the other way and on one of the two maps that aged, CORAL and OT there mostly in the last
three of nine surveys. Between phones none does.

Fu-Kai Chuang, Independent Researcher, Taiwan

## Main comparison

171 tasks in four shifts. In each, a method gets the map and unlabelled scans from the new situation, and then
locates other scans from there. Mean error in metres; "cost" is what the shift adds to KNN, with a 95 %
interval.

| Shift | Tasks | KNN, no shift | Cost | KNN | HEQ+KNN | CORAL | OT | MLP | AdaBN | TENT | DANN |
|---|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| another phone (TUJI1) | 20 | 2.93 | +1.09 [1.01, 1.16] | 4.01 | 4.35 | 4.32 | 4.76 | 5.72 | 5.36 | 5.43 | 5.78 |
| facing the other way (LIB) | 96 | 2.16 | +1.87 [1.79, 1.95] | 4.03 | 3.94 | 2.84 | 2.93 | 4.32 | 3.19 | 3.07 | 3.80 |
| 1 to 23 months (LIB) | 46 | 2.66 | +0.77 [0.63, 0.91] | 3.43 | 2.91 | 3.07 | 3.00 | 3.32 | 3.02 | 2.99 | 3.07 |
| 3 weeks to 22 months (UMinho) | 9 | 2.00 | +2.78 [1.94, 3.66] | 4.77 | 3.91 | 2.90 | 2.55 | 5.57 | 4.39 | 4.49 | 21.13 |

Against HEQ on the same locator (KNN for CORAL and OT, the MLP for the rest). Better and worse mean by more
than 0.5 m, equivalent means within 0.5 m, after Holm's correction:

| Shift | CORAL | OT | AdaBN | TENT | DANN |
|---|---|---|---|---|---|
| TUJI1, phone | -0.02 equivalent | +0.41 inconclusive | -0.41 inconclusive | -0.34 equivalent | +0.01 equivalent |
| LIB, facing | -1.11 better | -1.01 better | -0.73 better | -0.85 better | -0.12 equivalent |
| LIB, months | +0.15 equivalent | +0.08 equivalent | -0.25 equivalent | -0.27 equivalent | -0.19 equivalent |
| UMinho, months | -1.01 inconclusive | -1.36 better | -2.55 better | -2.45 better | +14.20 worse |

What these tables do not show at a glance:

- Equivalent to HEQ is no praise on TUJI1. HEQ, CORAL and OT all make KNN worse there, by 0.34, 0.31 and
  0.75 m. Much of the cost is one phone: with the Galaxy A12 as the later phone KNN is at 6.09 m, in the other
  16 pairs at 3.49 m.
- On UMinho HEQ makes the MLP 1.37 m worse, which is more than half of the lead of AdaBN and TENT.
- DANN breaks down on UMinho. Without its adversarial part the error is 4.78 m.
- CORAL and OT help on UMinho where KNN had broken down: by 5.11 and 5.66 m in the three surveys after 2019,
  by 0.26 and 0.50 m in the six of 2019. AdaBN and TENT gain 0.87 and 0.79 m in 2019 too.
- The half metre is my judgement. With 0.1 or 0.2 m AdaBN and TENT would pass under all four shifts, from
  0.3 m on nothing does.
- Even tuned on the test labels, OT, DANN and TENT stay below the margin on TUJI1 and over the months of LIB.
- Four of the 20 verdicts turn inconclusive if the bootstrap draws squares of 3 m in place of single places
  (TENT on TUJI1, AdaBN and TENT over the months of LIB, AdaBN with facing), five with 5 m.
- The gains of CORAL, OT and AdaBN on LIB (facing) survive a pool that misses half of the places, as long as
  it is spread over the building. On UMinho that holds for AdaBN, for CORAL and OT only in the last three
  surveys. A pool from one side made the scans on that very side worse.

I fixed the questions, methods and margins before running any adaptation, but only on my own computer
([docs/protocol.md](docs/protocol.md)). In the list, the comparisons with HEQ and the plain locators over a
whole shift are from the plan, the rest is exploratory. The plan asks for a gain under all four shifts
together; the 1.1 to 2.2 m under single shifts are measured but not tested.

## Phones that do not report every AP

On the training scans of TUJI1 another phone's levels do KNN little harm; the APs it does not report do, each
charged with the full difference to -110 dBm (exploratory). Visibility-calibrated matching (VCM) learns from
unlabelled scans how often the phone reports an AP of a given level and charges less for one it often misses.

| Shift | Tasks | KNN | VCM | Difference | Planned question | HEQ+KNN | CORAL | OT |
|---|--:|--:|--:|---|---|--:|--:|--:|
| TUJI1, phone | 20 | 4.01 | 3.28 | -0.73 [-0.81, -0.66] | gain over 0.5 m: yes | 4.35 | 4.32 | 4.76 |
| LIB, facing | 96 | 4.03 | 3.59 | -0.44 [-0.54, -0.33] | no loss: yes | 3.94 | 2.84 | 2.93 |
| LIB, months | 46 | 3.43 | 2.83 | -0.60 [-0.74, -0.46] | no loss: yes | 2.91 | 3.07 | 3.00 |
| UMinho, months | 9 | 4.77 | 2.84 | -1.93 [-2.67, -1.24] | no loss: yes | 3.91 | 2.90 | 2.55 |
| UJIIndoorLoc, phone and months | 12 | 9.98 | 8.71 | -1.27 [-2.13, -0.49] | gain over 0.5 m: no | 9.00 | 13.02 | 16.70 |
| DLULIB, phone | 30 | 4.05 | 4.05 | 0.00 | gain over 0.5 m: no | 3.88 | 4.23 | 4.32 |
| Tampere, device | 46 | 7.53 | 7.04 | -0.49 [-0.77, -0.22] | gain over 0.5 m: no | 7.64 | 13.07 | 16.73 |

I developed VCM on training scans of the first four rows. Those of LIB and UMinho come from the same sessions
as the test scans, so these three rows are close to in-sample. None of the three outside tests confirmed it:
UJIIndoorLoc passes or fails with the bootstrap seed, DLULIB tested nothing because I had misread how the file
marks an unheard AP, and on Tampere the gain is 0.31 m without the one task it helps most. The curve over the
levels adds next to nothing: one share per AP is equivalent on five data sets (-0.11 to +0.03 m). The scans of
the new phone often add little: a rate per AP from the map's own scans gives 74 to 100 % of the gain on TUJI1,
LIB (months), UMinho and UJIIndoorLoc, 36 % for facing and none on Tampere, and on DLULIB, read correctly, it
beats VCM (exploratory). For facing, CORAL is 0.75 m better than VCM. Leaving out the missing APs comes within
0.25 m of VCM on TUJI1 but makes KNN 1.45 m worse on Tampere. [More](docs/visibility-matching.md).

## Your own scans

```bash
git clone https://github.com/recklight/radiomap-drift.git
cd radiomap-drift
pip install -e .                       # ".[networks]" for `compare --networks` (MLP, AdaBN, TENT)
python examples/made_up_shift.py       # the report on made-up scans
radiomap-drift compare map.csv later.csv --pool unlabelled.csv --no-shift more_of_the_map.csv
```

A CSV has one scan per row, `x` and `y` in metres and one column per AP in dBm, empty if not heard. Name a
number written there with `--unheard`; other values above 0 or below -110 dBm are refused. `--help` lists the
rest. Scans from fewer than 10 places get errors but no verdict.

## Running it again

```bash
radiomap-drift download                # about 740 MB, see docs/data.md
radiomap-drift run adaptation          # needs PyTorch; about 27 minutes with 4 threads
radiomap-drift score adaptation        # writes rescored/ and compares it with outcomes/
```

`stress` (exploratory, 36 min) needs the runs of `adaptation`, `missing_aps` (VCM, 13 min) only the data. The
networks repeat the stored numbers only with the setup in the [protocol](docs/protocol.md).

## Limits

Each kind of change comes from one or two buildings, and all phones of the main comparison from one. The
intervals are about other places in the same building, not about other buildings or phones. In LIB two thirds
of the test scans lie 1 m from the nearest map point, the others on one.

## Licence and sources

Code: MIT. Tables and texts: CC BY 4.0. The data belong to their authors ([list](docs/data.md)). The
[protocol](docs/protocol.md) names the papers behind the methods. Please cite [CITATION.cff](CITATION.cff).
