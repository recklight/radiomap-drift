# Data

`radiomap-drift download` fetches the archives from the pages below, checks their MD5 and SHA-256
(`radiomap_drift/surveys/downloads.json`) and unpacks what the readers need into
`data/<name>/`. Nothing of it is in this repository. The licences are those of the authors; cite them
if you use their data.

| Name | Data | Record | Licence |
|---|---|---|---|
| `tuji_2023` | TUJI1 | [Zenodo 7641701](https://doi.org/10.5281/zenodo.7641701) | CC BY 4.0 |
| `uji_lib` | UJI LIB, version 2.2 | [Zenodo 3748719](https://doi.org/10.5281/zenodo.3748719) | CC BY 4.0 for the data according to its Readme, MIT according to the record |
| `uminho` | UMinho DSI, version 1.1.0 | [Zenodo 6928554](https://doi.org/10.5281/zenodo.6928554) | CC BY 4.0 for the data, MIT for its scripts |
| `ujiindoorloc` | UJIIndoorLoc | [UCI 310](https://doi.org/10.24432/C5MS59) | CC BY 4.0 |
| `dlulib` | DLULIB | [Zenodo 19434712](https://doi.org/10.5281/zenodo.19434712) | CC BY 4.0 |
| `tampere` | Tampere crowdsourced set | [Zenodo 889798](https://doi.org/10.5281/zenodo.889798) | CC BY 4.0 for the data according to its README, MIT according to the record |

The first three make up the main comparison. An AP that a scan did not hear is NaN after reading, and
-110 dBm where a method needs a number. No reading of the first three sets is that low.

## TUJI1

L. Klus et al., "TUJI1 Dataset: Multi-device dataset for indoor localization with high measurement
density," *Data in Brief* 54:110356, 2024.

One floor, 310 APs, five phones (A12, POCO, S20, S7, tabS7). The training part has 6,752 scans at 1,351
points and the test part 2,147 at 431 others, so every test scan lies between the points of the map.
Neighbouring map points are 0.42 m apart (median). A phone scanned a point about once, which leaves
next to nothing to average. The phones differ a lot in what they report: the A12 hears a median of 10
APs per training scan, the S20 33 and the other three 20 to 23.

Nine test scans of the tabS7 repeat the levels of one of its training scans at another position. I left
them in.

## UJI LIB

G. M. Mendoza-Silva, P. Richter, J. Torres-Sospedra, E. S. Lohan, J. Huerta, "Long-Term WiFi
Fingerprinting Dataset for Research on Robust Indoor Positioning," *Data* 3(1):3, 2018.

Two library floors, 620 APs, 25 monthly collections from June 2016 to July 2018. Only the Galaxy S3 and
its files `trn01` (24 points per floor, both facings, six scans each) and `tst01` to `tst03` are used,
months 2 to 25. Of the test scans a third, those of `tst01`, are at points of the map. The rest are
1.00 m from the nearest one, and the points of the map are 1.79 m apart.

The files do not say which way the phone faced. According to the data paper each floor was walked once
facing one way and once facing the other, so the first visit to a point in a file is "up" and the second
"down". The scan numbers agree with that: every coordinate comes up exactly twice per file and floor, and
in 339 of 340 cases the second walk takes the points in reverse order.

In month 25 a Galaxy A5 repeated the collections. The reader knows those files, but no task uses them.

## UMinho DSI

I. Silva, C. Pendão, A. Moreira, "Collection of a Continuous Long-Term Dataset for the Evaluation of
Wi-Fi-Fingerprinting-Based Indoor Positioning Systems," *Sensors* 22(22):8585, 2022.

One office building, 510 APs, twelve surveys between 2019-02-19 and 2021-04-23 with 20 scans per point.
The map is the survey of 2019-06-11 with 49 points, 3.60 m apart. The nine after it have 48 or 49 of the
same points. The two before it cover fewer points and are not used. Each visit is cut in two: the first
ten scans go into the map or the pool, the last ten are located. The description does not name the
device. The archive (724 MB) also holds long recordings of fixed receivers, which are not unpacked.

## UJIIndoorLoc

J. Torres-Sospedra et al., "UJIIndoorLoc: A new multi-building and multi-floor database for WLAN
fingerprint-based indoor localization problems," IPIN 2014.

Three university buildings, 520 APs, 25 phone numbers. The training part (19,937 scans) is from May and
June 2013, the validation part (1,111 scans) from September and October. Scans that heard nothing (76),
repeated scans (754) and readings of 0 dBm (137) in the training part are kept as they are.

The coordinates are in Web Mercator, whose unit is 0.766 m on the ground there. The reader converts
them, so errors come out in metres and are smaller than numbers computed from the raw file.

## DLULIB

K. Nguyen-Huu et al., "DLULIB: a multi-floor WiFi Fingerprinting dataset for indoor positioning in Dalat
University library," *Data in Brief* 69:113292, 2026.

Three library floors with 650 points 1.2 m apart, 17 APs, 15, 8 and 7 phones. Three things to know before
using it:

- An AP that was not heard is written as -100 dBm: 135,467 of 331,500 cells, against 100 cells at
  -99 dBm. There is no empty cell. The scripts in the archive expect empty cells, and I believed them
  first. The reader takes -100 as a reading unless it is told `{"unheard": [-100]}`.
- The phones of a floor fall into groups that scanned the same points and no others. A map made by
  another group would lie in another part of the floor. The reader names the group in `crew`.
- On each floor a phone belonged to one user, so phone and user cannot be told apart.

## Tampere

E. S. Lohan, J. Torres-Sospedra, H. Leppäkoski, P. Richter, Z. Peng, J. Huerta, "Wi-Fi Crowdsourced
Fingerprinting Dataset for Indoor Positioning," *Data* 2(4):32, 2017.

One university building with five floors, 992 APs, 21 devices, February to August 2017. The file names
define the parts: 697 training and 3,951 test scans (the headings in its README have them the other way
round). The 4,648 scans lie at 4,511 positions, so hardly any place was scanned twice, and the scans of a
device come from walks on a few days.
