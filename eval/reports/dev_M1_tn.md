# Evaluation — dev_M1_tn

frames 1800–3600

## Ball (2D, tol 4 px)

| split | P | R | F1 |
|---|---|---|---|
| all | 0.881 | 0.770 | 0.822 |
| near | 0.856 | 0.748 | 0.798 |
| far | 0.890 | 0.777 | 0.830 |

median localisation error 1.49 px (unlabelled frames excluded: precision = localisation precision)

## players

```
{
 "note": "gold has no player ids -> detection metrics",
 "precision": 0.9697,
 "recall": 0.9635,
 "f1": 0.9666,
 "frames": 1800
}
```

## hits

```
{
 "precision": 0.8205,
 "recall": 0.8,
 "f1": 0.8101,
 "n_pred": 39,
 "n_gt": 40
}
```

## shots

```
{
 "matched": 33,
 "hit_recall": 0.825,
 "fine_acc": 0.5758,
 "coarse_acc": 0.6364,
 "family_acc": 0.7576,
 "confusion_family": {
  "overhead": {
   "serve": 1,
   "overhead": 4,
   "backhand": 1,
   "forehand": 1
  },
  "forehand": {
   "forehand": 12,
   "serve": 1,
   "backhand": 1
  },
  "backhand": {
   "backhand": 6,
   "overhead": 1
  },
  "serve": {
   "serve": 3,
   "forehand": 1,
   "backhand": 1
  }
 },
 "confusion_coarse": {
  "overhead": {
   "serve": 1,
   "overhead": 4,
   "volley": 1,
   "forehand": 1
  },
  "forehand": {
   "forehand": 10,
   "serve": 1,
   "volley": 2,
   "backhand": 1
  },
  "backhand": {
   "backhand": 4,
   "volley": 2,
   "overhead": 1
  },
  "serve": {
   "serve": 3,
   "forehand": 1,
   "backhand": 1
  }
 }
}
```

## ball3d

```
{
 "frames_with_3d": 1392,
 "median_std_z_m": 0.30226895808734633,
 "below_floor_frac": 0.0
}
```