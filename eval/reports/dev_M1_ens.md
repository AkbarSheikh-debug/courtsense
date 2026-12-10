# Evaluation — dev_M1_ens

frames 1800–3600

## Ball (2D, tol 4 px)

| split | P | R | F1 |
|---|---|---|---|
| all | 0.802 | 0.761 | 0.781 |
| near | 0.751 | 0.662 | 0.703 |
| far | 0.819 | 0.797 | 0.808 |

median localisation error 1.4 px (unlabelled frames excluded: precision = localisation precision)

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
 "precision": 0.7838,
 "recall": 0.725,
 "f1": 0.7532,
 "n_pred": 37,
 "n_gt": 40
}
```

## shots

```
{
 "matched": 27,
 "hit_recall": 0.675,
 "fine_acc": 0.5926,
 "coarse_acc": 0.7407,
 "family_acc": 0.8148,
 "confusion_family": {
  "overhead": {
   "overhead": 5,
   "forehand": 2
  },
  "forehand": {
   "forehand": 11,
   "serve": 1
  },
  "serve": {
   "serve": 3
  },
  "backhand": {
   "backhand": 3,
   "overhead": 1,
   "serve": 1
  }
 },
 "confusion_coarse": {
  "overhead": {
   "overhead": 5,
   "forehand": 2
  },
  "forehand": {
   "forehand": 10,
   "serve": 1,
   "volley": 1
  },
  "serve": {
   "serve": 3
  },
  "backhand": {
   "volley": 1,
   "backhand": 2,
   "overhead": 1,
   "serve": 1
  }
 }
}
```

## ball3d

```
{
 "frames_with_3d": 1502,
 "median_std_z_m": 0.33813119235290123,
 "below_floor_frac": 0.0022222222222222222
}
```