# Evaluation — dev_M1

frames 1800–3600

## Ball (2D, tol 4 px)

| split | P | R | F1 |
|---|---|---|---|
| all | 0.650 | 0.580 | 0.613 |
| near | 0.571 | 0.486 | 0.525 |
| far | 0.677 | 0.613 | 0.643 |

median localisation error 1.44 px (unlabelled frames excluded: precision = localisation precision)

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
 "precision": 0.443,
 "recall": 0.875,
 "f1": 0.5882,
 "n_pred": 79,
 "n_gt": 40
}
```

## shots

```
{
 "matched": 34,
 "hit_recall": 0.85,
 "fine_acc": 0.2941,
 "coarse_acc": 0.3235,
 "confusion_coarse": {
  "overhead": {
   "serve": 3,
   "volley": 1,
   "forehand": 1
  },
  "forehand": {
   "forehand": 6,
   "volley": 6,
   "backhand": 2,
   "overhead": 1
  },
  "backhand": {
   "volley": 5,
   "backhand": 3,
   "forehand": 2
  },
  "serve": {
   "serve": 2,
   "volley": 2
  }
 }
}
```

## ball3d

```
{
 "frames_with_3d": 1406,
 "median_std_z_m": 0.2338229955745792,
 "below_floor_frac": 0.0005555555555555556
}
```