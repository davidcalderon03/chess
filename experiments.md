This file is kept intentionally to show the results after some variations on the original approach.

## Default
```
 python train.py --data data_five --tasks all --features board+skill+time --epochs 10 \
    --save checkpoints/Nov25.pt --no-show --skip-test && rm checkpoints/Nov25.pt.history.json&& rm checkpoints/Nov25.pt
Device: cuda | Parameters: 2,326,601 | Inputs: board+skill+time
Positions: train 90,021, validation 5,005 | 176 batches/epoch
Epoch   Train total   Val total   Train CCE   Val CCE   Val acc   Time
  1/10       1.3635      1.3450      0.8326    0.8128    52.1%    4.1s  best
  2/10       1.3255      1.3190      0.8075    0.7936    57.0%    3.7s  best
  3/10       1.3085      1.3099      0.7957    0.7902    56.7%    3.8s  best
  4/10       1.2917      1.3017      0.7839    0.7856    57.0%    3.7s  best
  5/10       1.2737      1.2842      0.7705    0.7724    58.7%    3.7s  best
  6/10       1.2566      1.2769      0.7578    0.7676    58.5%    3.8s  best
  7/10       1.2356      1.3439      0.7419    0.8262    56.1%    3.7s
  8/10       1.2063      1.2831      0.7179    0.7794    59.0%    3.7s
  9/10       1.1584      1.2994      0.6762    0.7957    59.5%    3.7s
 10/10       1.1107      1.3216      0.6328    0.8172    58.6%    3.7s
Finished 10 epochs, 1,760 batches. Best: epoch 6 (validation outcome CCE 0.7676).
Checkpoint: checkpoints/Nov25.pt
History: checkpoints/Nov25.pt.history.json
Curves: loss_curve.png
```

## Default + Data Augmentation (with --augment flag)
```
 python train.py --data data_five --tasks all --features board+skill+time --epochs 10 \
    --save checkpoints/Nov25.pt --no-show --skip-test --augment && rm checkpoints/Nov25.pt.history.json&& rm checkpoints/Nov25.pt
Device: cuda | Parameters: 2,326,601 | Inputs: board+skill+time
Positions: train 90,021, validation 5,005 | 176 batches/epoch
Epoch   Train total   Val total   Train CCE   Val CCE   Val acc   Time
  1/10       1.3634      1.3455      0.8321    0.8067    53.1%    4.2s  best
  2/10       1.3262      1.3215      0.8083    0.7992    56.4%    3.7s  best
  3/10       1.3098      1.3065      0.7968    0.7819    57.9%    3.8s  best
  4/10       1.2943      1.3104      0.7856    0.7885    56.3%    3.8s
  5/10       1.2827      1.3220      0.7785    0.7946    56.5%    3.7s
  6/10       1.2673      1.2677      0.7686    0.7616    60.0%    3.8s  best
  7/10       1.2558      1.2627      0.7612    0.7594    58.8%    3.7s  best
  8/10       1.2424      1.2540      0.7526    0.7542    59.7%    3.8s  best
  9/10       1.2293      1.2478      0.7432    0.7516    60.0%    3.7s  best
 10/10       1.2199      1.2443      0.7364    0.7497    60.6%    3.8s  best
Finished 10 epochs, 1,760 batches. Best: epoch 10 (validation outcome CCE 0.7497).
Checkpoint: checkpoints/Nov25.pt
History: checkpoints/Nov25.pt.history.json
Curves: loss_curve.png
```

## Default + Data Augmentation + 3rd layer
```
 python train.py --data data_five --tasks all --features board+skill+time --epochs 10 \
    --save checkpoints/Nov25.pt --no-show --skip-test --augment && rm checkpoints/Nov25.pt.history.json&& rm checkpoints/Nov25.pt
Device: cuda | Parameters: 3,212,873 | Inputs: board+skill+time
Positions: train 90,021, validation 5,005 | 176 batches/epoch
Epoch   Train total   Val total   Train CCE   Val CCE   Val acc   Time
  1/10       1.3585      1.3367      0.8294    0.8040    53.2%    5.5s  best
  2/10       1.3278      1.3302      0.8095    0.8045    55.6%    5.0s
  3/10       1.3109      1.3105      0.7977    0.7885    54.0%    5.1s  best
  4/10       1.2951      1.2858      0.7865    0.7711    59.2%    5.1s  best
  5/10       1.2823      1.2982      0.7783    0.7826    55.7%    5.1s
  6/10       1.2664      1.2628      0.7682    0.7559    60.7%    5.2s  best
  7/10       1.2560      1.2531      0.7618    0.7518    61.3%    5.1s  best
  8/10       1.2420      1.2458      0.7525    0.7488    60.8%    5.1s  best
  9/10       1.2295      1.2415      0.7440    0.7479    60.8%    5.1s  best
 10/10       1.2222      1.2374      0.7389    0.7451    61.9%    5.1s  best
Finished 10 epochs, 1,760 batches. Best: epoch 10 (validation outcome CCE 0.7451).
Checkpoint: checkpoints/Nov25.pt
History: checkpoints/Nov25.pt.history.json
Curves: loss_curve.png
```


## Default + Data Augmentation + 3rd layer + Changing the Adam Weight Decay
Same results as above

## Default + Data Augmentation + 3rd layer + SGD Instead of Adam
Same results as above


## bot_baselines.py with the above model

```
python bot_baselines.py --data data_five --checkpoint checkpoints/Nov29.pt --out reports/baselines_material
fit on 90,021 train positions, scored on 4,923 test positions
Stockfish value available for 100.0% of test positions
running checkpoints/Nov29.pt on the test positions ...

                                       Outcome CCE             Mistake BCE  Remaining-length Huber     Thinking-time Huber         Termination CCE  Weighted total
valid labels                                 4,923                   4,870                   4,923                   4,922                   4,923
No information                              0.8480                  0.4447                  0.4329                  0.4209                  1.0013          1.3839
Elo only                                    0.8351                  0.4444                  0.4314                  0.4163                  0.9950          1.3687
Material only                               0.7935                  0.4298                  0.4188                  0.4173                  0.9980          1.3172
Hand-built features                         0.7642                  0.4296                  0.4024                  0.3772                  0.9256          1.2664
Stockfish (calibrated)                      0.7811                  0.4189                     ---                     ---                     ---             ---
Stockfish + hand-built                      0.7320                  0.4108                  0.4019                  0.3726                  0.9254          1.2236
Model                                       0.7698                  0.4089                  0.3790                  0.3531                  0.9352          1.2508
(weights {'outcome': 1.0, 'mistake': 0.5, 'moves': 0.25, 'time': 0.25, 'termination': 0.1}; lower is better; '---' = baseline does not cover that task)

Equal material: 2,153 positions (44%)
                            Outcome CCE  Accuracy             Mistake BCE  Remaining-length Huber     Thinking-time Huber         Termination CCE
No information                   0.8408     51.1%                  0.5622                  0.4188                  0.4170                  0.9735
Elo only                         0.8330     50.4%                  0.5601                  0.4156                  0.4131                  0.9650
Material only                    0.8231     50.5%                  0.5484                  0.3938                  0.4269                  0.9726
Hand-built features              0.8062     53.8%                  0.5464                  0.3793                  0.3778                  0.9390
Stockfish (calibrated)           0.8239     55.1%                  0.5619                     ---                     ---                     ---
Stockfish + hand-built           0.7872     55.7%                  0.5463                  0.3790                  0.3752                  0.9389
Model                            0.8085     52.9%                  0.5324                  0.3553                  0.3498                  0.9425

Up 1-2 pawns: 1,611 positions (33%)
                            Outcome CCE  Accuracy             Mistake BCE  Remaining-length Huber     Thinking-time Huber         Termination CCE
No information                   0.860## Default + Data Augmentation (with --augment flag)
2     48.0%                  0.4408                  0.4233                  0.4186                  1.0244
Elo only                         0.8476     50.1%                  0.4411                  0.4237                  0.4117                  1.0166
Material only                    0.8154     57.4%                  0.4474                  0.4304                  0.4099                  1.0176
Hand-built features              0.7738     61.4%                  0.4481                  0.4154                  0.3756                  0.9142
Stockfish (calibrated)           0.8005     64.5%                  0.4014                     ---                     ---                     ---
Stockfish + hand-built           0.7329     66.5%                  0.4094                  0.4145                  0.3718                  0.9142
Model                            0.7950     57.4%                  0.4288                  0.3915                  0.3537                  0.9356

Up 3+ (a piece or more): 1,159 positions (24%)
                            Outcome CCE  Accuracy             Mistake BCE  Remaining-length Huber     Thinking-time Huber         Termination CCE
No information                   0.8444     50.0%                  0.2353                  0.4726                  0.4315                  1.0210
Elo only                         0.8217     55.6%                  0.2373                  0.4712                  0.4287                  1.0208
Material only                    0.7082     70.5%                  0.1886                  0.4489                  0.4099                  1.0178
Hand-built features              0.6727     70.8%                  0.1904                  0.4273                  0.3784                  0.9166
Stockfish (calibrated)           0.6746     73.3%                  0.1817                     ---                     ---                     ---
Stockfish + hand-built           0.6284     73.6%                  0.1649                  0.4270                  0.3691                  0.9161
Model                            0.6631     71.0%                  0.1555                  0.4057                  0.3588                  0.9210

saved reports/baselines_material/metrics.json, reports/baselines_material/metrics.csv, reports/baselines_material/table.tex
saved reports/baselines_material/groups.csv, reports/baselines_material/groups_table.tex
```


## 1M dataset (1 month) + Data Augmentation (with --augment flag)
```
python train.py --data data_five_large --tasks all --features board+skill+time --epochs 10 \
    --save checkpoints/Dec02.pt --no-show --skip-test --augment
Device: cuda | Parameters: 3,212,873 | Inputs: board+skill+time
Positions: train 1,798,346, validation 99,687 | 3,513 batches/epoch
Epoch   Train total   Val total   Train CCE   Val CCE   Val acc   Time
  1/10       1.2922      1.2734      0.7895    0.7754    58.5%  120.5s  best
  2/10       1.2411      1.2204      0.7604    0.7489    61.0%  117.5s  best
  3/10       1.2170      1.3430      0.7453    0.8095    57.1%  120.0s
  4/10       1.2013      1.1879      0.7346    0.7276    62.7%  115.9s  best
  5/10       1.1896      1.1876      0.7270    0.7287    62.2%  116.0s
  6/10       1.1803      1.1748      0.7213    0.7189    63.5%  119.2s  best
  7/10       1.1722      1.1676      0.7164    0.7162    63.6%  121.9s  best
  8/10       1.1641      1.1612      0.7116    0.7131    64.2%  120.9s  best
  9/10       1.1573      1.1574      0.7075    0.7110    64.3%  114.3s  best
 10/10       1.1536      1.1556      0.7053    0.7102    64.4%  114.1s  best
Finished 10 epochs, 35,130 batches. Best: epoch 10 (validation outcome CCE 0.7102).
Checkpoint: checkpoints/Dec02.pt
History: checkpoints/Dec02.pt.history.json
Curves: loss_curve.png
```

## 2M dataset (4 months, 500k per month) + Data Augmentation (with --augment flag)
```
❯ python train.py --data data_five_large_2 --tasks all --features board+skill+time --epochs 10 \
    --save checkpoints/Dec03.pt --no-show --skip-test --augment
Device: cuda | Parameters: 3,212,873 | Inputs: board+skill+time
Positions: train 3,597,812, validation 200,118 | 7,027 batches/epoch
Epoch   Train total   Val total   Train CCE   Val CCE   Val acc   Time
  1/10       1.2709      1.2364      0.7756    0.7566    59.9%  201.6s  best
  2/10       1.2170      1.2026      0.7441    0.7353    61.6%  200.9s  best
  3/10       1.1958      1.1847      0.7297    0.7237    62.8%  200.8s  best
  4/10       1.1826      1.1714      0.7212    0.7164    63.6%  201.1s  best
  5/10       1.1731      1.1903      0.7157    0.7196    63.5%  201.1s
  6/10       1.1649      1.1606      0.7112    0.7097    64.2%  201.1s  best
  7/10       1.1572      1.1563      0.7069    0.7079    64.4%  201.2s  best
  8/10       1.1500      1.1497      0.7029    0.7044    64.7%  201.1s  best
  9/10       1.1442      1.1449      0.6996    0.7024    64.8%  201.1s  best
 10/10       1.1410      1.1440      0.6978    0.7020    64.9%  201.2s  best
Finished 10 epochs, 70,270 batches. Best: epoch 10 (validation outcome CCE 0.7020).
Checkpoint: checkpoints/Dec03.pt
History: checkpoints/Dec03.pt.history.json
Curves: loss_curve.png
```