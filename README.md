# Chess outcome prediction from Lichess games

Predict the result of a chess game (white win / draw / black win) from a board position, using the [Lichess open database](https://database.lichess.org/).

Files:

- `extract.py` streams a `.pgn.zst` file into sharded numpy arrays
- `dataset.py` is the PyTorch `Dataset` that reads those shards
- `train.py` trains and tests a small ResNet on a chosen feature set
- `ablate.py` runs feature ablations (board, + skill, + time, + history) and compares them
- `multitask_data.py`, `multitask_model.py`, and `multitask_training.py` provide five-task labels, heads/loss, and training
- `evaluate.py` reports the five held-out losses and their weighted total
- `model_io.py` restores checkpoints and the matching board/context encoding
- `scoring.py` and `score_position.py` calculate engine–human difficulty gaps for individual positions
- `bot_baselines.py` compares the five-task model with no-information, Elo, hand-built-feature, Stockfish and (optionally) Maia-2 baselines
- `requirements.txt` lists the Python dependencies; `tests/` contains optional unit tests
- `training_config.py` validates reusable JSON training settings in `configs/`

## 1. Setup

```bash
conda create -n chess python=3.12 -y
conda activate chess
python -m pip install -r requirements.txt
```

## 2. Get the data

Lichess publishes one file per month. Start with an old month (small and quick); recent months are tens of GB. Check the site for available months.

```bash
mkdir -p data/source
curl -L -C - -o data/source/lichess_db_standard_rated_2026-08.pgn.zst \
  https://database.lichess.org/standard/lichess_db_standard_rated_2026-08.pgn.zst
```

Do not decompress it. `extract.py` reads the `.zst` directly. Put every month you download in `data/source/`.

## 3. Extract the dataset

```bash
python extract.py --out data --max-games 200000                     # all files in data/source/
python extract.py data/source/lichess_db_standard_rated_2026-08.pgn.zst --out data --max-games 200000   # one file
```

With no file given, `extract.py` reads every `.pgn.zst` in `data/source/` in name order (oldest month first), and moves on to the next file until it has kept `--max-games` games. To use more data, download more months into `data/source/` and raise `--max-games`. You can also pass any other folder. This works the same with `--tasks all`.

By default the first file supplies as many games as it can, so a big `--max-games` may come entirely from one month. Add `--equal-per-file` to take the same number of games from each file instead (`--max-games` divided by the number of files). If a file runs out before its share, the next file makes up the difference. The end of the run prints how many games came from each file; with `--tasks all` this is also saved in `manifest.json`.

This writes `data/train/`, `data/val/`, and `data/test/` shards. Splits are assigned per game, so positions from one game never appear in two splits.

Each sample stores the position, both ratings, both clocks (from the `[%clk]` comments), the time control, and the previous `--history` positions. Games without clock comments are skipped, so every feature set trains and tests on exactly the same positions. Shards made by older versions of `extract.py` lack these fields: re-run it before using `time` or `history`.

Useful options:

| Arg | Default | Meaning |
|---|---|---|
| `--max-games` | 1,000,000 | Stop after keeping this many games |
| `--positions-per-game` | 4 | Random positions sampled per game |
| `--min-ply` | 8 | Skip the first N half-moves |
| `--min-elo` | 1200 | Both players must be at least this rating |
| `--min-tc` | 180 | Minimum base + 40 x increment (seconds); drops bullet |
| `--history` | 8 | Previous positions stored per sample (for the `history` feature) |

A game is discarded if either player is rated below 1200 (`--min-elo`), if it is bullet (base time + 40 × increment under 180 seconds, `--min-tc`), if it was abandoned or has no normal result, if it has no clock times, or if it is too short to sample from. With `--tasks all`, games played by bots are discarded too.

Sanity check:

```bash
python dataset.py
```

## 4. Train and test

```bash
python train.py --data data --epochs 5
python train.py --data data --epochs 5 --features board+skill
python train.py --data data --epochs 5 --features board+skill+time+history
```

`--features` chooses the model inputs, joined with `+`:

| Feature | Input |
|---|---|
| `board` | Always on. 18 planes: pieces, side to move, castling rights, en-passant file |
| `skill` | Both players' Elo, fed to the head |
| `time` | Both clocks (fraction of base time and log seconds) plus base time and increment, fed to the head |
| `history` | Piece planes for the previous `--history` positions (default 8), as extra input planes |

`--use-elo` still works and is the same as adding `skill`. Use `--seed` for repeatable runs.

The best checkpoint (by validation loss) is saved to `model.pt`. At the end the script reports test accuracy next to two baselines: always predicting the most common class, and predicting that the higher-rated player wins. The model should beat the Elo baseline to be learning something from the board.

Finally it plots the loss curves (per-step and smoothed train loss, plus per-epoch train and val loss), saves the figure to `loss_curve.png` (change with `--plot`), and opens it in a window if a display is available.

Output flags:

- `--save PATH` (default `model.pt`): where the best checkpoint is written; `evaluate.py` and `score_position.py` read it. Use a new path for each run, or it is overwritten.
- `--plot PATH` (default `loss_curve.png`): where the loss-curve image is saved. It is always saved.
- `--no-show`: don't open the plot in a window. Use it with `nohup`, over SSH, or in scripts, so the run doesn't wait for the window to close.

### Reproducible experiment settings

The latest default backbone has **3 convolutions per residual block**: with 6 blocks it has 20 convolution layers, or 22 convolution/linear layers along one prediction path. The five-task model with `board+skill+time` has **3,212,873 parameters**. The historical milestone/reference-results model used **2 convolutions per block**, giving 14 convolution layers, 16 learned layers per path and **2,326,601 parameters**. Set `--convs-per-block 2` for that architecture; matching its data, labels and original training arguments is still necessary to reproduce its results.

Use JSON when comparing several settings, and CLI options for individual overrides:

```bash
python train.py --config configs/milestone_2conv.json --print-config
python train.py --config configs/latest_3conv.json --batch-size 256 \
  --save checkpoints/latest_batch256.pt --plot reports/latest_batch256.png
python train.py --config configs/latest_3conv_augmented.json --no-augment \
  --save checkpoints/latest_without_augmentation.pt
```

Settings resolve as **built-in defaults < JSON file < explicit CLI options**. `--print-config` prints the complete resolved settings without loading data or using a GPU. JSON keys use underscores (`batch_size`, `convs_per_block`); values use ordinary JSON types, including `true`/`false` for switches. Unknown keys, duplicate keys, wrong types, nonfinite numbers and invalid dimensions fail before training. All paths, including paths inside JSON, are relative to the current working directory, just like CLI paths.

| Setting | Current default | CLI / JSON key |
|---|---:|---|
| Residual blocks | 6 | `--blocks` / `blocks` |
| Convolutions per block | 3; choose 2 for milestone | `--convs-per-block` / `convs_per_block` |
| Trunk channels | 128 | `--channels` / `channels` |
| Stem/residual kernel | 3; positive odd sizes | `--kernel-size` / `kernel_size` |
| Dropout | 0.2 | `--dropout` / `dropout` |
| Peak OneCycle learning rate | 0.002 | `--lr` / `lr` |
| Optimizer | `adamw`; also `sgd` | `--optimizer` / `optimizer` |
| Weight decay | 0.0001 | `--weight-decay` / `weight_decay` |
| SGD momentum | 0.9, constant; unused by AdamW | `--momentum` / `momentum` |
| Batch size / epochs | 512 / 5 | `--batch-size`, `--epochs` / `batch_size`, `epochs` |
| Five-task loss weights | `[1, .5, .25, .25, .1]` | `--task-weights` / `task_weights` |
| Huber delta | 1 | `--huber-delta` / `huber_delta` |
| Colour/rank augmentation | false; five-task training only | `--augment`, `--no-augment` / `augment` |

AdamW keeps the existing OneCycleLR schedule, including its beta-1 cycle. SGD uses the same learning-rate schedule with the configured constant momentum. The squeeze width (32), shared dense width (256), stride (1), BatchNorm and existing residual activation placement stay fixed. Both supported block variants retain the latest code's forward equations; the three-convolution block has no extra ReLU between its second and third convolutions.

`configs/milestone_2conv.json`, `configs/latest_3conv.json` and `configs/latest_3conv_augmented.json` provide separate output paths. The historical example selects by outcome loss; the newer examples select by total loss, so align `select_by` before comparing them. All examples reserve test evaluation with `skip_test=true`. Use `--no-skip-test` to override that value, and `--show` to override `no_show=true`. Every checkpoint saves the resolved arguments, the config's absolute path and its SHA-256; five-task histories save the same resolved arguments. Metadata-free legacy two-convolution checkpoints are restored by inspecting their weight tensors.

## 5. Ablations

`ablate.py` trains the same network on the same positions with different feature sets. It measures how much each factor adds to outcome prediction, extending Anderson, Kleinberg and Mullainathan (KDD 2016) from hand-built features on endgames to learned features on whole games.

```bash
python ablate.py --data data --epochs 5 --seeds 0 1 2
python ablate.py --data data --configs board board+time board+skill board+skill+time+history
```

The default configs are cumulative: `board`, `board+skill`, `board+skill+time`, `board+skill+time+history`. Any other `train.py` option (`--epochs`, `--lr`, `--channels`, ...) is passed through.

JSON files pass through too: `python ablate.py --config configs/latest_3conv.json --no-skip-test --out ablations/latest --seeds 0 1 2`. Ablation-controlled feature sets, seeds and output paths override the corresponding JSON defaults. The existing ablation summary requires test metrics, hence the explicit `--no-skip-test` override; use separate `train.py --skip-test` runs when selecting hyperparameters from validation and reserving test evaluation. Use a fresh `--out` when changing training settings; resumption identifies completed rows by feature set and seed.

Outputs in `--out` (default `ablations/`):

- `results.csv`: one row per (config, seed) with test loss, accuracy, per-class recall and the val curve. Runs already listed are skipped, so an interrupted ablation resumes where it stopped. Delete the file (or use a new `--out`) after changing hyperparameters.
- `summary.csv`: mean and std over seeds, with the change in test loss against `board` and against the previous config.
- `ablation.png`: test loss per config, and val loss curves.
- A checkpoint and loss curve per run.

Compare configs by test cross-entropy, not accuracy. A feature that mostly sharpens the model's confidence can lower the loss a lot while barely moving accuracy. Use at least 3 seeds before reading much into small differences. Cumulative order also matters: what `time` adds after `skill` can differ from what it adds alone, so add configs like `board+time` to check.

## 6. Five-task training and evaluation

The commands above still train outcome-only models by default. To train all five tasks, replay your source `.pgn.zst` into a **new** directory: existing outcome-only shards do not contain the other labels. Five-task extraction also requires a Stockfish executable with native `UCI_ShowWDL` support; substitute your archive and engine paths below.

Install Stockfish separately from the Python dependencies. On macOS with [Homebrew](https://brew.sh/):

```bash
brew install stockfish
command -v stockfish
```

Use the path printed by the second command for `--engine`, or use `--engine stockfish` when it is on your PATH. See the [Homebrew package](https://formulae.brew.sh/formula/stockfish). Without Homebrew, or on Windows/Linux, download and extract the executable for your platform from the [official Stockfish downloads](https://stockfishchess.org/download/), then pass its full path to `--engine`.

```bash
python extract.py --tasks all \
  --out data_five --max-games 1000 --positions-per-game 2 \
  --engine /path/to/stockfish --engine-nodes 100000
python train.py --data data_five --tasks all --features board+skill+time \
  --epochs 5 --batch-size 128 --channels 64 --blocks 3 --workers 0 \
  --save checkpoints/five_seed0.pt --plot reports/five_training.png \
  --no-show --skip-test
python evaluate.py --checkpoint checkpoints/five_seed0.pt --data data_five \
  --split test --out reports/five_test
open reports/five_test/report.html      # macOS; on Linux use xdg-open
```

Five-task extraction runs Stockfish on every sampled position to label mistakes, so it is slow. With one Stockfish process it does about 11 positions per second at `--engine-nodes 100000` (1,000,000 games × 2 positions took about 2 days). Add `--engine-workers N` to run N Stockfish processes in parallel, one per CPU core (e.g. 11 on a 12-core machine). The output is identical to a single-process run, just several times faster. It is all-or-nothing: interrupting it (including Ctrl+C) deletes every shard it has written, and there is no option to resume. Run long extractions detached, e.g. `nohup python extract.py ... > extract_five.log 2>&1 &`.

The tasks are final outcome, next-move mistake, remaining plies, next-move seconds, and ending category. The objective is outcome categorical cross-entropy (CCE) + 0.50 × mistake binary cross-entropy (BCE) + 0.25 × length Huber + 0.25 × time Huber + 0.10 × ending CCE. Regression targets use training-only standardized `log1p` transforms; unavailable labels are masked. Ending categories are **checkmate / time forfeit / other normal ending**; PGN `Normal` does not reliably identify resignation.

`--skip-test` reserves test games for `evaluate.py`. The best five-task checkpoint is selected by validation outcome CCE by default, and stores all five heads plus normalization, loss settings, dataset identity, and training history. Use a new checkpoint path for each five-task run.

Training prints one compact row per epoch; full task losses and counts are saved in `<checkpoint>.history.json`. Add `--quiet` to suppress progress output. `--no-show` saves the curves without opening a plot window. A 1,000-game pilot has only about 2,000 positions, so training can finish in seconds on a GPU.

The evaluator uses the same five losses as training: outcome CCE, mistake BCE, remaining-length Huber, thinking-time Huber, and termination CCE. It averages each loss over valid held-out labels and reports their weighted total. Regression normalization and loss settings come from the checkpoint. Results are saved as `metrics.json`, `metrics.csv`, and a simple `report.html` table. Add `--quiet` to suppress terminal output.

Existing outcome-only checkpoints can also be evaluated:

```bash
python evaluate.py --checkpoint model.pt --data data --out reports/outcome
```

Use `score_position.py --help` for individual-position human/engine comparisons. Difficulty is a derived engine–human probability gap; prediction metrics compare the model with observed human labels.

The longer step-by-step explanation is in [docs/TRAINING_AND_EVALUATION.md](docs/TRAINING_AND_EVALUATION.md).

Optional unit tests check label alignment, masks, loss formulas, and checkpoint compatibility. Training and evaluation do not run these tests:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

## 7. Baselines

A model that ignores the position and always predicts the training-set averages is a weak comparison: almost anything beats it. `bot_baselines.py` fits stronger baselines on the train split and scores them on the test split with the same five losses as `evaluate.py`, so they can sit in one table with the model:

```bash
python bot_baselines.py --data data_five --model-metrics reports/five_test/metrics.json \
  --out reports/baselines
```

| Row | Inputs | Tasks |
|---|---|---|
| No information | Intercept only: class frequencies or mean target | All |
| Elo only | Both players' ratings | All |
| Hand-built features | Ratings, clocks, time control, move number, material, side to move | All |
| Stockfish, calibrated | Stockfish's expected score for the position | Outcome, mistake |
| Stockfish + hand-built | Stockfish's expected score plus the hand-built features | All |
| Maia-2, calibrated (optional) | Maia-2's value and move-policy confidence at the players' ratings | Outcome, mistake |
| Our model | Read from `--model-metrics` | All |

Classification tasks use (multinomial) logistic regression and the regression tasks a linear model on the same standardized `log1p` target as training. "Calibrated" means a logistic regression maps the bot's raw output to the task's labels; without it, Stockfish's engine-play probabilities are far too confident for human games, which would make it look worse than it is. The Stockfish values come from the five-task shards (`extract.py --tasks all` stores them for the mistake labels), so no engine runs are needed and the script takes seconds.

It writes `metrics.json`, `metrics.csv`, and `table.tex` (a LaTeX `tabular` with the best value per column in bold) to `--out`.

Maia-2 (`--maia2 rapid` or `--maia2 blitz`) needs the `maia2` package. It pins `torch<2.9`, so install it without letting pip change your torch:

```bash
pip install --no-deps maia2 && pip install einops gdown pandas pyyaml pyzstd tqdm
python bot_baselines.py --data data_five --model-metrics reports/five_test/metrics.json --maia2 rapid
```

Its weights download from Google Drive on first use, into `maia2_models/`. Maia-2 is calibrated on `--maia2-train` training positions (default 20,000).

### Reference results

These are the results of the commands in section 6 and above. The data is 50,000 games from `lichess_db_standard_rated_2026-08.pgn.zst`, 2 positions per game, labelled with Stockfish 19 at 100,000 nodes: 90,021 train, 5,005 validation and 4,923 test positions. The model is `--features board+skill+time`, trained for 5 epochs with seed 0.

Test-set losses (lower is better; "---" = the baseline does not cover that task):

| Model | Outcome CCE | Mistake BCE | Length Huber | Time Huber | Termination CCE | Weighted total |
|---|---|---|---|---|---|---|
| Valid labels | 4,923 | 4,870 | 4,923 | 4,922 | 4,923 | |
| No information | 0.8480 | 0.4447 | 0.4329 | 0.4209 | 1.0013 | 1.3839 |
| Elo only | 0.8351 | 0.4444 | 0.4314 | 0.4163 | 0.9950 | 1.3687 |
| Hand-built features | 0.7642 | 0.4296 | 0.4024 | 0.3772 | 0.9256 | 1.2664 |
| Stockfish, calibrated | 0.7811 | 0.4189 | --- | --- | --- | --- |
| Stockfish + hand-built | **0.7320** | **0.4108** | 0.4019 | 0.3726 | **0.9254** | **1.2236** |
| Our model | 0.7800 | 0.4163 | **0.3847** | **0.3719** | 0.9793 | 1.2752 |

The weighted total uses the training weights (outcome 1.0, mistake 0.5, length 0.25, time 0.25, termination 0.1).

At this data size, the model beats every baseline on remaining length and thinking time. Simple logistic regressions beat it on outcome and termination, and Stockfish + hand-built features beats it on the mistake task too. The model trained on only 90,021 positions; earlier outcome-only models trained on about 6.3 million positions reached an outcome loss of 0.71–0.75. More training data is the first thing to try before reading much into the comparison.

A rerun from a fresh extraction should give the same baseline numbers: the data, the Stockfish labels and the baseline fits are deterministic. Training on the GPU may differ in the last decimal places.

## Notes

- Use at least ~100k games, or the val/test splits may be too small.
- `dataset.py` loads all shards into RAM, which is fine for a few million positions.
- The Lichess `[%eval]` comments in the PGN are not used. Five-task extraction runs its own Stockfish searches instead.
- Clocks partly encode how the game ends: a player near zero often loses on time ("Time forfeit" games are kept). That is real signal, but it is part of what the `time` feature measures.
