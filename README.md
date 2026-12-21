# FEST: Fragment Embedding Space Technique

FEST matches MS/MS spectra to molecules through **fragments**. The molecule is not represented by its atoms (as in FLARE) or by one vector (as in JESTR). It is represented by a set of **fragment embeddings**. Each peak is compared with the fragments that MAGMa says could have produced it.

CS166 (Tufts, Fall 2026) class project. Carissa Wang, Allison Zhang.

## Method in one paragraph

1. **Enumerate fragments.** FastMAGMa enumerates each molecule's substructures by removing up to `frag_depth` atoms, and gives each one a hydrogen range and a MAGMa bond-break cost.
2. **Select fragments per spectrum.** A spectrum's peaks carry MIST subformulas. A fragment **explains** a peak when its heavy-atom formula equals the peak's and the peak's H count lies in the fragment's H range. Each peak keeps its `frag_topk` cheapest explanations by MAGMa cost.
3. **Encode fragments.** Each fragment's atoms are encoded by a GCN, run on the fragment alone by default. The atom vectors are pooled, and chemistry descriptors (formula, H, cost, size, mass) are added. The result is one embedding per fragment.
4. **Encode peaks and score.** A transformer gives one embedding per peak. The spectrum–molecule score is a set-to-set MaxSim between the peak embeddings and the selected fragment embeddings.
5. **Train.** The loss is in-batch contrastive retrieval plus an optional **peak→fragment loss**. That second loss pulls each peak toward the fragments MAGMa assigned to it.

```
spectrum ──► MIST subformula per peak ──► peak transformer ──► peak embeddings ─┐
                                   │                                             ├─► MaxSim ─► score
molecule ─► FastMAGMa fragments ─► MAGMa match (formula, H range, top-k cost) ─►│
                                   └─► fragment GCN + pooling + descriptors ─────┘
```

At test time, each candidate's fragments are selected using the **query spectrum's** peaks. This is the same thing MAGMa does when it annotates a candidate, and it never sees the true answer. A spectrum–molecule pair uses the intact molecule plus the cheapest fragments its peaks selected, at most `frag_max_rows` rows.

During training, selection is done for every spectrum–molecule pair in the batch, with the same per-pair rule, so every training pair sees exactly the rows it would get at test (`tests/test_cpu.py` checks this). The fragment encoder runs once on the union of the rows that the batch's spectra selected.

## Repository layout

```
configs/defaults.yaml        every hyperparameter, with comments
configs/fest_magma.yaml      main method (selection + peak->fragment loss)
configs/fest_magma_noaux.yaml  ablation: no peak->fragment loss
configs/fest_enum.yaml       ablation: no peak selection (cheapest fragments)
configs/smoke.yaml           1-epoch check
configs/sweeps/              every tuning run (grid_*, mg_*, b3_*, b4_combo = headline)
fest/fragments/library.py    FastMAGMa enumeration, MAGMa cost ranking, cache, SQLite store
fest/fragments/matching.py   peak->fragment explanation, top-k, batch masks and labels
fest/fragments/features.py   fragment descriptor vector
fest/models/                 peak encoder, fragment GCN encoder, MaxSim + losses, LightningModule
fest/data/                   MassSpecGym + MIST subformula loading, collate
scripts/train.py             train
scripts/test.py              rank test candidates -> result pickle
scripts/evaluate.py          rank@k, 99.9% bootstrap CIs, MCES@1 (FLARE protocol)
scripts/peak_coverage.py     % of peaks explainable by fragments, true vs decoy (CPU only)
scripts/count_baseline.py    no-learning baseline: rank candidates by MAGMa-explained peak count (CPU only)
scripts/precompute_fragments.py  SQLite fragment store (build once before testing)
slurm/                       Tufts HPC job scripts
tests/test_cpu.py            CPU tests (no GPU or DGL needed)
```

## Hyperparameters

All of them are in `configs/defaults.yaml`. Any config can inherit from another with `base: file.yaml`. Any key can also be overridden on the command line, for example `--set frag_topk=1 frag_depth=2`. Unknown keys are rejected, so a typo fails loudly.

The main knobs:

| Key | Default | Meaning |
|---|---|---|
| `frag_depth` | 3 | Max atoms removed by FastMAGMa (MAGMa default 3) |
| `frag_depth_limits` | [] | Lower depth for big molecules, e.g. [[40, 3], [64, 2]] |
| `frag_topk` | 3 | Explanations kept per peak, cheapest first (0 = all) |
| `frag_cost` | cut_score | MAGMa bond-break weights; also cut_bonds, depth, atoms_removed |
| `frag_h_penalty` | 0 | Extra cost per hydrogen moved |
| `frag_selection` | magma | `none` = no peak filter (enumeration-only ablation) |
| `frag_max_rows` | 128 | Max rows per spectrum–molecule pair, intact molecule included (same at train and test) |
| `frag_encoder` | subgraph | `context` = gather from whole-molecule GCN |
| `frag_pool` | attention | mean, max, sum |
| `frag_features` | all groups | [] disables the descriptors |
| `aux_weight` | 0.2 | Peak→fragment loss weight (0 = off) |
| `aux_positive` | topk | `best` = only the cheapest explanation |
| `peak_weighting` | uniform | `intensity` |
| `test_fold` | test | Fold whose spectra `test.py` ranks; `val` for model selection |
| `test_sample_mols` | null | Rank only N random target molecules of that fold (null = all) |

The optimiser, encoder sizes and temperature default to FLARE's public `params.yaml`, so the untuned FEST runs start from the same settings as FLARE. The checkpoint kept within a run is the one with the lowest `val_contr_loss` (as FLARE).

## Cluster quick start (Tufts HPC)

```bash
# 1) environment: reuse the FLARE env (FastMAGMa is already installed there)
module load miniforge; eval "$(conda shell.bash hook)"; conda activate flare
python -c "import fastmagma" || pip install --no-deps git+https://github.com/mlao01-x/fastmagma.git
cd ~/CS166/FEST
ln -s ~/CS166/FLARE/data data          # MassSpecGym.tsv, subformulae_default/, candidates json
mkdir -p logs /cluster/scratch/$USER/fest_experiments

# 2) tests (CPU, ~1 min)
python tests/test_cpu.py

# 3) fragment store (CPU job, ~2 h on 32 cores); training and testing wait for it
FR=$(sbatch --parsable -p batch -c 32 --mem=48G -t 8:00:00 -J frags -o logs/frags_%j.out --wrap \
 "python scripts/precompute_fragments.py --config configs/fest_magma.yaml --what all \
  --out /cluster/scratch/$USER/fest_experiments/frags_d3.sqlite --workers 32")
echo $FR > logs/store_job_id

# 4) peak coverage (CPU, small): how many peaks fragments explain, true vs decoy
sbatch -p batch -c 2 --mem=8G -t 1:00:00 -J cov -o logs/cov_%j.out --wrap \
 "python scripts/peak_coverage.py --config configs/fest_magma.yaml --n 500 --depths 1 2 3; \
  python scripts/peak_coverage.py --config configs/fest_magma.yaml --fold test --n 500 --depths 2 3"

# 5) quick GPU check while the store builds (30 batches, ~15 min, no store needed)
sbatch --export=ALL,CONFIG=configs/smoke.yaml,ARGS="--set limit_train_batches=30 limit_val_batches=10 run_name=smoke_quick" \
  -J smoke_quick slurm/train.sbatch

# 6) timing smoke test: 1 full epoch once the store exists (without it the epoch time is meaningless)
sbatch --dependency=afterok:$FR --export=ALL,CONFIG=configs/smoke.yaml -J smoke slurm/train.sbatch

# 7) after the smoke test looks right: full runs; training waits for the store if it is
#    still running, and each eval waits for its training
FR=$(cat logs/store_job_id)
DEP=""; squeue -h -j "$FR" 2>/dev/null | grep -q . && DEP="--dependency=afterok:$FR"
for c in fest_magma fest_magma_noaux; do
  J=$(sbatch --parsable $DEP --export=ALL,CONFIG=configs/$c.yaml -J $c slurm/train.sbatch)
  sbatch --dependency=afterok:$J --export=ALL,CONFIG=configs/$c.yaml -J eval_$c slurm/eval.sbatch
done

# 8) no-learning baseline (CPU, ~10 min + MCES): rank candidates by how many peaks
#    their fragments explain; waits for the store if it is still running
FR=$(cat logs/store_job_id)
DEP=""; squeue -h -j "$FR" 2>/dev/null | grep -q . && DEP="--dependency=afterok:$FR"
OUT=/cluster/scratch/$USER/fest_experiments/count_baseline
sbatch $DEP -p batch -c 16 --mem=32G -t 6:00:00 -J count -o logs/count_%j.out --wrap \
 "python scripts/count_baseline.py --config configs/fest_magma.yaml --workers 16 && \
  python scripts/evaluate.py $OUT/result_count_cand_by_mass.pkl --ci --mces --mces_processes 16 && \
  python scripts/evaluate.py $OUT/result_count_cost_cand_by_mass.pkl --ci --mces --mces_processes 16"

# 9) hyperparameter grid: one config per setting, all train in parallel (1 GPU each)
while read n a wd; do
  printf 'base: fest_magma.yaml\nrun_name: %s\naux_weight: %s\nweight_decay: %s\n' "$n" "$a" "$wd" > configs/$n.yaml
  J=$(sbatch --parsable --export=ALL,CONFIG=configs/$n.yaml -J $n slurm/train.sbatch </dev/null)
  sbatch --dependency=afterok:$J --export=ALL,CONFIG=configs/$n.yaml -J eval_$n slurm/eval.sbatch </dev/null
done <<'GRID'
grid_aux0.5 0.5 1.1586679936312845e-05
grid_aux1.0 1.0 1.1586679936312845e-05
grid_aux0.2_wd1e-4 0.2 1.0e-4
grid_aux0.5_wd1e-4 0.5 1.0e-4
grid_aux1.0_wd1e-4 1.0 1.0e-4
GRID

# 10) pick the grid winner by validation rank@1 (never by test):
#     store of the validation candidates (new file), then rank val spectra per run
E=/cluster/scratch/$USER/fest_experiments
VS=$(sbatch --parsable -p batch -c 32 --mem=48G -t 8:00:00 -J frags_val -o logs/frags_val_%j.out --wrap \
 "python scripts/precompute_fragments.py --config configs/fest_magma.yaml --what test \
  --set test_fold=val --out $E/frags_d3_val.sqlite --workers 32")
for r in fest_magma fest_magma_noaux grid_aux0.5 grid_aux1.0 grid_aux0.2_wd1e-4 grid_aux0.5_wd1e-4 grid_aux1.0_wd1e-4; do
  DEP=afterok:$VS; T=$(squeue -h -u $USER -n $r -o %i | head -1); [ -n "$T" ] && DEP=$DEP:$T
  sbatch --dependency=$DEP -p gpu --gres=gpu:1 -c 12 --mem=96G -t 8:00:00 -J val_$r -o logs/val_${r}_%j.out --wrap \
  "python scripts/test.py --config $E/$r/config.yaml --ckpt best --set test_fold=val test_name=val_by_mass \
   frag_db_path=$E/frags_d3_val.sqlite frag_cache_size=5000 graph_cache_size=20000 && \
   python scripts/evaluate.py $E/$r/result_best_val_by_mass.pkl"
done
# when done: validation rank@1 per run
for f in $E/*/result_best_val_by_mass_rank_at_k.txt; do echo "$(basename $(dirname $f)) $(grep 'rank@1:' $f)"; done
```

In a YAML value, write `1.0e-4`, not `1e-4`: the YAML reader treats `1e-4` as text.

**Model selection.** Within a run, the checkpoint is the one with the lowest `val_contr_loss` (as FLARE). Across runs, compare validation rank@1 (step 10). In our first two runs, the lower validation loss came with the lower test rank@1 (no-aux run: loss 0.426, test 47.8; aux run: 0.440, 51.0), so the loss alone can pick the wrong setting. The validation store holds the mass candidates of the 3,386 validation molecules, about as many as test, so it takes a few hours on 32 cores. Adding `test_sample_mols=1000` to the `--set` of both the store job and the ranking jobs uses a fixed random subset instead.

Run these from the shell where you activated the env in step 1 (the `--wrap` jobs inherit it). If the partition is not called `batch` on your account, use whichever CPU partition you have. The worker count should match `-c`.

**If a training job hits the 24 h limit**, its eval stays pending with `DependencyNeverSatisfied`. Cancel that eval, then resume from `last.ckpt` and chain a new eval:

```bash
scancel <eval job id>
J=$(sbatch --parsable --export=ALL,CONFIG=configs/fest_magma.yaml,ARGS=--resume -J fest_magma slurm/train.sbatch)
sbatch --dependency=afterok:$J --export=ALL,CONFIG=configs/fest_magma.yaml -J eval_fest_magma slurm/eval.sbatch
```

A resumed run logs to `logs_resume1/`, because Lightning would delete the first `metrics.csv`.

**Compute estimates.** These were measured on real MassSpecGym molecules in a container; the cluster will differ.

- **Test candidates.** The test step scores 713,238 unique test candidates (median 30 heavy atoms, 17% above 40).
- **Store build time.** At depth 3, FastMAGMa takes about 0.3 s per molecule on average, and up to about 4 s for 60–70 atom molecules. That is roughly 60 CPU-hours: about 2 h on 32 cores. The store is about 11 GB on scratch.
- **Why the store is needed.** Without it, every data worker enumerates the same candidates again, and the test step would take more than a day. For that reason `scripts/test.py` stops if the store is missing at depth ≥ 3. Training runs without it, but each of the 8 data workers then enumerates all 28k training molecules itself (about 2 h extra), so the training jobs wait for the store.
- **Making the build cheaper.** `frag_depth_limits: [[40, 3], [64, 2]]` keeps depth 3 for molecules up to 40 heavy atoms and lowers depth for larger ones, which cuts the build roughly in half. The store must be rebuilt after changing it, and the code checks this.
- **Training time per epoch.** Unknown until the smoke test. Exact pairwise selection encodes the union of the rows that all 64 spectra select. In a check on 64 real MassSpecGym molecules with pseudo-spectra of 20–60 peaks, that was 240–340 rows per molecule and 180k–300k fragment atoms per batch, about 2.5× what a 128-row cap per molecule gives. Read the real epoch time from the smoke log. If 500 epochs will not fit, resume after the time-out, or lower `max_epochs` for every run alike.

`configs/fest_magma.yaml` sets `experiment_root` and `frag_db_path` to `/cluster/scratch/yzhang80/fest_experiments`. Home has a 30 GB quota, so checkpoints, result pickles and the store go to scratch. Copy the small `*_rank_at_k.txt` files somewhere permanent.

In the smoke log, check for:
- A line like `[FEST frag train] batch 1: rows/mol R (own spectrum O, capped C), own peaks explained X/Y (..%)`. In training, `R` is the union over the batch's spectra, so a few hundred is expected. `O` is the number of rows the true spectrum uses, at most `frag_max_rows`. `C` counts molecules whose own selection hit that cap; the same cap applies at test. The percentage is how many peaks the true molecule's fragments explain.
- If the job runs out of GPU memory, lower `frag_topk` or `batch_size`, and use the same value for every run.
- `fallback mols` and `atom mismatches` should be zero or close to it.
- No `peak counts not integral` warning.
- The epoch time and `val_contr_loss`.

During testing, the same line is printed for all candidates, decoys included, so its percentage is lower by design.

The store only works with the same `frag_depth`, `frag_depth_limits`, `frag_max_h_transfer`, `frag_cost`, `frag_per_formula` and `frag_min_atoms`. The code checks this. `frag_topk`, `frag_h_penalty` and everything else can change without rebuilding.

## Outputs

`<experiment_root>/<run_name>/` contains:
- `config.yaml`: the exact parameters used.
- `best-*.ckpt` (lowest `val_contr_loss`) and `last.ckpt`.
- `logs/metrics.csv`: per-epoch train and val loss, plus contrastive and aux parts (`logs_resumeN/` after a resume).
- `result_best_cand_by_mass.pkl` and `result_best_cand_by_mass_rank_at_k.txt` (rank@1/5/20, MCES@1, 99.9% CIs).
- `result_best_val_by_mass*` from step 10: validation spectra, for model selection only.

The result pickle has the same format as FLARE's, so FLARE's `eval.py` also works on it.

`<experiment_root>/count_baseline/` (step 8) contains:
- `result_count_cand_by_mass.pkl`: score = number of the spectrum's peaks that the candidate's fragments explain (same rule as FEST's selection; `frag_topk` plays no role).
- `result_count_cost_cand_by_mass.pkl`: same count, ties broken by the lower summed MAGMa cost of the cheapest explanations.
- `summary_cand_by_mass.txt`. Counts tie often, and the remaining ties are broken in a seeded random order that never looks at the label. The pickles hold one such order, so `evaluate.py` gives CIs and MCES@1 for it. The summary also gives the exact expected rank@k over all tie orders, plus the pessimistic (target last among ties) and optimistic bounds. Report the expected value next to the CI.
- Both pickles keep the raw `n_explained` and `cost` per candidate.

## Results (MassSpecGym test, rank@1 %)

| Config | Question | Mass candidates | Formula candidates |
|---|---|---|---|
| `fest_enum` | Fragments chosen without the spectrum | 26.37 | – |
| `fest_magma_noaux` | + MAGMa peak-based selection | 47.79 | 22.94 |
| `fest_magma` | + peak→fragment loss | 51.03 | 27.40 |
| `sweeps/b4_combo` | Tuned (chosen by validation rank@1) | 53.93 | 30.07 |
| count + cost baseline | No learning: count MAGMa-explained peaks | 32.59 | 14.58 |

`b4_combo` = aux weight 0.5, weight decay 1e-4, GCN 128-256-512, temperature 0.05, intensity-weighted peaks, lr 1e-4. 24 configs were compared on validation rank@1 (`configs/sweeps/`). Depth 3 was chosen with `scripts/peak_coverage.py` (depth 4 is ~10x slower with no better true/decoy separation); no model was trained at another depth.

## Known limitations

- **Possible "peaks explained" signal.** A candidate whose formula explains more peaks gets more rows. Part of any gain could therefore come from the count of explained peaks, which is MAGMa's own scoring idea, rather than from better embeddings. `scripts/peak_coverage.py` reports how different true and decoy molecules are on this count, and `scripts/count_baseline.py` ranks candidates by this count alone, with no learning.
- **Simplified MAGMa.** FastMAGMa removes atoms rather than breaking bonds one at a time. Its cost is the sum of cut-bond weights, and there is no recursive scoring of sub-fragments as in full MAGMa.
- **Approximate top-k.** Only `frag_per_formula` cheapest fragments per heavy formula are stored, so top-k is computed within those.
- **Row cap.** A pair uses at most `frag_max_rows` rows, so the most expensive explanations of very large spectra are dropped, in training and at test alike.
- **Partial tuning.** The search covered the loss weights, weight decay, GCN size, temperature, learning rate, peak weighting, pooling, dropout, batch size and some MAGMa settings. Embedding size, transformer depth and fragment generation settings stayed at their defaults.
- **Seeds.** Two extra seeds of the base setting moved test rank@1 by about 1 point, so smaller differences are noise. There is no hard-negative training.

## Credits

The data handling (MIST subformula peaks), atom featurisation, GCN and transformer settings, MaxSim loss form and the evaluation protocol follow FLARE (Chen, Rushing, Hassoun, 2026; HassounLab/FLARE). Fragment enumeration uses FastMAGMa (MAGMa-style atom-removal search with FraGNNet hydrogen ranges).
