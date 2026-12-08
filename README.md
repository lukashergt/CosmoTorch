# CosmoTorch
PyTorch emulator training for cosmology.

## Run LCDM TT training

From the repository root, run the MLP config with the directory containing
`LHC2e5__LCDM__TT_params.npz` and `LHC2e5__LCDM__TT_logpower.npz`.

```bash
python -m scripts.train_emulator --config configs/lcdm_tt_mlp.toml --data-dir /path/to/archives --output-dir ~/runs/lcdm_tt_mlp --device cuda
```

Choose the network with `architecture` in `[network]`, currently `mlp`. Set
`name` in `[optimizer]` to `adam`, `adamw`, or `sgd`, and `name` in `[loss]` to
`mse`, `mae`, or `huber`. Set `learning_rate` in `[optimizer]`. The remaining
settings go to the selected constructors, such as `weight_decay` for AdamW
or `delta` for Huber loss. The loss uses mean reduction for epoch aggregation.

For a one-epoch check with the small LCDM TT archive, use its directory and
override the archive prefix and epoch count.

```bash
python -m scripts.train_emulator --config configs/lcdm_tt_mlp.toml --data-dir /path/to/small/archives --output-dir ~/runs/lcdm_tt_smoke --device cpu --prefix LHC1e4__LCDM__TT --epochs 1
```

The run prints training and validation loss each epoch. It saves the resolved
settings in `settings.json`, the epoch losses in `metrics.csv`, and the latest
checkpoint in `checkpoint.pt` at the configured interval and on the final epoch.
The checkpoint contains weights, optimizer state, fitted transforms, the mode
grid and parameter order, and training history with validation summaries.

To continue a run, repeat its command with `--resume` and the same archives,
config, and overrides. Use `--epochs` to set the desired **total** epoch count
when extending a run. For example, to continue the smoke run to three epochs:

```bash
python -m scripts.train_emulator --config configs/lcdm_tt_mlp.toml --data-dir /path/to/small/archives --output-dir ~/runs/lcdm_tt_smoke --device cpu --prefix LHC1e4__LCDM__TT --epochs 3 --resume
```

## Evaluate a checkpoint on the separate LCDM TT cube

```bash
python -m scripts.evaluate_emulator --checkpoint ~/runs/lcdm_tt_mlp/checkpoint.pt --data-dir /path/to/test/archives --prefix LHC1e4__LCDM__TT --output ~/runs/lcdm_tt_mlp/test_summary.pt --device cpu
```

The evaluator uses the fitted transforms in the checkpoint for every sample.
Load the output with `torch.load(path, map_location="cpu", weights_only=True)`.
It contains `modes` and a `summary` with the same keys as a validation summary.
