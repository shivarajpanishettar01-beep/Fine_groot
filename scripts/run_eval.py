#!/usr/bin/env python3
"""Evaluate baselines and, optionally, a GR00T-H checkpoint.

    # a complete results table before any model exists
    python scripts/run_eval.py --baselines-only

    # the fine-tuned model, scored against the same baselines, same samples
    python scripts/run_eval.py --model runs/sonata-vision-only/checkpoint-20000

Every table includes the baseline rows. A model number without them is
uninterpretable: SonATA's probe moves 0.354 mm per 30 Hz step at the median, so
predicting no motion at all already scores well on any distance metric.

Read the tables in this order:
  1. the relative comparison against copy_last -- differences share the
     conversion and the sample set, so they are defensible even if the
     conversion has a bug;
  2. per-phase and per-horizon-step breakdowns;
  3. absolute millimetres, last and least.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
from pathlib import Path
import sys

from sonata_groot import baselines as B
from sonata_groot import embodiment as E_EMB
from sonata_groot import evaluate as E
from sonata_groot import runconfig as R
from sonata_groot.dataset import PHANTOM_PRESETS, SonataDataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None,
                        help="checkpoint directory. Omitted = baselines only.")
    parser.add_argument("--baselines-only", action="store_true",
                        help="explicit form of omitting --model")
    parser.add_argument("--model-name", default=None,
                        help="row label for the model, e.g. 'groot_h_zeroshot'")
    parser.add_argument("--root", default=None, help="override the dataset root")
    parser.add_argument("--config-dir", default=None,
                        help="directory holding dataset/embodiment/train/eval "
                             "yaml (default: configs/). Use a profile dir to run "
                             "a variant without overwriting the defaults.")
    parser.add_argument("--phantom", default=None,
                        choices=sorted(PHANTOM_PRESETS),
                        help="anatomy preset overriding configs/dataset.yaml:"
                             "phantom_values (arm, thyroid, abdomen, "
                             "abdomen_linear, all)")
    parser.add_argument("--splits", nargs="*", default=None,
                        help="override configs/eval.yaml:splits")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="smoke tests only -- biases toward early episodes")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--denoising-steps", type=int, default=None,
                        help="diffusion inference timesteps for the model. Fewer "
                             "is faster and Project-2-relevant (closed-loop "
                             "latency); sweep it against accuracy. Recorded with "
                             "the measured latency.")
    parser.add_argument("--action-samples", type=int, default=1,
                        help="draw this many chunks per observation and average "
                             "them (proper mean on SO(3) for rotation). The "
                             "sampler's residual noise is what makes step 1 of "
                             "the chunk worse than predicting no motion; it "
                             "falls as sqrt(K) while the trajectory does not. "
                             "Costs K forward passes -- the reported latency is "
                             "for the whole prediction, not one draw.")
    parser.add_argument("--model-unit-scale", type=float, default=None,
                        help="factor converting THIS CHECKPOINT's action unit "
                             "into metres. Defaults to the evaluated dataset's "
                             "pose_unit_scale, which is right when the "
                             "checkpoint was trained on that dataset and WRONG "
                             "for transfer. An HKBU-trained head evaluated on "
                             "the rig needs 0.001 (HKBU is native millimetres) "
                             "even though the rig's own scale is 1.0.")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed the diffusion sampler. Unseeded, two runs of "
                             "the SAME weights differ by ~0.5%% on HKBU val, "
                             "which is large enough to hide a real improvement. "
                             "Set it whenever you are A/B-ing anything.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--roundtrip-oracle", action="store_true",
                        help="add a `roundtrip_oracle` row: ground truth pushed "
                             "through the real decode (apply_action -> "
                             "unapply_action) and back. `oracle` at 0.000 mm "
                             "proves prediction and target are ALIGNED; this "
                             "proves the decode is LOSSLESS, which is a "
                             "different claim and the one that bounds every "
                             "learned row in the same table. Needs the model "
                             "path for its statistics; off by default because "
                             "it adds a row to published tables.")
    parser.add_argument("--no-per-episode", action="store_true",
                        help="skip the per-episode result tree (tables only)")
    parser.add_argument("--no-arrays", action="store_true",
                        help="keep the per-episode CSVs but skip arrays.npz, "
                             "which is the bulk of the output at small strides")
    parser.add_argument("--figures", action="store_true",
                        help="also render the standard figure set per split "
                             "(per-step, per-phase, per-episode). Needs the "
                             "per-episode tree; ignored with --no-per-episode.")
    args = parser.parse_args()

    configs = R.load_all_configs(args.config_dir)
    dataset_cfg = configs["dataset"]
    embodiment_cfg = configs["embodiment"]
    eval_cfg = configs["eval"]
    if args.root:
        dataset_cfg.root = args.root
    if args.phantom:
        dataset_cfg.phantom_values = list(PHANTOM_PRESETS[args.phantom])

    # The output directory is known from args alone, so it is resolved before
    # anything is constructed: the console tee and the environment snapshot then
    # capture the whole run, dataset loading and any traceback included.
    model_path = None if args.baselines_only else args.model
    run_name = "baselines" if not args.phantom else f"baselines-{args.phantom}"
    if model_path:
        run_name = args.model_name or Path(model_path).name
        if args.phantom:
            run_name = f"{run_name}-{args.phantom}"
    output_dir = Path(
        args.output_dir or eval_cfg.get("output_dir", "runs/eval")
    ) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    with R.tee_console(output_dir):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        R.snapshot_environment(output_dir)
        return _run_eval(
            args, dataset_cfg, embodiment_cfg, eval_cfg,
            model_path, run_name, output_dir,
            train_cfg=configs.get("train"),
        )


def _run_eval(
    args, dataset_cfg, embodiment_cfg, eval_cfg,
    model_path, run_name, output_dir: Path, train_cfg=None,
) -> int:
    """The evaluation proper, run inside the console tee so it is all logged."""
    dataset = SonataDataset(dataset_cfg)

    # Per-stage action normalisation, if this profile trained with it.
    #
    # THIS IS NOT OPTIONAL AND IT IS NOT SYMMETRY FOR ITS OWN SAKE. The
    # statistics are applied by `StateActionProcessor.unapply_action`, which
    # turns the model's normalised output back into millimetres. A model trained
    # against per-stage targets and denormalised with the marginal produces
    # actions inflated by the ratio of the two standard deviations -- on TUM
    # that is 3.08x on x, 2.48x on y and 1.95x on z in the contact regime, a
    # chunk-weighted 2.0x overall.
    #
    # This was measured the hard way: E9's checkpoint-2000 first scored 32.212
    # mm against E8's 14.540 mm at the same step, a 2.22x ratio that the
    # arithmetic above predicts at 2.01x. The model was fine; the evaluation was
    # denormalising with the wrong statistics.
    if train_cfg:
        stage_norm = train_cfg.get("stage_normalization")
        if stage_norm and stage_norm.get("enabled"):
            from sonata_groot import normalize as _nz

            stats_path = Path(stage_norm["stats"]).expanduser()
            assert stats_path.exists(), (
                f"this profile trained with per-stage normalisation but its "
                f"statistics are missing: {stats_path}. Scoring it without them "
                f"denormalises with the marginal and inflates every action."
            )
            record = _nz.install_per_stage(
                _nz.StagedTemporalStats.load(stats_path),
                force_key=stage_norm.get("force_key", "force_torque"),
            )
            logging.info("per-stage normalisation (eval): %s", record)

    splits = args.splits or eval_cfg.get("splits", ["test"])
    stride = args.stride if args.stride is not None else eval_cfg.get("stride")
    max_samples = (
        args.max_samples if args.max_samples is not None
        else eval_cfg.get("max_samples")
    )
    deadband = float(eval_cfg.get("sign_deadband_mm", 0.1))
    window = int(eval_cfg.get("constant_velocity_window", 4))
    reference = str(eval_cfg.get("compare_reference", "copy_last"))

    predictors = B.build_baselines(dataset_cfg.horizon, window=window)
    if model_path:
        predictors.append(
            E.GrootPredictor(
                dataset, model_path, embodiment_cfg,
                device=args.device, name=args.model_name or "groot_h",
                denoising_steps=args.denoising_steps,
                action_samples=args.action_samples,
                seed=args.seed,
                model_unit_scale=args.model_unit_scale,
            )
        )

    if args.roundtrip_oracle:
        if not model_path:
            raise SystemExit(
                "--roundtrip-oracle needs --model: the check runs against the "
                "checkpoint's own statistics, and another checkpoint's "
                "statistics would measure a different decode than the one "
                "this table is scoring."
            )
        import json as _json

        from sonata_groot import decode_roundtrip as RT

        stats_path = Path(model_path) / "statistics.json"
        if not stats_path.exists():
            raise SystemExit(f"no statistics.json in {model_path}")
        tag = E_EMB.resolve_tag(embodiment_cfg.tag).value
        all_stats = _json.loads(stats_path.read_text())
        if tag not in all_stats:
            raise SystemExit(f"{stats_path} has no statistics for {tag!r}")
        predictors.append(
            RT.RoundTripOracle(
                RT.build_state_action_processor(
                    all_stats[tag],
                    E_EMB.build_modality_config(embodiment_cfg),
                    tag,
                ),
                tag,
            )
        )

    provenance = R.model_provenance(model_path)

    run_config = R.capture(
        run_name,
        dataset_cfg=dataset_cfg, embodiment_cfg=embodiment_cfg,
        eval_cfg=eval_cfg, dataset=dataset,
    )
    run_config.model = provenance
    run_config.assert_consistent()
    run_config.save(output_dir / "runconfig.json")
    print(run_config.summary())
    if provenance.get("global_step") is not None:
        print(f"  model       {provenance['checkpoint_name']} "
              f"(step {provenance['global_step']}, "
              f"{provenance['n_weight_shards']} shard(s))")

    print("\nfilter report:")
    print(json.dumps(dataset.load_report(), indent=2))

    results = E.evaluate_all_splits(
        dataset, predictors,
        splits=splits, stride=stride, max_samples=max_samples,
        max_episodes=args.max_episodes, deadband_mm=deadband,
        output_dir=None if args.no_per_episode else output_dir,
        save_arrays=not args.no_arrays,
        model_provenance=provenance,
    )

    report_lines = []
    for split, result in results.items():
        text = result.report()
        print("\n" + text)
        report_lines.append(text)
        result.save(output_dir / f"{split}.json")

    comparison = E.compare(results, reference=reference)
    print("\n" + comparison)
    report_lines.append(comparison)

    (output_dir / "report.txt").write_text("\n".join(report_lines))

    print(f"\nwrote {output_dir}")
    if not args.no_per_episode:
        for split in results:
            manifest = output_dir / split / "manifest.json"
            if manifest.exists():
                info = json.loads(manifest.read_text())
                print(
                    f"  {split}/  {info['n_episodes']} episodes, "
                    f"{info['n_chunks']} chunks  "
                    f"(episodes.csv, chunks.csv, episodes/episode_NNNNNN/)"
                )
        _print_worst(results, output_dir, reference)

    _sanity_check(results)

    # Model inference latency -- Project 2 runs this closed-loop, so record it.
    for predictor in predictors:
        summary = getattr(predictor, "latency_summary", lambda: {"n": 0})()
        if summary.get("n"):
            print(f"\nmodel inference latency -- {predictor.name} "
                  f"(denoising_steps={summary.get('denoising_steps')}, "
                  f"action_samples={summary.get('action_samples')})")
            print(f"  mean {summary['mean_ms']:.1f} ms, median "
                  f"{summary['median_ms']:.1f} ms, p95 {summary['p95_ms']:.1f} ms, "
                  f"max {summary['max_ms']:.1f} ms")
            (output_dir / f"latency_{predictor.name}.json").write_text(
                json.dumps(summary, indent=2)
            )

    if args.figures and not args.no_per_episode:
        _render_figures(results, output_dir, args.model_name or "groot_h", reference)
    return 0


def _render_figures(results, output_dir: Path, method: str, reference: str) -> None:
    """Render the standard figure set for each split that has a result tree.

    Imported here, not at module scope, so a run without --figures never loads
    matplotlib -- keeping the eval path free of a plotting dependency it does
    not otherwise need.
    """
    from sonata_groot import visualization as V

    for split in results:
        if not (output_dir / split / "manifest.json").exists():
            continue
        try:
            paths = V.render_run(
                output_dir, split, method=method, reference=reference
            )
            print(f"\nfigures -- {split}  ({len(paths)} written to "
                  f"{output_dir / 'figures' / split})")
        except Exception as exc:  # figures are a convenience, never fatal
            logging.getLogger(__name__).warning(
                "figure rendering failed for %s: %s", split, exc
            )


def _print_worst(results, output_dir: Path, reference: str) -> None:
    """The handful of episodes that dominate the mean, for each method.

    An aggregate says a method is worse. This says which episodes made it
    worse, which is usually where the actual finding is.
    """
    from sonata_groot.results import worst_episodes

    for split, result in results.items():
        split_dir = output_dir / split
        if not (split_dir / "episodes.csv").exists():
            continue
        print(f"\nworst episodes by translation MAE -- {split}")
        for method in result.accumulators:
            if method == "oracle":
                continue
            rows = worst_episodes(split_dir, method, n=5)
            listed = ", ".join(
                f"{int(r['episode_index'])} ({float(r['trans_mae_mm']):.2f} mm)"
                for r in rows
            )
            print(f"  {method:<22} {listed}")


def _sanity_check(results: dict[str, E.EvaluationResult]) -> None:
    """The oracle row must be exactly zero.

    If it is not, prediction and target are misaligned and every other number
    in the table is meaningless. This is worth a hard failure rather than a
    footnote.
    """
    for split, result in results.items():
        oracle = result.accumulators.get("oracle")
        if oracle is None:
            continue
        error = oracle.overall.summary()["trans_mae_mm"]
        assert error == 0.0, (
            f"{split}: the oracle row scored {error} mm, not 0. Predictions "
            f"and targets are misaligned; do not read anything else in this "
            f"table."
        )


if __name__ == "__main__":
    sys.exit(main())
