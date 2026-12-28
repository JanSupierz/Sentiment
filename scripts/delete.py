import argparse
import json
from pathlib import Path


def collect_files_to_delete(
    root_dir: Path,
    target_dataset: str = "rt",
) -> tuple[list[Path], list[Path]]:
  """Recursively find settings JSONs for target_dataset and matching predictions."""
  settings_to_delete: list[Path] = []
  preds_to_delete: list[Path] = []

  for settings_dir in sorted(root_dir.rglob("settings")):
    if not settings_dir.is_dir():
      continue

    exp_dir = settings_dir.parent
    # Check standard 'raw_predictions' (and 'predictions' as a fallback)
    pred_dirs = [
        d
        for name in ("raw_predictions", "predictions")
        if (d := exp_dir / name).is_dir()
    ]

    # Pre-index prediction files by stem to avoid repeated directory scans
    preds_by_stem: dict[str, list[Path]] = {}
    for pred_dir in pred_dirs:
      for pred_file in pred_dir.iterdir():
        if pred_file.is_file():
          preds_by_stem.setdefault(pred_file.stem, []).append(pred_file)

    for json_path in sorted(settings_dir.glob("*.json")):
      try:
        with open(json_path, "r", encoding="utf-8") as f:
          cfg = json.load(f)
      except (json.JSONDecodeError, OSError) as exc:
        print(f"[SKIP] Could not read {json_path}: {exc}")
        continue

      if isinstance(cfg, dict) and cfg.get("dataset") == target_dataset:
        settings_to_delete.append(json_path)
        preds_to_delete.extend(preds_by_stem.get(json_path.stem, []))

  return settings_to_delete, preds_to_delete


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Remove settings and predictions for a given dataset."
  )
  parser.add_argument(
      "--root",
      type=Path,
      default=Path("results"),
      help="Root directory to search (default: results)",
  )
  parser.add_argument(
      "--dataset",
      type=str,
      default="rt",
      help="Dataset name to remove (default: rt)",
  )
  parser.add_argument(
      "--delete",
      action="store_true",
      help="Actually delete files. Without this flag, runs in dry-run mode.",
  )
  args = parser.parse_args()

  if not args.root.exists():
    raise FileNotFoundError(f"Directory not found: {args.root}")

  settings_files, pred_files = collect_files_to_delete(args.root, args.dataset)
  all_files = settings_files + pred_files

  print(f"Found for dataset='{args.dataset}' under '{args.root}':")
  print(f"  Settings files:    {len(settings_files)}")
  print(f"  Prediction files:  {len(pred_files)}")
  print(f"  Total files:       {len(all_files)}\n")

  if not all_files:
    print("Nothing to remove.")
    return

  for path in all_files:
    if args.delete:
      path.unlink()
      print(f"[DELETED] {path}")
    else:
      print(f"[DRY-RUN] {path}")

  if not args.delete:
    print("\nDry-run complete. Re-run with --delete to permanently remove these files.")
  else:
    print(f"\nDone. Permanently deleted {len(all_files)} files.")


if __name__ == "__main__":
  main()