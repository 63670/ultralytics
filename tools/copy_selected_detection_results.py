"""Copy the selected detection images from each baseline into its own folder."""

import argparse
from collections import defaultdict
from filecmp import cmp
from pathlib import Path
from shutil import copyfileobj, copystat

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def copy_new(source: Path, target: Path) -> None:
    """Copy to a new file and remove a partial copy on failure."""
    with source.open("rb") as src:
        dst = target.open("xb")
        try:
            with dst:
                copyfileobj(src, dst)
            copystat(source, target)
        except OSError:
            target.unlink(missing_ok=True)
            raise


def copy_model(model: Path, output: Path, selected: dict[str, str], dry_run: bool) -> tuple[int, int, int]:
    """Match full file names across all splits and keep existing destination files."""
    matches = defaultdict(list)
    for result in model.rglob("*"):
        name = result.name.casefold()
        if name in selected and result.is_file():
            matches[name].append(result)

    copied = unchanged = problems = 0
    for name, original_name in selected.items():
        target = output / original_name
        candidates = sorted(matches[name])
        if not candidates:
            print(f"  Missing: {original_name}")
            problems += 1
            continue
        try:
            source = candidates[0]
            if any(not cmp(source, other, shallow=False) for other in candidates[1:]):
                paths = ", ".join(str(path.relative_to(model)) for path in candidates)
                print(f"  Ambiguous: {original_name} ({paths})")
                problems += 1
                continue
            if not target.exists() and not target.is_symlink():
                if dry_run:
                    copied += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    copy_new(source, target)
                except FileExistsError:
                    pass  # Another run created the destination first.
                else:
                    copied += 1
                    continue
            if target.is_file() and cmp(source, target, shallow=False):
                unchanged += 1
            else:
                print(f"  Existing file differs: {original_name}")
                problems += 1
        except OSError as error:
            print(f"  Cannot copy {original_name}: {error}")
            problems += 1
    return copied, unchanged, problems


def main() -> int:
    desktop = Path.home() / "Desktop"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, help="Folder containing the manually selected images")
    parser.add_argument(
        "--results", "--source", type=Path, default=desktop / "detection-results", help="Root of the full model results"
    )
    parser.add_argument(
        "--output", "--compare", type=Path, help="Destination root (default: parent of --selected)"
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        metavar="MODEL",
        help="Result folder names to skip",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report matches without writing files")
    args = parser.parse_args()

    results = args.results.resolve()
    if args.selected is None:
        output = (args.output or desktop / "MCGI-compare").resolve()
        selection = (output / "ours").resolve()
        default_exclusions = ("ours", "MCGI", "ISU-YOLO")
    else:
        selection = args.selected.resolve()
        output = args.output.resolve() if args.output is not None else selection.parent
        default_exclusions = ()
    if not results.is_dir():
        parser.error(f"Results directory does not exist: {results}")
    if not selection.is_dir():
        parser.error(f"Selected image directory does not exist: {selection}")
    if output.exists() and not output.is_dir():
        parser.error(f"Output path is not a directory: {output}")
    if results.is_relative_to(output) or output.is_relative_to(results):
        parser.error("Results and output directories must be separate.")
    if output.is_relative_to(selection):
        parser.error("Output must be outside the selected image directory.")

    selected = {
        path.name.casefold(): path.name
        for path in sorted(selection.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    if not selected:
        parser.error(f"No selected images found in {selection}")
    exclusions = default_exclusions if args.exclude is None else args.exclude
    excluded = {name.casefold() for name in exclusions}
    models = {}
    for model in sorted(results.iterdir()):
        if not model.is_dir() or model.name.casefold() in excluded:
            continue
        model_output = (output / model.name).resolve()
        if model_output.is_relative_to(selection):
            print(f"Skipping {model.name}/ because its destination is the selected image directory.")
            continue
        if model_output.is_relative_to(results):
            parser.error(f"Model destination points into the results directory: {model_output}")
        models[model] = model_output
    if not models:
        parser.error(f"No model or GT directories found in {results}")

    print(f"{len(selected)} selected images, {len(models)} result folders")
    action = "would copy" if args.dry_run else "copied"
    copied_total = unchanged_total = problem_total = 0
    for model, model_output in models.items():
        print(f"{model.name}/")
        copied, unchanged, problems = copy_model(model, model_output, selected, args.dry_run)
        copied_total += copied
        unchanged_total += unchanged
        problem_total += problems
        print(f"  {action} {copied}, already present {unchanged}, issues {problems}")
    print(f"Total: {action} {copied_total}, already present {unchanged_total}, issues {problem_total}")
    return int(problem_total > 0)


if __name__ == "__main__":
    raise SystemExit(main())
