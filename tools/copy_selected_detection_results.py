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


def copy_model(model: Path, compare: Path, selected: dict[str, str], dry_run: bool) -> tuple[int, int, int]:
    """Match full file names across all splits and keep existing destination files."""
    matches = defaultdict(list)
    for result in model.rglob("*"):
        name = result.name.casefold()
        if name in selected and result.is_file():
            matches[name].append(result)

    copied = unchanged = problems = 0
    for name, original_name in selected.items():
        target = compare / model.name / original_name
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
                target.parent.mkdir(exist_ok=True)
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
    parser.add_argument("--source", type=Path, default=desktop / "detection-results", help="Full detection results")
    parser.add_argument("--compare", type=Path, default=desktop / "MCGI-compare", help="Destination containing ours/")
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=("ours", "MCGI", "ISU-YOLO"),
        help="Source folders to skip (default: ours MCGI ISU-YOLO)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report matches without writing files")
    args = parser.parse_args()
    source, compare = args.source.resolve(), args.compare.resolve()
    if source.is_relative_to(compare) or compare.is_relative_to(source):
        parser.error("Source and comparison directories must be separate.")
    ours = compare / "ours"
    if not source.is_dir() or not ours.is_dir():
        parser.error(f"Expected existing directories: {source} and {ours}")

    selected = {
        path.name.casefold(): path.name
        for path in sorted(ours.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    if not selected:
        parser.error(f"No selected images found in {ours}")
    # Always protect the hand-picked originals from a similarly named source folder.
    excluded = {"ours", *(name.casefold() for name in args.exclude)}
    models = sorted(path for path in source.iterdir() if path.is_dir() and path.name.casefold() not in excluded)
    if not models:
        parser.error(f"No model or GT directories found in {source}")

    print(f"{len(selected)} selected images, {len(models)} result folders")
    action = "would copy" if args.dry_run else "copied"
    copied_total = unchanged_total = problem_total = 0
    for model in models:
        print(f"{model.name}/")
        copied, unchanged, problems = copy_model(model, compare, selected, args.dry_run)
        copied_total += copied
        unchanged_total += unchanged
        problem_total += problems
        print(f"  {action} {copied}, already present {unchanged}, issues {problems}")
    print(f"Total: {action} {copied_total}, already present {unchanged_total}, issues {problem_total}")
    return int(problem_total > 0)


if __name__ == "__main__":
    raise SystemExit(main())
