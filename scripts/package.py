"""Export a source-only transfer archive, excluding local data, outputs and all weights."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root = Path(__file__).resolve().parents[1]
    files = set()
    for name in (
        "README.md",
        "PROJECT_PLAN.md",
        "AGENTS.md",
        "GPU_HANDOVER.md",
        "TRAINING_GUIDE.md",
        "IMPLEMENTATION_STATUS.md",
        "ARCHITECTURE_DECISIONS.md",
        "KNOWN_LIMITATIONS.md",
        "TEST_REPORT.md",
        ".gitignore",
        "pyproject.toml",
        "requirements.txt",
        "setup.cmd",
        "setup.ps1",
        "setup.sh",
        "operator.cmd",
        "operator.ps1",
        "requirements-windows.lock",
    ):
        files.add(root / name)
    for folder, pattern in (
        ("mstg", "*.py"),
        ("tests", "*.py"),
        ("scripts", "*.py"),
        ("docs", "*.md"),
        ("configs", "*.yaml"),
    ):
        files.update((root / folder).glob(pattern))
    dest = root / "dist" / "MSTG-GAN-source.zip"
    dest.parent.mkdir(exist_ok=True)
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        for file in sorted(files):
            if file.is_symlink() or not file.resolve().is_relative_to(root):
                raise ValueError("Unsafe export")
            z.write(file, Path("MSTG-GAN") / file.relative_to(root))
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid ZIP")
    checksum = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".sha256").write_text(checksum + "  " + dest.name + "\n")
    print(dest.name, len(files), "files", checksum)


if __name__ == "__main__":
    main()
