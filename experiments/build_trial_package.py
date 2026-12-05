"""构建可外发的试用包。

输出：
    dist/consciousness_workbench_trial/
    dist/consciousness_workbench_trial.zip

不包含：config.local.json、本地数据库、测试、缓存、商业/服务提案。
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
STAGE = DIST / "consciousness_workbench_trial"
ZIP_PATH = DIST / "consciousness_workbench_trial.zip"


def _ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name == "__pycache__" or name.endswith(".pyc")}


def _copy_file(relative: str, target: str | None = None) -> None:
    source = ROOT / relative
    if not source.exists():
        raise FileNotFoundError(f"缺少打包文件：{relative}")
    destination = STAGE / (target or relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def build() -> Path:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    _copy_file("run.py")
    _copy_file("start.py")
    _copy_file("start.bat")
    _copy_file("config.local.example.json")
    _copy_file("docs/product/README.md", "README.md")

    shutil.copytree(ROOT / "cs", STAGE / "cs", ignore=_ignore)
    shutil.copytree(ROOT / "web", STAGE / "web", ignore=_ignore)
    shutil.copytree(ROOT / "docs/research", STAGE / "docs/research", ignore=_ignore)

    data_dir = STAGE / "data"
    data_dir.mkdir()
    for name in ("science_revolutions.json", "science_revolutions_test.json"):
        _copy_file(f"data/{name}")
    annotations = ROOT / "data" / "annotations"
    if annotations.exists():
        shutil.copytree(annotations, data_dir / "annotations", ignore=_ignore)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(DIST))
    return ZIP_PATH


if __name__ == "__main__":
    path = build()
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"已生成：{path}（{size_mb:.1f} MB）")
