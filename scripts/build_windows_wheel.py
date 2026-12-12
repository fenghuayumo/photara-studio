"""Package a Release photara_python build using the matching Windows CPython."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=ROOT / "build/photara/Release")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if sys.implementation.name != "cpython" or sysconfig.get_platform() != "win-amd64":
        parser.error("Use the Windows x64 CPython that built photara_python.")
    native = args.native.resolve()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if suffix != f".{abi}-win_amd64.pyd":
        parser.error(f"Unsupported extension ABI: {suffix}")
    extension = native / ("photara" + suffix)
    if not extension.is_file():
        parser.error(f"Build photara_python first. Missing {extension}")
    paths = [native]
    if os.environ.get("CUDA_PATH"):
        paths.append(Path(os.environ["CUDA_PATH"]) / "bin")
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    # Import by absolute path in a clean process. Never label a stale extension
    # with the current source version or pick up an installed copy by accident.
    subprocess.run([sys.executable, "-I", "-c", """
import os, sys
handles = [os.add_dll_directory(p) for p in sys.argv[3:] if os.path.isdir(p)]
sys.path.insert(0, sys.argv[3])
import photara as module
if not os.path.samefile(module.__file__, sys.argv[1]):
    raise SystemExit("Wrong native module loaded")
if module.__version__ != sys.argv[2]:
    raise SystemExit(f"Rebuild photara_python: native {module.__version__}, VERSION {sys.argv[2]}")
""", extension, version, *paths], check=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="photara-wheel-") as tmp:
        work = Path(tmp)
        stage = work / "stage"
        package = stage / "photara"
        info = stage / f"photara-{version}.dist-info"
        package.mkdir(parents=True)
        info.mkdir()
        shutil.copy2(extension, package)
        (package / "__init__.py").write_text(
            "from .photara import *\nfrom .photara import __version__\n", encoding="utf-8")
        shutil.copy2(ROOT / "LICENSE", info)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: photara\nVersion: {version}\n"
            "Summary: Photara native reconstruction and training API\n", encoding="utf-8")
        (info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nGenerator: photara\nRoot-Is-Purelib: false\n"
            f"Tag: {abi}-{abi}-win_amd64\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "wheel", "pack", stage, "-d", work], check=True)
        wheel, = work.glob("*.whl")
        # Keep the graphics driver loader on the host. Bundle linked libraries
        # in a private directory, without copying the full development tree.
        subprocess.run([sys.executable, "-m", "delvewheel", "repair",
                        "--add-path", os.pathsep.join(map(str, paths)),
                        "--exclude", "vulkan-1.dll", "-w", work / "repaired", wheel], check=True)
        result = work / "repaired" / wheel.name
        with zipfile.ZipFile(result) as archive:
            if any(Path(n).name.lower().startswith("python") and n.endswith(".dll")
                   for n in archive.namelist()):
                raise RuntimeError("Unexpected Python runtime in wheel")
        print(shutil.copy2(result, args.out))


if __name__ == "__main__":
    main()
