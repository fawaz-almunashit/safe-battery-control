"""Build the browser demo: the firmware as WebAssembly, and the data of the test homes.

Usage: python demo/build.py   then   python -m http.server -d demo
Needs clang and lld.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from safebattery.data import TEST_HOMES, load_homes, load_tariffs  # noqa: E402


def main():
    homes = load_homes().select(TEST_HOMES)
    parts = [np.round(homes.net * 1000)] + [np.round(t.price * 10_000) for t in load_tariffs()]
    data = np.concatenate([p.ravel() for p in parts]).astype("<i2")
    (HERE / "data.bin").write_bytes(data.tobytes())
    subprocess.run([
        "clang", "--target=wasm32", "-std=c99", "-O2", "-mbulk-memory", "-ffreestanding", "-nostdlib",
        "-Wall", "-Wextra", "-Werror", f"-I{HERE / 'wasm'}", "-Wl,--no-entry",
        str(HERE / "demo.c"), "-o", str(HERE / "controller.wasm"),
    ], check=True)
    for name in ("data.bin", "controller.wasm"):
        print(f"demo/{name}: {(HERE / name).stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
