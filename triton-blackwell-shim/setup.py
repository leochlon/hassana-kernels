from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    """Place the autoload .pth at wheel root so pip installs it into site-packages."""

    def run(self):
        super().run()
        src = Path(__file__).parent / "triton-blackwell-shim-autoload.pth"
        dst = Path(self.build_lib) / "triton-blackwell-shim-autoload.pth"
        shutil.copy2(src, dst)


setup(cmdclass={"build_py": build_py})
