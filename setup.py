# Build the C++ engine as a Python module:
#     pip install pybind11
#     python setup.py build_ext --inplace
# This creates mgreeks.*.so (Mac/Linux) or mgreeks.*.pyd (Windows) in this folder.
import sys
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

opt = ["/O2"] if sys.platform == "win32" else ["-O3"]  # MSVC on Windows, gcc/clang elsewhere

ext = Pybind11Extension(
    "mgreeks",
    ["cpp/bindings.cpp"],
    include_dirs=["cpp"],
    cxx_std=17,
    extra_compile_args=opt,
)

setup(name="mgreeks", ext_modules=[ext], cmdclass={"build_ext": build_ext})
