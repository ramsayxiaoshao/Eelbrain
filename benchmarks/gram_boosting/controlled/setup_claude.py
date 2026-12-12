"""Build the boundary-corrected Claude Cython extension in place."""

import sys

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

if sys.platform == "win32":
    compile_args = ["/O2", "/openmp"]
    link_args = []
elif sys.platform == "darwin":
    compile_args = ["-O3", "-Xpreprocessor", "-fopenmp"]
    link_args = ["-lomp"]
else:
    compile_args = ["-O3", "-fopenmp"]
    link_args = ["-fopenmp"]

extension = Extension(
    "claude_gram_opt",
    ["claude_gram_opt.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=compile_args,
    extra_link_args=link_args,
)
setup(ext_modules=cythonize([extension], compiler_directives={"language_level": 3}))
