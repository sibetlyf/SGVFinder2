from setuptools import setup, find_packages
from distutils.core import setup, Extension
from Cython.Distutils import build_ext
import os

ext_modules = [
    Extension("Delta", ["SGVFinder2/helpers/Delta.pyx"]),
    Extension("sam2pmp_helper", ["SGVFinder2/helpers/sam2pmp_helper.pyx"]),
    Extension("coverage_helper", ["SGVFinder2/helpers/coverage_helper.pyx"]),
    Extension("packed_icra", ["SGVFinder2/helpers/packed_icra.pyx"], language="c++",
              include_dirs=["SGVFinder2/helpers"], depends=["SGVFinder2/helpers/packed_kernel.hpp"],
              extra_compile_args=["/fp:strict"] if os.name == "nt" else ["-ffp-contract=off"]),
]

setup(
    author="Tal Korem",
    author_email="tk2829@cumc.columbia.edu",
    version="v0.0.1",
    name="SGVFinder2",
    package_dir={"SGVFinder2": "SGVFinder2"},
    packages=find_packages(),
    include_package_data=True,
    package_data={"SGVFinder2.helpers": ["packed_kernel.hpp"]},
    install_requires=[
        "numpy",
        "pandas",
        "Cython",
        "ujson",
        "pysam",
        "scipy",
        "bokeh",
        "biopython",
        "psutil"
    ],
    python_requires=">=3",
    license="Apache-2.0",
    license_files=["license.md"],
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    cmdclass={'build_ext': build_ext},
    ext_modules=ext_modules,
    entry_points = {
        'console_scripts': ['icra=SGVFinder2.cli.icra_cli:run',
                            'svfinder=SGVFinder2.cli.svfinder_cli:run',
                            'sgv-auto=SGVFinder2.autorun:main'
                            ],
    },
)

