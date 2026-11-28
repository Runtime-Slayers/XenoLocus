from setuptools import find_packages, setup

setup(
    name="xenolocus",
    version="1.0.0",
    description="Real-Time Translational Medicine, Clinical Biophysics & Quantitative Biology Python SDK",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Runtime-Slayers & XenoLocus Research Consortium",
    license="MIT",
    url="https://github.com/Runtime-Slayers/XenoLocus",
    project_urls={
        "Source": "https://github.com/Runtime-Slayers/XenoLocus",
        "Documentation": "https://github.com/Runtime-Slayers/XenoLocus#readme",
        "Bug Reports": "https://github.com/Runtime-Slayers/XenoLocus/issues",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "pandas>=2.0",
    ],
    entry_points={
        "console_scripts": [
            "xenolocus=xenolocus.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Education",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)
