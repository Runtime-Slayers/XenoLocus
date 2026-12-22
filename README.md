# XenoLocus (`xenolocus` v1.0.0)

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/XenoLocus/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/XenoLocus/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/XenoLocus/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/XenoLocus/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/XenoLocus/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/XenoLocus)
[![fair-software.eu (4/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B-yellowgreen)](https://fair-software.eu)
[![FAIR checklist badge](https://fairsoftwarechecklist.net/badge.svg)](https://fairsoftwarechecklist.net/v0.2?f=21&a=32112&i=32322&r=123)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/XenoLocus)](https://api.reuse.software/info/github.com/Runtime-Slayers/XenoLocus)
[![codecov](https://codecov.io/gh/Runtime-Slayers/XenoLocus/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/XenoLocus)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![PyPI version](https://img.shields.io/pypi/v/xenolocus)](https://pypi.org/project/xenolocus/)
[![Python versions](https://img.shields.io/pypi/pyversions/xenolocus.svg)](https://pypi.org/project/xenolocus/)
[![License](https://img.shields.io/github/license/Runtime-Slayers/XenoLocus.svg)](https://github.com/Runtime-Slayers/XenoLocus/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Runtime-Slayers/XenoLocus/blob/main/docs/tutorials/01_students_quickstart.ipynb)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Runtime-Slayers/XenoLocus/HEAD)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18527/badge)](https://www.bestpractices.dev/projects/18527)
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

<p align="center">
  <a href="https://github.com/Runtime-Slayers/XenoLocus/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="MIT License"></a>
  <a href="https://pypi.org/project/xenolocus/"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB.svg?style=for-the-badge&logo=python&logoColor=white" alt="Supported Python Versions: 3.10 through 3.13"></a>
  <a href="https://github.com/Runtime-Slayers/XenoLocus/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Runtime-Slayers/XenoLocus/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI%20Status" alt="GitHub Actions CI Status"></a>
  <a href="https://pypi.org/project/xenolocus/"><img src="https://img.shields.io/badge/PyPI-xenolocus%20v1.0.0-brightgreen.svg?style=for-the-badge&logo=pypi&logoColor=white" alt="PyPI Package Published"></a>
  <a href="https://github.com/Runtime-Slayers/XenoLocus"><img src="https://img.shields.io/badge/Modules-20%20Domains%20%2B%20MedGuard-8A2BE2.svg?style=for-the-badge" alt="20 Domains plus MedGuard Architecture"></a>
</p>

<p align="center">
  <a href="https://github.com/Runtime-Slayers/XenoLocus/blob/main/tests/test_medical_modules.py"><img src="https://img.shields.io/badge/Verification%20Suite-61%2F61%20Passed%20(100%25)-0D9488.svg?style=for-the-badge&logo=checkmarx&logoColor=white" alt="61 of 61 Verification Tests Passed"></a>
  <a href="https://github.com/Runtime-Slayers/XenoLocus/blob/main/src/xenolocus/medguard/__init__.py"><img src="https://img.shields.io/badge/Safety%20Audits-SHA--256%20Cryptographic-EA580C.svg?style=for-the-badge&logo=securityscorecard&logoColor=white" alt="SHA-256 Cryptographic Safety Guardrails"></a>
  <a href="https://github.com/Runtime-Slayers/XenoLocus/blob/main/src/xenolocus/medguard/__init__.py"><img src="https://img.shields.io/badge/Conformal%20Guarantees-Distribution--Free-2563EB.svg?style=for-the-badge" alt="Distribution-Free Conformal Prediction"></a>
  <a href="https://github.com/Runtime-Slayers"><img src="https://img.shields.io/badge/Organization-Runtime--Slayers-DC2626.svg?style=for-the-badge&logo=github&logoColor=white" alt="Runtime-Slayers GitHub Organization"></a>
</p>

> **Real-Time Translational Medicine, Clinical Biophysics & Under-Tooled Quantitative Biology Python SDK**  
> Developed and maintained under the [**Runtime-Slayers**](https://github.com/Runtime-Slayers) organization.

---

## Installation

Install `xenolocus` directly from [PyPI](https://pypi.org/project/xenolocus/) (requires Python >= 3.10; NumPy, SciPy, and Pandas are installed automatically):

```bash
pip install xenolocus
