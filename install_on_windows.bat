@echo off
echo Installing XenoLocus (v1.0.0) and required dependencies...
python -m pip install --upgrade pip
python -m pip install -e .
echo Running XenoLocus self-test...
xenolocus self-test
echo XenoLocus v1.0.0 is installed and ready to use!
