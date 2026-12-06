# DiceMind Deployment Guide

## Local installation

Recommended: Python 3.13 in a clean virtual environment.

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Start the app

```bash
streamlit run app.py --server.port 8501
```

## Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

Change directory into the extracted `DiceMind_Final_Release_Candidate` folder, install `requirements.txt`, then launch:

```python
%pip install -r requirements.txt
!streamlit run app.py --server.port 8501 --server.headless true > /tmp/dicemind_streamlit.log 2>&1 &
```

Expose the app in a Colab browser window:

```python
from google.colab import output
output.serve_kernel_port_as_window(8501)
```

## Runtime configuration

- Inference device: CPU.
- Stable-Baselines3 version: 2.9.2 (matches the saved model archive metadata).
- Training is not performed by the app.
- The application validates observation dimensions and action-space sizes before allowing a selected policy to act.
- Model files are loaded lazily and cached by mode/board/algorithm/seed.

## Pre-release checklist

1. Install dependencies in a clean runtime.
2. Run `PYTHONPATH=src python -m unittest discover -s tests -v`.
3. Run `PYTHONPATH=src python scripts/validate_release.py`.
4. Launch Streamlit and open the Simulator page.
5. Load one model from each advanced mode and verify no observation/action-space mismatch.
6. Run a short episode per mode and a matched comparison.
7. Check benchmark filters and CSV tables.
8. Preserve the Stage 07 provenance limitation in the final academic report.

## Optional Docker

```bash
docker build -t dicemind:stage08 .
docker run --rm -p 8501:8501 dicemind:stage08
```
