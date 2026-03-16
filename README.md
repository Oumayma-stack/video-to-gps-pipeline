
# VIBE Installation Guide

This guide explains how to install **VIBE** depending on your operating system.

VIBE is a deep learning method for estimating 3D human pose and body shape from videos.

The official repository is designed primarily for **Linux environments**, so using **Linux or WSL is strongly recommended**.

---
```bash
cd vibe
```

# 1. Linux or WSL (Recommended)

If you are using:

- **Linux**
- **Windows with WSL (Windows Subsystem for Linux)**


Install the requirements using virtualenv or conda:

```bash
# pip
source scripts/install_pip.sh

# conda
source scripts/install_conda.sh
```
Download the trained model : 
```bash
source scripts/prepare_data.sh
```

The official repository provides a script that automatically:

- creates a Conda environment
- installs dependencies
- prepares required data

This is the **simplest and most stable installation method**.

---

# 2. Native Windows Installation

If you are using **Windows without WSL**, follow the steps below.

Note that the official setup was designed for **GPU-powered machines**, but it is still possible to run VIBE on a **CPU-only machine** (although it will be significantly slower).

---

# 2.1 Install prerequisites

Install the following tools:

### 1. Miniconda

Download and install:

https://docs.conda.io/en/latest/miniconda.html

### 2. Git

Download and install:

https://git-scm.com/downloads

### 3. FFmpeg

Download FFmpeg and add its `bin` folder to your **system PATH**.

https://ffmpeg.org/download.html

To verify installation:

```bash
ffmpeg -version
```

Open anaconda prompt and run to create the conda environment: 
```bash
conda create -n gait-env python=3.7 -y
conda activate gait-env
```

Install the required versions of the main packages:
```bash
pip install numpy==1.17.5 torch==1.4.0 torchvision==0.5.0
```

Install pytube :
```bash
pip install git+https://github.com/giacaglia/pytube.git --upgrade
```

Install remaining dependencies :
```bash
pip install -r requirements.txt
```
Download the trained model : 
```bash
scripts/prepare_data.bat
```

# Run pipeline
```bash
cd ..
python pipeline.py video_path

```