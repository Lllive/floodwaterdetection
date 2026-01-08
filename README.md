# 🌊 Sentinel-1 Flood Detection using Weakly Supervised Deep Learning
# 基于哨兵一号与弱监督深度学习的洪水自动化监测

## 📖 Project Overview (项目简介)
This project implements an automated pipeline for flood extraction using **Sentinel-1 SAR imagery**. Unlike traditional thresholding methods, we employ a **Physics-Guided Weakly Supervised Learning** framework (U-Net) to achieve robust segmentation in complex environments.

**Key Features:**
- 🛰️ **Automated Preprocessing**: SNAP GPT integration for batch calibration & terrain correction.
- 🧠 **Weakly Supervised AI**: Self-training using noisy physical thresholds (Otsu) as weak labels.
- 📊 **Quantitative Analysis**: Automated generation of flood statistics and confidence maps.

## 🖼️ Results (结果展示)
![Result](final_clean_result.png)
*Figure 1: Dual-pol fusion flood map. Blue: Pre-flood water; Red: Inundation extent.*

![Architecture](ppt_model_architecture.png)
*Figure 2: The physics-guided weakly supervised learning workflow.*

## 🛠️ Usage (如何运行)

### 1. Prerequisites
- Python 3.8+
- ESA SNAP 8.0 (w/ GPT command line tool)
- Dependencies: `pip install -r requirements.txt`

### 2. Pipeline Steps
1.  **Download Data**: Place Sentinel-1 .zip files in the root directory.
2.  **Preprocessing**: 
    ```bash
    ./run_all.sh  # Runs the SNAP Graph Processing Tool
    ```
3.  **Alignment**: 
    ```bash
    python fix_alignment.py
    ```
4.  **Core Analysis (Training & Inference)**:
    ```bash
    python VVVH_final_flood_analysis.py
    ```
5.  **Visualization**:
    ```bash
    python visualize_extra.py
    python visualize_architecture.py
    ```

## 📂 File Structure
- `process_full.xml`: The SNAP GPT processing graph.
- `VVVH_final_flood_analysis.py`: Main script containing the U-Net model and training loop.
- `fix_alignment.py`: Handles geospatial alignment of multi-temporal TIFs.
