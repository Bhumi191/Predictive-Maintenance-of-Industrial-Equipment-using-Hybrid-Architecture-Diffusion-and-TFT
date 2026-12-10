
<div align="center">

<img src="frontend/Predictive%20Maintenance%20Dashboard/public/prognosai.svg" width="90" alt="PrognosAI"/>

# PrognosAI

### Predictive Maintenance of Industrial Equipment using Hybrid Architecture (Diffusion and TFT)

**Intelligent Equipment Monitoring | Predictive Analytics | Remaining Useful Life Estimation**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-38BDF8?style=for-the-badge&logo=tailwindcss&logoColor=white)
![Status](https://img.shields.io/badge/Research-In_Progress-0D9488?style=for-the-badge)

</div>

---

## 📖 Overview

**PrognosAI** is an intelligent predictive maintenance platform designed to analyse industrial equipment health, identify degradation patterns and estimate the Remaining Useful Life (RUL) of machinery using multivariate time-series sensor data.

The project explores a hybrid deep learning architecture integrating **Diffusion Transformers (DiT)** and **Temporal Fusion Transformers (TFT)** with an intelligent temporal routing mechanism.

By combining synthetic data generation, noise reduction, adaptive temporal analysis and interpretable prediction, the proposed framework aims to address challenges associated with complex equipment degradation, limited failure data and varying operating conditions.

The machine learning architecture is integrated into a full-stack application that provides equipment monitoring, predictive analytics, maintenance decision support and interactive research visualisations.

The framework is designed with extensibility in mind, allowing future integration of diverse industrial equipment datasets and sensor configurations.

---

## 🎯 Objectives

- Develop an intelligent hybrid architecture for predictive maintenance.
- Estimate the Remaining Useful Life of industrial equipment.
- Investigate diffusion-based synthetic data generation and denoising.
- Capture short-term and long-term equipment degradation patterns.
- Implement adaptive temporal routing for time-series prediction.
- Improve model interpretability through sensor importance and temporal attention.
- Support proactive maintenance planning and equipment monitoring.
- Evaluate the proposed architecture across diverse industrial datasets.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Equipment Monitoring | Centralised monitoring of equipment records and estimated health conditions |
| Predictive Analytics | Deep learning-based Remaining Useful Life estimation |
| Diffusion Modelling | Synthetic sensor sequence generation and denoising |
| Intelligent Temporal Routing | Adaptive selection of temporal processing branches |
| Dual-Window TFT | Short-term and long-term degradation analysis |
| Prediction Fusion | Combination of predictions using validation-based weights |
| Explainable AI | Sensor variable importance and temporal attention |
| Dataset Management | Dataset exploration, preview, validation and compatible file uploads |
| Sensor Analytics | Interactive time-series visualisation and statistical analysis |
| Maintenance Planning | Model-based equipment maintenance priorities |
| Notifications | Equipment maintenance-related in-app alerts |
| Research Analytics | Model evaluation, training analysis and comparative experiments |
| Sensor Glossary | Physical sensor descriptions, measurement units and educational diagrams |

---

## 🏗️ System Architecture

PrognosAI follows a modular architecture that integrates data processing, generative modelling, temporal prediction and application-level services.

```mermaid
flowchart TD
    A[Industrial Equipment Sensor Data] --> B[Data Preprocessing]

    B --> C[Normalised Temporal Sequences]

    C --> D[Diffusion Transformer]
    C --> E[Original Sensor Sequences]

    D --> F[Synthetic Data Generation]
    D --> G[Sequence Denoising]

    E --> H[Intelligent Temporal Routing]
    F --> H
    G --> H

    H --> I[Short-Window TFT]
    H --> J[Long-Window TFT]

    I --> K[Prediction Selection and Fusion]
    J --> K

    K --> L[Remaining Useful Life Estimation]

    L --> M[Model Evaluation]
    L --> N[Equipment Health Analysis]

    M --> O[FastAPI Backend]
    N --> O

    O --> P[PrognosAI Dashboard]

    P --> Q[Operator Workspace]
    P --> R[Research Workspace]
```

Synthetic sequences are included in the augmentation experiment. Denoised sequences support temporal routing, while original normalised sensor windows provide the real-data inputs to TFT.

---

## ⚙️ Core Methodology

### 1. Data Acquisition and Preprocessing

Industrial equipment generates multivariate sensor measurements representing its operating behaviour over time.

The preprocessing pipeline prepares these measurements for temporal deep learning through:

- Data validation and cleaning.
- Equipment-level sequence organisation.
- Sensor feature selection.
- Remaining Useful Life label preparation.
- Feature normalisation.
- Training, validation and testing separation.
- Sliding-window sequence construction.

```mermaid
flowchart LR
    A[Raw Sensor Data] --> B[Data Cleaning]
    B --> C[Feature Selection]
    C --> D[Data Splitting]
    D --> E[Normalisation]
    E --> F[Temporal Windowing]
    F --> G[Model-Ready Sequences]
```

Preprocessing configurations can be adapted according to the characteristics of each dataset.

---

### 2. Diffusion Transformer

The Diffusion Transformer serves as the generative modelling component of the proposed framework.

It learns temporal representations of multivariate sensor sequences through forward noising and reverse denoising processes.

```mermaid
flowchart LR
    A[Sensor Sequence] --> B[Forward Diffusion]
    B --> C[Noisy Representation]
    C --> D[Diffusion Transformer]
    D --> E[Reverse Denoising]
    E --> F[Generated or Reconstructed Sequence]
```

#### Primary Functions

- Synthetic sensor sequence generation.
- Learning temporal sensor distributions.
- Noise reduction for temporal analysis.
- Supporting data augmentation experiments.
- Supporting degradation-pattern identification.

The generated samples represent additional temporal sensor windows rather than complete synthetic equipment lifecycles.

---

### 3. Intelligent Temporal Routing

Equipment degradation may exhibit gradual trends, irregular fluctuations or combinations of different temporal patterns.

A single fixed temporal window may not adequately represent every degradation sequence.

The proposed intelligent routing mechanism uses a gradualness-based scoring strategy to investigate adaptive temporal processing.

```mermaid
flowchart TD
    A[Temporal Sensor Sequence] --> B[Gradualness Analysis]
    B --> C{Routing Decision}

    C -->|Lower Gradualness| D[Short Temporal Branch]
    C -->|Higher Gradualness| E[Long Temporal Branch]
    C -->|Intermediate or Undefined| F[Both Branches]

    D --> G[Short TFT]
    E --> H[Long TFT]

    F --> G
    F --> H
```

| Temporal Branch | Purpose |
|---|---|
| Short Window | Analyse recent sensor behaviour and shorter temporal dependencies |
| Long Window | Analyse extended degradation patterns |
| Combined Branch | Utilise both temporal representations |

The current implementation uses 15-cycle and 30-cycle windows, with routing thresholds estimated from training data.

---

### 4. Temporal Fusion Transformer

The Temporal Fusion Transformer is responsible for predicting the Remaining Useful Life of equipment.

The implementation uses an encoder-based adaptation of TFT designed for single-target RUL regression.

```mermaid
flowchart TD
    A[Multivariate Sensor Input] --> B[Variable Selection Network]
    B --> C[LSTM Encoder]
    C --> D[Gated Residual Processing]
    D --> E[Interpretable Multi-Head Attention]
    E --> F[Gating and Normalisation]
    F --> G[Regression Head]
    G --> H[RUL Prediction]
```

#### Core Components

| Component | Function |
|---|---|
| Variable Selection Network | Learns the relative importance of input sensor features |
| Gated Residual Network | Supports nonlinear transformation and controlled information flow |
| LSTM Encoder | Captures sequential temporal dependencies |
| Multi-Head Attention | Identifies relevant historical time steps |
| Gating Mechanism | Controls the contribution of learned representations |
| Regression Head | Estimates the Remaining Useful Life |

The short-window and long-window TFT models are trained independently to investigate complementary temporal representations.

---

### 5. Prediction Fusion

The prediction fusion mechanism combines temporal branch outputs according to the routing decision.

For sequences assigned to both branches:

$$
\widehat{RUL} = w_s \widehat{RUL}_s + w_l \widehat{RUL}_l
$$

Where:

- $w_s$ represents the short-window prediction weight.
- $w_l$ represents the long-window prediction weight.
- The fusion weights are estimated using validation data.

For sequences assigned exclusively to one branch, the corresponding prediction is used directly.

---

## 📊 Datasets and Experimental Framework

The framework is intended to support predictive maintenance research across different industrial sensor datasets.

The current experimental implementation uses the **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** benchmark, which contains multivariate aircraft engine degradation trajectories under different operating conditions and fault modes.

Additional industrial IoT dataset integration is part of the ongoing research.

### Experimental Configurations

| Experiment | Description |
|---|---|
| Real-Only Training | TFT models trained using original sensor sequences |
| Diffusion-Augmented Training | TFT models trained using original and synthetic sensor sequences |
| Short-Window Prediction | Prediction using shorter temporal histories |
| Long-Window Prediction | Prediction using extended temporal histories |
| Equal-Average Fusion | Combination of both predictions with equal weights |
| Intelligent Routed Prediction | Adaptive branch selection and validation-based fusion |

This experimental framework allows comparative analysis of synthetic augmentation, temporal window selection and adaptive prediction fusion.

---

## 📈 Experimental Evaluation

Model performance is evaluated using established regression and prognostic metrics.

| Metric | Purpose |
|---|---|
| Mean Absolute Error (MAE) | Measures average absolute prediction error |
| Root Mean Squared Error (RMSE) | Measures prediction error with greater emphasis on larger deviations |
| NASA-Style Score | Penalises asymmetric early and late RUL prediction errors |

### Current Experimental Progress

| Parameter | Current Progress |
|---|---:|
| Benchmark subsets evaluated | 2 |
| Full TFT models trained | 8 |
| Generated synthetic sequences | 1,000 |
| Original training windows | 50,889 |
| Evaluated test equipment records | 359 |
| Temporal branches | 2 |

### Preliminary Benchmark Results

| Dataset | Model | MAE | RMSE |
|---|---|---:|---:|
| FD001 | Short TFT | 13.84 | 18.51 |
| FD001 | Long TFT | 8.62 | 12.07 |
| FD001 | Routed Hybrid TFT | **8.45** | **12.02** |
| FD002 | Short TFT | 12.62 | 16.32 |
| FD002 | Long TFT | **9.97** | **13.35** |
| FD002 | Routed Hybrid TFT | 10.43 | 14.22 |

The above results correspond to the current real-only training experiments using capped RUL targets.

### Comparative Analysis

The initial experiments investigate the effectiveness of diffusion-based synthetic augmentation and adaptive temporal routing.

Preliminary observations indicate that:

- Temporal window length influences prediction performance.
- Longer temporal histories provide useful degradation information in the evaluated benchmarks.
- Adaptive routing achieves marginal improvements in selected experimental settings.
- Synthetic augmentation produces mixed performance improvements across different temporal branches.

Further training, optimisation and synthetic-data provenance verification are required before drawing definitive conclusions regarding architectural superiority.

### Experimental Evidence

Detailed evaluation metrics, checkpoints, training histories and prediction artifacts are available in the repository.

- [Model evaluation results](outputs/tft/)
- [Diffusion experiment artifacts](outputs/diffusion_joint/)
- [Temporal routing results](outputs/diffusion_joint/routing/)

---

## 📉 Research Visualisations

### Diffusion-Based Sensor Analysis

| Experiment I | Experiment II |
|---|---|
| ![Diffusion Analysis I](outputs/diffusion_joint/FD001_diffusion_output.png) | ![Diffusion Analysis II](outputs/diffusion_joint/FD002_diffusion_output.png) |

### Intelligent Temporal Routing

| Experiment I | Experiment II |
|---|---|
| ![Temporal Routing I](outputs/diffusion_joint/routing/FD001/routing_distribution.png) | ![Temporal Routing II](outputs/diffusion_joint/routing/FD002/routing_distribution.png) |

### Dual-Window Temporal Analysis

| Experiment I | Experiment II |
|---|---|
| ![Dual Window I](outputs/diffusion_joint/dual_window/FD001_dual_window_visualization.png) | ![Dual Window II](outputs/diffusion_joint/dual_window/FD002_dual_window_visualization.png) |

The visualisations above are generated from the current experimental pipeline.

---

## 🧠 Explainable Artificial Intelligence

Interpretability is an important component of predictive maintenance, particularly when model outputs are used to support maintenance decisions.

PrognosAI provides:

- Sensor variable-selection importance.
- Temporal attention visualisation.
- Individual temporal branch predictions.
- Prediction fusion analysis.
- Actual versus predicted RUL comparison.
- Prediction error distributions.
- Model training and validation analysis.

These visualisations help researchers understand model behaviour and investigate the contribution of sensor features and historical observations.

Model importance and attention weights should not be interpreted as direct evidence of physical failure causation.

---

## 🖥️ PrognosAI Dashboard

The application provides two complementary workspaces designed for equipment operators and researchers.

### Operator Workspace

Designed to simplify equipment monitoring and maintenance-related decision-making.

- Equipment health overview.
- Individual equipment records.
- Interactive sensor monitoring.
- Remaining Useful Life estimation.
- Equipment maintenance priorities.
- In-app notifications.
- Equipment search and filtering.

### Research Workspace

Designed for detailed machine learning experimentation and analytical interpretation.

- Dataset management.
- Preprocessing analysis.
- Diffusion model visualisations.
- Intelligent temporal routing analysis.
- Short-window and long-window TFT analysis.
- Model performance comparison.
- Synthetic augmentation experiments.
- Training and validation loss visualisation.
- Sensor variable importance.
- Temporal attention analysis.

### Sensor Reference and Glossary

An integrated educational reference provides sensor descriptions, physical measurement meanings, units, equipment diagrams and explanations of temporal sensor sequences.

---

## 🔧 Maintenance Decision Support

PrognosAI translates model-generated RUL estimates into equipment maintenance priorities.

| Equipment Status | Interpretation |
|---|---|
| 🟢 Healthy | Equipment has a comparatively higher estimated remaining life |
| 🟡 Attention Required | Equipment may require inspection or maintenance planning |
| 🔴 Critical | Equipment has a comparatively low estimated remaining life |
| ⚪ Not Evaluated | No model prediction is currently available |

Maintenance classifications are based on configurable research-demo thresholds and are intended for decision support rather than autonomous safety-critical maintenance decisions.

---

## 🔌 Backend and Application Architecture

```mermaid
flowchart LR
    A[React Frontend] --> B[REST API]
    B --> C[FastAPI Backend]

    C --> D[Dataset Services]
    C --> E[Research Services]
    C --> F[Prediction Services]
    C --> G[Maintenance Services]

    D --> H[Sensor Data]
    E --> I[Research Artifacts]
    F --> J[Trained ML Models]
    G --> K[Equipment Health Results]
```

The backend provides modular services for dataset access, preprocessing results, model inference, research visualisations and maintenance-related information.

### Major API Services

| API | Purpose |
|---|---|
| `/api/v1/datasets` | Dataset discovery and information |
| `/api/v1/engines` | Equipment records |
| `/api/v1/sensor-readings` | Sensor history and statistics |
| `/api/v1/preprocessing` | Preprocessing information |
| `/api/v1/diffusion` | Diffusion experiment results |
| `/api/v1/routing` | Temporal routing analysis |
| `/api/v1/models` | Available trained models |
| `/api/v1/predict` | Remaining Useful Life prediction |
| `/api/v1/metrics` | Model evaluation |
| `/api/v1/tft/explainability` | Model interpretation |
| `/api/v1/fleet-health` | Equipment health overview |
| `/api/v1/maintenance` | Maintenance priorities |
| `/api/v1/notifications` | Maintenance-related notifications |

Interactive API documentation is available through FastAPI Swagger UI.

---

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, TypeScript |
| Machine Learning | PyTorch, NumPy, pandas |
| Generative Modelling | Diffusion Transformer |
| Temporal Prediction | Temporal Fusion Transformer |
| Research and Visualisation | Jupyter Notebook, Matplotlib |
| Backend | FastAPI, Uvicorn, REST APIs |
| Frontend | React, Vite, Tailwind CSS |
| Interactive Charts | Recharts |
| Icons | Lucide |
| Data and Model Storage | TXT, NPZ, JSON, PyTorch checkpoints |
| Version Control | Git, GitHub, Git LFS |

---

## 📁 Repository Structure

```text
PrognosAI/
│
├── backend/
│   ├── main.py
│   └── services/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_preprocess.ipynb
│   ├── 02_preprocess_fd002.ipynb
│   └── 03_diffusion_setup.ipynb
│
├── src/
│   ├── diffusion_experiment/
│   │   ├── diffusion_core.py
│   │   ├── diffusion_rul.py
│   │   ├── pdm_utils.py
│   │   ├── train_diffusion.py
│   │   └── route_existing.py
│   │
│   └── tft_experiment/
│       ├── tft_model.py
│       ├── tft_dataset.py
│       ├── train_tft.py
│       ├── evaluate_tft.py
│       └── check_tft_data.py
│
├── outputs/
│   ├── diffusion_fd001/
│   ├── diffusion_joint/
│   └── tft/
│
├── frontend/
│   └── Predictive Maintenance Dashboard/
│       ├── public/
│       ├── src/
│       └── package.json
│
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or compatible version
- Node.js compatible with the frontend's Vite version
- npm / pnpm
- Git and Git LFS

### Clone the Repository

```bash
git lfs install

git clone https://github.com/Bhumi191/Predictive-Maintenance-of-Industrial-Equipment-using-Hybrid-Architecture-Diffusion-and-TFT.git

cd Predictive-Maintenance-of-Industrial-Equipment-using-Hybrid-Architecture-Diffusion-and-TFT

git lfs pull
```

### Backend Setup

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the core dependencies:

```bash
pip install torch numpy pandas matplotlib fastapi "uvicorn[standard]" python-multipart
```

Start the backend server:

```bash
python -m uvicorn backend.main:app --reload
```

### Frontend Setup

Open a separate terminal:

```bash
cd "frontend/Predictive Maintenance Dashboard"

npx --yes pnpm install

npx --yes pnpm run dev
```

### Application Access

| Service | URL |
|---|---|
| PrognosAI Dashboard | http://localhost:8443 |
| Backend Server | http://127.0.0.1:8000 |
| API Documentation | http://127.0.0.1:8000/docs |

Use the frontend URL displayed by Vite if the configured port differs.

Saved experimental models and results are included in the repository. Retraining is not required to demonstrate the current application.

The setup instructions reflect the development environment; a fully locked Python dependency specification and fresh-clone installation test remain pending.

---

## 💡 Research Contributions

The project investigates the integration of multiple machine learning and software engineering approaches into a unified predictive maintenance framework.

- **Hybrid Diffusion–TFT Architecture:** Integration of generative modelling with temporal deep learning for RUL estimation.

- **Intelligent Temporal Routing:** Adaptive temporal processing based on degradation-pattern characteristics.

- **Dual-Window Prediction:** Independent temporal models for short-term and long-term sensor analysis.

- **Synthetic Data Augmentation:** Investigation of diffusion-generated sensor sequences for model training.

- **Adaptive Prediction Fusion:** Validation-based combination of complementary temporal predictions.

- **Explainable Predictive Analytics:** Investigation of sensor relevance and temporal dependencies.

- **Full-Stack Integration:** Translation of machine learning experiments into an interactive maintenance decision-support platform.

These contributions represent the project's implemented research directions. Formal novelty and generalisability require further experimental and literature-based validation.

---

## 🔮 Future Scope

- Integration of additional industrial equipment datasets.
- Real-time IoT sensor integration.
- Automated maintenance scheduling.
- Scalable industrial deployment.

---

## 📌 Project Status

The project is currently under active research and development.

The core hybrid architecture, preliminary model training, experimental evaluation, backend services and frontend dashboard have been implemented.

Further optimisation, additional dataset evaluation, reproducibility testing and research validation are ongoing.

---

## 👥 Project Team

**Major Project — CSE27-294**

Department of Computer Science and Engineering  
Graphic Era Hill University


---

## 📚 Research References

- [Denoising Diffusion Probabilistic Models — Ho et al.](https://arxiv.org/abs/2006.11239)
- [Scalable Diffusion Models with Transformers — Peebles and Xie](https://arxiv.org/abs/2212.09748)
- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting — Lim et al.](https://arxiv.org/abs/1912.09363)
- NASA C-MAPSS — Aircraft Engine Run-to-Failure Simulation and Prognostics Benchmark.

Third-party datasets, illustrations and software dependencies remain subject to their respective licences and usage terms.

---

<div align="center">

# PrognosAI

### Predict. Understand. Maintain.

*An intelligent approach to equipment reliability and predictive maintenance.*

**Graphic Era Hill University**

</div>
