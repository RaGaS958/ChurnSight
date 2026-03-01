<div align="center">

<!-- Animated 3D Title Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=venom&height=280&color=gradient&customColorList=6,12,20&text=ChurnSight&fontSize=90&fontColor=63b3ed&desc=Bank%20Customer%20Churn%20Intelligence%20Platform&descSize=20&descAlignY=75&animation=fadeIn&fontAlignY=45&stroke=9f7aea&strokeWidth=2" />

<br/>

<!-- Live Status Badges -->
<a href="https://churnsight11.streamlit.app/">
  <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-churnsight11.streamlit.app-63b3ed?style=for-the-badge&labelColor=0d1b2a&color=3182ce" />
</a>

<br/><br/>

<a href="https://hub.docker.com/r/ragas111/churnsight">
  <img src="https://img.shields.io/badge/Docker-ragas111%2Fchurnsight-2496ED?style=for-the-badge&logo=docker&logoColor=white&labelColor=0d1b2a" />
</a>
&nbsp;
<img src="https://img.shields.io/badge/TensorFlow-2.20.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Streamlit-1.54.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0d1b2a" />

<br/><br/>

<img src="https://img.shields.io/badge/Val_Accuracy-87.23%25-48bb78?style=flat-square&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Train_Accuracy-85.68%25-63b3ed?style=flat-square&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Dataset-10%2C000_Customers-9f7aea?style=flat-square&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Churn_Rate-20.37%25-fc8181?style=flat-square&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Parameters-5%2C453-f6ad55?style=flat-square&labelColor=0d1b2a" />

</div>

---

<!-- Animated Wave Divider -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=6,12&height=2" />

<br/>

## 🧭 Table of Contents

<div align="center">

| | Section |
|:---:|:---|
| 🎯 | [Overview](#-overview) |
| 🧠 | [Neural Network Architecture](#-neural-network-architecture) |
| 📊 | [Model Analytics & Performance](#-model-analytics--performance) |
| 🗂️ | [Dataset Insights](#️-dataset-insights) |
| 🖥️ | [Application Pages](#️-application-pages) |
| ⚡ | [Quick Start](#-quick-start) |
| 🐳 | [Docker Deployment](#-docker-deployment) |
| ☁️ | [Cloud Deployment](#️-cloud-deployment) |
| 🛠️ | [Tech Stack](#️-tech-stack) |

</div>

---

## 🎯 Overview

<div align="center">

```
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║   "Predict who's leaving before they leave."                        ║
║                                                                      ║
║   ChurnSight is a production-grade deep learning application         ║
║   that uses an Artificial Neural Network to predict whether a        ║
║   bank customer will churn, enabling proactive retention             ║
║   strategies with 87.23% validation accuracy.                        ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
```

</div>

> Built with **TensorFlow/Keras**, wrapped in a **glassmorphism Streamlit UI**, and deployed as a **Docker container** — ChurnSight combines deep learning intelligence with production-ready engineering.

<br/>

---

## 🧠 Neural Network Architecture

<div align="center">

```
                    ┌─────────────────────────────────────────┐
                    │           INPUT LAYER (11 features)      │
                    │  CreditScore · Age · Tenure · Balance    │
                    │  NumProducts · HasCrCard · IsActive      │
                    │  EstSalary · Geo_DE · Geo_ES · Gender_M  │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
                    ┌─────────────────────────────────────────┐
                    │      DENSE LAYER 1  —  72 Neurons        │
                    │         Activation: ReLU                 │
                    │         Params: 864                      │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
                    ┌─────────────────────────────────────────┐
                    │        DROPOUT LAYER  —  40%             │
                    │     (Regularization, anti-overfit)       │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
                    ┌─────────────────────────────────────────┐
                    │      DENSE LAYER 2  —  62 Neurons        │
                    │         Activation: ReLU                 │
                    │         Params: 4,526                    │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
                    ┌─────────────────────────────────────────┐
                    │        DROPOUT LAYER  —  30%             │
                    │     (Regularization, anti-overfit)       │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
                    ┌─────────────────────────────────────────┐
                    │       OUTPUT LAYER  —  1 Neuron          │
                    │        Activation: Sigmoid               │
                    │          Params: 63                      │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
                         ┌─────────────────────────┐
                         │    P(Churn) ∈ [0, 1]     │
                         │   Threshold: 0.50        │
                         └─────────────────────────┘
```

</div>

### ⚙️ Training Configuration

| Hyperparameter | Value |
|:---|:---|
| **Optimizer** | Adam |
| **Learning Rate** | `0.0003` |
| **Loss Function** | Binary Cross-Entropy |
| **Epochs** | 150 |
| **Validation Split** | 20% |
| **Early Stopping** | `patience=20`, monitor=`val_loss` |
| **Total Parameters** | 5,453 (21.30 KB) |
| **Input Features** | 11 (after one-hot encoding) |

---

## 📊 Model Analytics & Performance

### 🎯 Accuracy Metrics

<div align="center">

```
  VALIDATION ACCURACY PROGRESSION (Selected Epochs)
  ────────────────────────────────────────────────────────────

  Epoch   1  │▓░░░░░░░░░░░░░░░░░░░░░░░░░░░│  79.59%
  Epoch  10  │▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░│  85.34%
  Epoch  25  │▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░│  87.86%
  Epoch  38  │▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░│  88.26%  ← BEST
  Epoch  57  │▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░│  87.86%
  Epoch  88  │▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░│  87.71%
  Epoch 150  │▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░│  87.00%
  ────────────────────────────────────────────────────────────
                           100%
```

</div>

### 📈 Full Metrics Summary

<div align="center">

| Metric | Train | Validation |
|:---|:---:|:---:|
| **Average Accuracy** | 85.68% | **87.23%** |
| **Best Accuracy** | 87.16% | **88.26%** |
| **Final Accuracy** | 86.45% | 87.00% |
| **Average Loss** | 0.3461 | **0.3301** |
| **Final Loss** | 0.3232 | 0.3246 |

</div>

> ℹ️ Notably, **validation accuracy exceeds training accuracy** throughout — a sign of strong generalization rather than overfitting, reinforced by the dual Dropout layers.

### 📉 Loss Curve ASCII Visualization

<div align="center">

```
  0.56 ┤╮
  0.50 ┤╰─╮
  0.44 ┤  ╰──╮         TRAIN LOSS
  0.40 ┤     ╰──╮
  0.37 ┤        ╰────╮
  0.35 ┤             ╰───────╮───────────── ─ ─ ─ ─
  0.32 ┤                     ╰──────────────────────  VAL LOSS
       └──────────────────────────────────────────────────
        1   20   40   60   80   100  120  140  150
                             EPOCHS
```

</div>

---

## 🗂️ Dataset Insights

<div align="center">

**Dataset: `Churn_Modelling.csv` — 10,000 European Bank Customers**

</div>

### 🌍 Churn Rate by Geography

<div align="center">

```
  France   │▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░│  16.2%
  Spain    │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░│  16.7%
  Germany  │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░│  32.4%  ⚠️ Highest

  Germany customers churn at nearly 2× the rate of other regions.
```

</div>

### ⚧ Churn Rate by Gender

<div align="center">

```
  Female   │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░│  25.1%  ⚠️ Higher
  Male     │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░│  16.5%
```

</div>

### 🛍️ Churn Rate by Number of Products

<div align="center">

```
  1 Product   │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░│  27.7%
  2 Products  │▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░│   7.6%  ✅ Lowest
  3 Products  │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓│  82.7%  🚨 Critical
  4 Products  │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓│ 100.0%  🚨 Critical
```

</div>

### 📋 Key Statistics

<div align="center">

| Feature | Mean | Min | Max | Std Dev |
|:---|:---:|:---:|:---:|:---:|
| **CreditScore** | 650.53 | 350 | 850 | 96.65 |
| **Age** | 38.92 | 18 | 92 | 10.49 |
| **Tenure** | 5.01 | 0 | 10 | 2.89 |
| **Balance** | $76,485 | $0 | $250,898 | $62,397 |
| **EstimatedSalary** | $100,090 | $12 | $199,992 | $57,510 |
| **NumOfProducts** | 1.53 | 1 | 4 | 0.58 |

</div>

### 🔗 Correlation with Churn (Top Features)

<div align="center">

```
  Age              │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░│  +0.285  (strongest)
  NumOfProducts    │▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░│  +0.051
  Balance          │▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░│  +0.119
  IsActiveMember   │◄░░░░░░░░░░░░░░░░░░░░░░░░░│  -0.156  (protective)
  CreditScore      │◄░░░░░░░░░░░░░░░░░░░░░░░░░│  -0.027
  Tenure           │◄░░░░░░░░░░░░░░░░░░░░░░░░░│  -0.014

  ◄ Negative = Protective against churn
  ▓ Positive = Risk factor for churn
```

</div>

---

## 🖥️ Application Pages

<div align="center">

### 🏠 Home Page
> Hero banner · Accuracy badges · Training curves · Churn distribution · Country/Gender/Product analytics

### 🔮 Prediction Page
> 11-feature input form · Real-time ANN inference · Animated result card · Risk gauge · Feature summary badges

### 📊 About & Analytics Page
> Architecture diagram · Correlation heatmap · Feature distributions · Full stats table · Model configuration

</div>

### 🔮 Input Features (Prediction Page)

| # | Feature | Type | Range / Options |
|:---|:---|:---|:---|
| 1 | **Credit Score** | Slider | 350 – 850 |
| 2 | **Age** | Slider | 18 – 92 |
| 3 | **Tenure** | Slider | 0 – 10 years |
| 4 | **Account Balance** | Number Input | $0 – $250,898 |
| 5 | **Number of Products** | Selectbox | 1, 2, 3, 4 |
| 6 | **Has Credit Card** | Radio | Yes / No |
| 7 | **Is Active Member** | Radio | Yes / No |
| 8 | **Estimated Salary** | Number Input | $11 – $199,992 |
| 9 | **Geography** | Selectbox | France / Spain / Germany |
| 10 | **Gender** | Selectbox | Female / Male |

> Feature engineering is applied automatically: Geography and Gender are one-hot encoded to match the trained model's exact column order.

---

## ⚡ Quick Start

### 1 · Clone & Install

```bash
git clone https://github.com/ragas111/churnsight.git
cd churnsight

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2 · Run

```bash
streamlit run main.py
```

Open **http://localhost:8501** in your browser.

### 📁 Required Files

```
churnsight/
├── main.py                  ← Streamlit application
├── ann_model.h5             ← Trained Keras ANN model
├── scaler.pkl               ← Fitted StandardScaler (joblib)
├── columns.pkl              ← Feature column order (joblib)
├── Churn_Modelling.csv      ← Dataset (for analytics page)
├── requirements.txt
└── Dockerfile
```

---

## 🐳 Docker Deployment

<div align="center">

<img src="https://img.shields.io/badge/Docker_Hub-ragas111%2Fchurnsight-2496ED?style=for-the-badge&logo=docker&logoColor=white&labelColor=0d1b2a" />

</div>

### Pull & Run (Fastest Method)

```bash
# Pull the image
docker pull ragas111/churnsight

# Run the container
docker run -p 8501:8501 ragas111/churnsight
```

Open **http://localhost:8501**

### Pull by Digest (Exact Version)

```bash
docker pull ragas111/churnsight@sha256:85ba339bc6bfd60a1abf1c118da9f8b085a370bec4d418bf6908b35bf80d5ef3
```

### Build Locally

```bash
docker build -t churnsight .
docker run -p 8501:8501 churnsight
```

### Dockerfile Overview

```dockerfile
FROM python:3.11-slim          # Lightweight base

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt   # Cached layer

COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "main.py",
     "--server.port=8501",
     "--server.address=0.0.0.0"]
```

### Docker Image Details

<div align="center">

| Property | Value |
|:---|:---|
| **Registry** | Docker Hub |
| **Image** | `ragas111/churnsight` |
| **Base** | `python:3.11-slim` |
| **Exposed Port** | `8501` |
| **Digest** | `sha256:85ba339b...80d5ef3` |

</div>

---

## ☁️ Cloud Deployment

<div align="center">

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://churnsight11.streamlit.app/)

<br/>

**🌐 Live App → [churnsight11.streamlit.app](https://churnsight11.streamlit.app/)**

</div>

### Streamlit Community Cloud

```
1. Fork this repository
2. Go to share.streamlit.io
3. Connect your GitHub repo
4. Set main file: main.py
5. Deploy ✅
```

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology | Version |
|:---|:---|:---:|
| **Deep Learning** | TensorFlow / Keras | 2.20.0 / 3.13.2 |
| **UI Framework** | Streamlit | 1.54.0 |
| **Data Processing** | Pandas, NumPy | 2.3.3 / 2.4.2 |
| **Visualizations** | Plotly | 6.5.2 |
| **ML Utilities** | Scikit-learn | 1.8.0 |
| **Model Persistence** | Joblib, h5py | 1.5.3 / 3.15.1 |
| **Containerization** | Docker | — |
| **Language** | Python | 3.11 |

</div>

---

<div align="center">

<!-- Animated Footer Wave -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,12,20&height=120&section=footer&text=ChurnSight&fontSize=28&fontColor=63b3ed&animation=fadeIn&fontAlignY=65" />

<br/>

<img src="https://img.shields.io/badge/Built_with-TensorFlow_+_Streamlit-FF4B4B?style=flat-square&logo=tensorflow&logoColor=white&labelColor=0d1b2a" />
&nbsp;
<img src="https://img.shields.io/badge/Deployed_on-Streamlit_Cloud_+_Docker-2496ED?style=flat-square&logo=docker&logoColor=white&labelColor=0d1b2a" />

<br/><br/>

*"Retention starts with prediction."*

</div>
