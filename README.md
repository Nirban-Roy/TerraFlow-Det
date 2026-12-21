<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b2e6f,50:0e7490,100:10b981&height=180&section=header&text=TerraFlow-Det&fontColor=ffffff&fontSize=42&fontAlignY=35&desc=Flow%20matching%20obstacle%20detection%20for%20off-road%20scenes&descAlignY=58" alt="TerraFlow-Det" />

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/DINOv2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![Kaggle](https://img.shields.io/badge/Kaggle-FFCB2F?style=for-the-badge&logo=kaggle&logoColor=white)

**[🚀 Live website](https://nirban-roy.github.io/TerraFlow-Det/)**

</div>

A camera based obstacle detector for off-road scenes that also sets how careful to be about missing an obstacle.

## ✨ Features

| | |
|---|---|
| 🌲 **Off-road obstacles** | Poles, vehicles, logs, rocks, people, signs and more |
| 🧭 **Flow matching** | Rough boxes move onto objects in 4 small steps |
| 🌱 **Terrain aware** | The type of ground guides every step |
| 🛡️ **SafeTerrain** | Picks the score threshold from a requested miss rate |
| ⚖️ **Fair comparison** | Against 10 well known detectors |
| 🌍 **Transfer tests** | RELLIS-3D and GOOSE |

## 🔄 How it works

```mermaid
flowchart LR
    A(["Camera<br/>image"]):::input --> B["DINOv2<br/>with LoRA"]:::process
    B --> C["Two scale<br/>features"]:::process
    C --> D["Dense<br/>proposals"]:::process
    C --> E[/"Terrain<br/>vector"/]:::data
    D --> F["Flow matching<br/>decoder"]:::process
    E --> F
    F --> G["SafeTerrain<br/>threshold"]:::safe
    H[/"Calibration<br/>frames"/]:::data --> G
    G --> I(["Obstacle<br/>boxes"]):::output
    classDef input fill:#4B1D6B,stroke:#26093F,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef process fill:#8E2F8F,stroke:#4B1D6B,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef data fill:#0F766E,stroke:#06403C,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef safe fill:#D6457F,stroke:#8A1F4C,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef output fill:#C2562F,stroke:#6E2A12,color:#FFFFFF,stroke-width:2px,font-weight:bold
```

## ▶️ Run it

You need a web browser and a free [Kaggle](https://www.kaggle.com) account, which gives you a GPU.

**[⬇ Download the code as ZIP](https://github.com/Nirban-Roy/TerraFlow-Det/archive/refs/heads/main.zip)**

### Main model

<img src="figures/run-main-model.svg" alt="1. Get the code: press &lt;&gt; Code ▾ and then Download ZIP. Unzip it. 2. Log in to kaggle.com, press + Create then New Notebook. 3. File → Import Notebook → main_model/terraflow_det/terraflow-det-final-main.ipynb 4. + Add Input → arbazdevhive/rugd-dataset and arbazdevhive/rugd-mask 5. Session options: GPU T4 x2 and Internet on 6. Save Version → Save &amp; Run All (Commit) → Save 7. From the Output tab, download results/ckpt.pt and rugd_boxes.json." width="640">

### Comparison models

<img src="figures/run-comparison.svg" alt="1. New Notebook → Import Notebook → comparison/terraflow-det-final-compare.ipynb 2. Same inputs and settings, then Save &amp; Run All (Commit)" width="640">

### Transfer tests

<img src="figures/run-transfer.svg" alt="1. + Create → New Dataset → upload ckpt.pt and rugd_boxes.json, name it terraflow-files 2. GOOSE: import competitor/goose/terraflow-det-goose.ipynb, add terraflow-files, run. 3. RELLIS-3D: import competitor/rellis-3d/terraflow-det-rellis-3d.ipynb, add terraflow-files and aryashekhar13/rellis-3d-offroad-nav-mirror, run." width="640">

### SafeTerrain

<img src="figures/run-safeterrain.svg" alt="1. + Create → New Dataset → upload the ZIP, name it terraflow-code 2. New notebook with terraflow-code, terraflow-files and both RUGD datasets, GPU and internet on. 3. Run this line in a cell:" width="640">

```python
!python $(find /kaggle/input -name safeterrain.py)
```

The trained checkpoint is not stored here because of its size. Your own run creates it. Results of a new run can differ slightly.

## 🗂️ Directory structure

```text
TerraFlow-Det/
├── comparison/
│   ├── results/
│   └── terraflow-det-final-compare.ipynb
├── competitor/
│   ├── goose/
│   │   ├── figures/
│   │   ├── results/
│   │   └── terraflow-det-goose.ipynb
│   └── rellis-3d/
│       ├── figures/
│       ├── results/
│       └── terraflow-det-rellis-3d.ipynb
├── figures/
├── main_model/
│   ├── safeterrain/
│   │   ├── figures/
│   │   ├── results/
│   │   └── safeterrain.py
│   └── terraflow_det/
│       ├── figures/
│       ├── results/
│       └── terraflow-det-final-main.ipynb
└── index.html
```

<div align="center">

Made by **[Nirban Roy](http://www.nirbanroy.com)**

</div>
