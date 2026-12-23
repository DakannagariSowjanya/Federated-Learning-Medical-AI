# Federated Learning for Multimodal Medical AI

## Overview

This project implements a **Federated Learning framework for multimodal medical AI** using chest X-ray images and associated radiology reports.

The system simulates three independent hospital clients:

- Hospital A
- Hospital B
- Hospital C

Each hospital maintains its own local medical dataset and trains a local multimodal model. Instead of combining the hospital data for federated training, the trained local model parameters are aggregated using **Federated Averaging (FedAvg)** to create a global model.

The project also trains a **centralized model** using the combined hospital datasets for comparison.

The multimodal model combines:

- **Chest X-ray image features using EfficientNetV2-S**
- **Radiology report text features using BioMedBERT**
- **Cross-attention based multimodal fusion**
- **Multilabel disease classification**

---

# Problem Statement

Medical data is often distributed across different hospitals and healthcare institutions. Chest X-ray images and radiology reports contain valuable information for developing AI-based diagnostic systems, but directly combining medical data from multiple institutions can be difficult because of data ownership, privacy requirements, and distributed data storage.

This project explores a Federated Learning approach where multiple simulated hospitals train the same multimodal medical AI architecture using their own local datasets.

The local models are then aggregated using Federated Averaging to create a global model.

The project evaluates and compares:

- Individual hospital models
- A centralized model
- A Federated Averaging global model

---

# Objectives

- Build a multimodal medical AI model using chest X-ray images and radiology reports.
- Use **EfficientNetV2-S** for image feature extraction.
- Use **BioMedBERT** for medical text representation.
- Combine image and text representations using cross-attention.
- Simulate three hospitals as independent Federated Learning clients.
- Train a local model for each hospital.
- Aggregate local model parameters using FedAvg.
- Create and verify a global federated model.
- Train a centralized model using the combined dataset.
- Evaluate all models on a common test set.
- Compare local, centralized, and federated model performance.

---

# Dataset

The project uses the **Indiana University / OpenI chest X-ray dataset** together with associated radiology reports.

The data contains:

- Chest X-ray images
- Radiology report text
- Image identifiers
- Disease labels

The project uses four multilabel classification targets:

1. Normal
2. Cardiomegaly
3. Atelectasis
4. Pleural Effusion

The data is organized into three simulated hospital clients.

## Hospital Dataset Distribution

| Hospital | Training | Validation | Test |
|---|---:|---:|---:|
| Hospital A | 485 | 101 | 103 |
| Hospital B | 463 | 99 | 101 |
| Hospital C | 430 | 94 | 92 |
| **Total** | **1378** | **294** | **296** |

The notebook also verifies dataset structure, image availability, UID overlap, and train/validation/test separation.

The image collection used during the notebook verification contains **7,470 image files**.

Large original medical image datasets are not included in this GitHub repository because of their size.

---

# Multimodal Medical AI

A major component of this project is **multimodal fusion**.

Instead of using only chest X-ray images or only radiology reports, the model processes both modalities together.

```text
Chest X-ray Image              Radiology Report
       |                              |
       v                              v
EfficientNetV2-S                BioMedBERT
       |                              |
       v                              v
Image Features                  Text Features
       |                              |
       +-------------+----------------+
                     |
                     v
             Cross-Attention
                     |
                     v
          Multimodal Representation
                     |
                     v
             Classification Head
                     |
                     v
        Four Disease Predictions

#Model Architecture

                       INPUT DATA
                           |
             +-------------+-------------+
             |                           |
             v                           v
      Chest X-ray Image           Radiology Report
             |                           |
             v                           v
     EfficientNetV2-S              BioMedBERT
             |                           |
        1280 features               768 features
             |                           |
             v                           v
     Image Projection             Text Projection
             |                           |
             +-------------+-------------+
                           |
                           v
                  Cross-Attention
                    Fusion Block
                           |
                           v
                Multimodal Features
                           |
                           v
                    Classification
                           |
          +----------------+----------------+
          |                |                |
        Normal       Cardiomegaly      Atelectasis
                           |
                    Pleural Effusion
#PROJECT STRUCTURE
Federated_Medical_AI/
│
├── .venv/                          # Python virtual environment (local only)
│
├── Federated_Data/
│   │
│   ├── Hospital_A/
│   │   ├── reports.csv
│   │   ├── train/
│   │   │   └── reports.csv
│   │   ├── val/
│   │   │   └── reports.csv
│   │   └── test/
│   │       └── reports.csv
│   │
│   ├── Hospital_B/
│   │   ├── reports.csv
│   │   ├── hospital_B_final_results.csv
│   │   ├── train/
│   │   │   └── reports.csv
│   │   ├── val/
│   │   │   └── reports.csv
│   │   └── test/
│   │       └── reports.csv
│   │
│   ├── Hospital_C/
│   │   ├── reports.csv
│   │   ├── train/
│   │   │   └── reports.csv
│   │   ├── val/
│   │   │   └── reports.csv
│   │   └── test/
│   │       └── reports.csv
│   │
│   └── Global/
│       └── fedavg_global_model.pt  # Local model file, excluded from GitHub
│
├── app.py                          # Flask application and frontend
│
├── database.py                     # SQLite database operations
│
├── model.py                        # Multimodal model loading and inference
│
├── federated_learning.ipynb        # Federated learning implementation
│
├── predictions.db                  # Local SQLite database (ignored by Git)
│
├── README.md                       # Project documentation
│
├── .gitignore                      # Files excluded from GitHub
│
└── .gitattributes                  # Git LFS configuration
