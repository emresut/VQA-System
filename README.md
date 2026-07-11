# 🎥 Video Question Answering System for Nature Videos

A deep learning based Video Question Answering (VideoQA) system that analyzes videos containing natural environments and answers user questions in natural language.

The system performs multi-label video classification together with temporal analysis and allows users to ask questions about the detected natural elements through an embedding-based Natural Language Processing (NLP) module.

---

# Project Objective

The objective of this project is to analyze aerial videos and identify natural elements such as:

- 🌲 Forest
- 💧 Water
- 🪨 Rocky Area
- 🌱 Soil

Unlike conventional image classification systems, this project also determines **when** these natural elements appear in the video and enables users to query the results using natural language.

Example questions include:

- Is there water in the video?
- Which natural element is dominant?
- What is the percentage distribution of natural elements?
- In which part of the video does the forest appear?
- Which natural element appears first?
- Does water appear before the forest?

---

# System Architecture

```text
Drone Video
      │
      ▼
Frame Extraction (32 Frames)
      │
      ▼
ResNet18 Feature Extraction
      │
      ▼
Temporal Attention Network
      │
      ▼
Multi-label Classification
      │
      ▼
Video Analysis Results
      │
      ▼
Sentence Transformer Based NLP
      │
      ▼
Natural Language Answer
```

---

# Technologies

## Deep Learning

- Python
- PyTorch
- Torchvision
- NumPy

## Natural Language Processing

- Sentence Transformers
- paraphrase-multilingual-MiniLM-L12-v2
- Cosine Similarity

## Backend

- Flask
- Flask-CORS

## Frontend

- React.js

---

# Dataset Structure

```
dataset/
│
├── train_dataset/
│   ├── videos/
│   ├── frames/
│   └── train_metadata.json
│
├── validation_dataset/
|   ├── videos/
│   ├── frames/
│   └── val_metadata.json
│
└── test_dataset/
    ├── videos/
    ├── frames/
    └── test_metadata.json
```

Each video is sampled into **32 equally spaced frames** before being processed by the neural network.

The project performs **multi-label classification**, meaning a single video may contain multiple natural elements simultaneously.

---

# Model Architecture

The proposed model consists of three main stages.

### 1. Feature Extraction

A pretrained **ResNet18** backbone extracts spatial features from every frame.

### 2. Temporal Attention

An attention mechanism learns which frames are more informative and assigns higher importance to them.

### 3. Multi-label Classification

The weighted temporal representation is passed through a classifier to predict the probability of each natural element independently.

Predicted classes:

- Forest
- Water
- Rocky Area
- Soil

---

# Natural Language Processing

Instead of rule-based question matching, the project employs an **embedding-based NLP approach**.

User questions are encoded using

> Sentence Transformer (paraphrase-multilingual-MiniLM-L12-v2)

and compared with predefined intent examples using cosine similarity.

Supported intents:

- Presence
- Dominant
- Percentages
- Time Range
- Sequence
- Order Compare

Example:

```
Question:
Söyler misin doğl unsrları sırasıyla videoda?

Answer:
Su → Ormanlık Alan → Topraklık Alan → Taşlık Alan
```

Even with minor spelling mistakes or different word ordering, the system can infer the intended meaning.

---

# Web Interface

The project includes a simple web interface developed using **React** and **Flask**.

Features:

- Upload custom drone videos
- Select predefined sample videos
- Preview selected videos
- Ask questions in natural language
- Display generated answers instantly

---

# Evaluation

Since the project performs **multi-label classification**, traditional accuracy alone is insufficient.

The model is evaluated using several multi-label classification and distribution-based metrics:

- Micro-F1 Score
- Macro-F1 Score
- Example-based F1 Score
- Hamming Loss
- Subset Accuracy
- Overlap (Intersection Score)
- Cosine Similarity
- Total Variation Distance (TVD)
- Kullback–Leibler Divergence (KL)

Example evaluation results:

Micro-F1            : 0.7778
Macro-F1            : 0.8429
Example-based F1    : 0.7000
Hamming Loss        : 0.1000
Subset Accuracy     : 0.7000
Overlap             : 0.7829
Cosine Similarity   : 0.9242
TVD                 : 0.2171
KL Divergence       : 0.2885

---

# Conclusion

This project presents an end-to-end Video Question Answering (VideoQA) system for videos by combining multi-label video classification, temporal attention, and embedding-based natural language understanding.

Unlike conventional classification systems, the proposed approach not only identifies multiple natural elements within a video but also enables users to query temporal and semantic information through natural language. The integration of Sentence Transformer-based NLP allows the system to understand flexible user queries, including variations in wording and minor spelling mistakes.

Overall, the project demonstrates how computer vision and natural language processing can be integrated into an explainable and user-friendly decision support system for aerial video analysis.