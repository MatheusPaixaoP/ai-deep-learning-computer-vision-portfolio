# 🧬 Genetic Algorithms for TSP & Text Vector Space Projections (PCA)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Genetic Algorithms](https://img.shields.io/badge/Algorithm-Genetic_Algorithms-green?style=for-the-badge)
![NLP](https://img.shields.io/badge/Domain-NLP_%26_Vector_Space-purple?style=for-the-badge)
![PCA](https://img.shields.io/badge/PCA-Dimensionality_Reduction-orange?style=for-the-badge)

---

## 📌 Project Overview

This project explores **Heuristic Evolutionary Computation** and **High-Dimensional Vector Space Dimensionality Reduction**:

1. **Traveling Salesperson Problem (TSP) via Genetic Algorithms:** Optimizing an order-based chromosome representation across 100 randomly distributed coordinate cities over **10,000 generations** using Euclidean fitness, Order Crossover (OX), swap mutation, and elitism.
2. **Text Vector Space Projection (PCA):** Training skip-gram/CBOW word embeddings (**Word2Vec** and **FastText**) on a Portuguese sentence corpus, aggregating word vectors into sentence embeddings, and projecting high-dimensional representations into 2D visual space via Principal Component Analysis (PCA).

---

## 📊 Performance & Optimization Results

### 1. 📍 100-City Traveling Salesperson Optimization

| Generation Stage | Best Tour Distance | Optimization Gain | Visual Inspection |
| :--- | :---: | :---: | :---: |
| 🔴 **Initial Random Generation (Gen 0)** | **~4887.23** | Baseline | Complex chaotic crossing path |
| 🟢 **Optimized Generation (Gen 10,000)** | **~2840.80** | **+41.8% Distance Reduction** | Smooth converged path trajectory |

| Initial Random Tour | Optimized Tour (10,000 Generations) |
| :---: | :---: |
| ![Initial TSP Tour](./assets/initial_tsp_tour.png) | ![Optimized TSP Tour](./assets/optimized_tsp_tour.png) |

---

### 2. 🔤 Sentence Vector Space PCA Projections

Comparing high-dimensional semantic clustering of Word2Vec vs. FastText sentence embeddings projected onto 2D PCA space:

| Word2Vec PCA Projection | FastText PCA Projection |
| :---: | :---: |
| ![Word2Vec PCA](./assets/word2vec_pca_projection.png) | ![FastText PCA](./assets/fasttext_pca_projection.png) |

---

## 📁 Repository Structure

```text
01-genetic-algorithms-tsp-and-nlp-embeddings-pca/
├── README.md                                           <-- Project Technical Overview
├── assets/
│   ├── initial_tsp_tour.png                            <-- Initial Tour Plot
│   ├── optimized_tsp_tour.png                          <-- Final Optimized Tour Plot
│   ├── word2vec_pca_projection.png                     <-- Word2Vec PCA Scatter Plot
│   └── fasttext_pca_projection.png                     <-- FastText PCA Scatter Plot
├── notebooks/
│   └── genetic_algorithm_tsp_and_nlp_pca.ipynb        <-- Interactive Jupyter Notebook
└── src/
    ├── tsp_genetic_algorithm.py                        <-- Modular Genetic Algorithm Module
    └── word_embedding_pca.py                           <-- Word Embedding & PCA Module
```

---

## 🚀 How to Run

### 1. Execute Genetic Algorithm Optimization
```bash
python src/tsp_genetic_algorithm.py
```

### 2. Execute Word Embedding PCA Projections
```bash
python src/word_embedding_pca.py
```

---
**Author:** Matheus Paixão  
**LinkedIn:** [Matheus Paixão](https://www.linkedin.com/in/matheus-paix%C3%A3o-5803b321b/?locale=pt)  
**GitHub:** [@MatheusPaixaoP](https://github.com/MatheusPaixaoP)
