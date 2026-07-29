"""
Text Vector Space Projection using PCA (Word2Vec vs. FastText Embeddings)
Author: Matheus Paixão
Domain: Natural Language Processing & High-Dimensional Vector Visualization

Constructs Word2Vec and FastText skip-gram / CBOW embeddings for Portuguese sentence corpora,
averages word vectors into sentence embeddings, and projects high-dimensional vectors
into 2D space using Principal Component Analysis (PCA).
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from gensim.models import Word2Vec, FastText

# Corpus sentences in Portuguese
SENTENCES = [
    "Eu adoro a disciplina de tópicos de inteligencia artificial",
    "A pós graduação em inteligencia artificial aplicada é legal",
    "A criança está lendo um livro",
    "O menino folheia um livro na sala",
    "O cachorro está brincando no parque",
    "O cão corre feliz no gramado"
]


def preprocess_corpus(sentences):
    """Tokenizes and lowers corpus sentences."""
    return [s.lower().split() for s in sentences]


def compute_sentence_embedding(model, tokens, vector_size=50):
    """Averages word vectors to generate a sentence embedding vector."""
    vectors = [model.wv[w] for w in tokens if w in model.wv]
    if len(vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)


def train_and_project_embeddings():
    """Trains Word2Vec and FastText models, projects embeddings via PCA, and plots 2D graphs."""
    tokenized = preprocess_corpus(SENTENCES)
    
    # 1. Train Word2Vec Model
    model_w2v = Word2Vec(sentences=tokenized, vector_size=50, window=5, min_count=1, sg=0, seed=42)
    embeddings_w2v = np.array([compute_sentence_embedding(model_w2v, tokens) for tokens in tokenized])
    
    pca_w2v = PCA(n_components=2, random_state=42)
    embeddings_2d_w2v = pca_w2v.fit_transform(embeddings_w2v)
    
    # Plot Word2Vec PCA Projection
    plt.figure(figsize=(8, 6))
    for i, label in enumerate(["Sentence 1", "Sentence 2", "Sentence 3", "Sentence 4", "Sentence 5", "Sentence 6"]):
        x, y = embeddings_2d_w2v[i]
        plt.scatter(x, y, label=f"Sentence {i+1}")
        plt.text(x + 0.001, y + 0.001, f"Sentence {i+1}", fontsize=9, ha='left', va='bottom')
    
    plt.title("PCA Projection of Sentence Embeddings (Word2Vec)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("word2vec_pca_projection.png", dpi=150)
    plt.close()
    
    # 2. Train FastText Model
    model_ft = FastText(sentences=tokenized, vector_size=50, window=5, min_count=1, seed=42)
    embeddings_ft = np.array([compute_sentence_embedding(model_ft, tokens) for tokens in tokenized])
    
    pca_ft = PCA(n_components=2, random_state=42)
    embeddings_2d_ft = pca_ft.fit_transform(embeddings_ft)
    
    # Plot FastText PCA Projection
    plt.figure(figsize=(8, 6))
    for i in range(len(SENTENCES)):
        x, y = embeddings_2d_ft[i]
        plt.scatter(x, y)
        plt.text(x + 0.0001, y + 0.0001, f"Sentence {i+1}", fontsize=9, ha='left', va='bottom')
        
    plt.title("PCA Projection of Sentence Embeddings (FastText)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("fasttext_pca_projection.png", dpi=150)
    plt.close()
    
    print("[+] Word2Vec & FastText PCA Projections generated successfully!")


if __name__ == "__main__":
    train_and_project_embeddings()
