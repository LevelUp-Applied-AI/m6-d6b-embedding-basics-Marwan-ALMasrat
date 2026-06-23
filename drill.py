"""
Module 6 Week B — Core Skills Drill: Embedding Basics
"""

import numpy as np


def load_glove(filepath):
    embeddings = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            word = parts[0]
            vector = np.array(parts[1:], dtype=np.float32)
            embeddings[word] = vector
    return embeddings


def cosine_similarity(vec1, vec2):
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def nearest_neighbors(word, embeddings, n=5):
    if word not in embeddings:
        return []
    query_vec = embeddings[word]
    scores = [
        (w, cosine_similarity(query_vec, vec))
        for w, vec in embeddings.items()
        if w != word
    ]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:n]


if __name__ == "__main__":
    glove = load_glove("data/glove_50k_50d.txt")
    if glove:
        print(f"Loaded {len(glove)} word vectors")

        sim = cosine_similarity(glove.get("king", np.zeros(50)),
                                glove.get("queen", np.zeros(50)))
        print(f"cosine('king', 'queen') = {sim:.4f}")

        sim2 = cosine_similarity(glove.get("king", np.zeros(50)),
                                 glove.get("banana", np.zeros(50)))
        print(f"cosine('king', 'banana') = {sim2:.4f}")

        neighbors = nearest_neighbors("king", glove, n=5)
        print(f"Nearest to 'king': {neighbors}")