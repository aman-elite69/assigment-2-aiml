"""Q6: Word embeddings with a Skip-gram neural network (built from scratch with NumPy)."""
import re
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

np.random.seed(7)

# 1. Corpus (small, themed sentences so related words appear in similar contexts)
corpus = [
    "the king rules the kingdom with his queen",
    "the queen rules the kingdom with her king",
    "the prince is the son of the king and queen",
    "the princess is the daughter of the king and queen",
    "the man works in the city and the woman works in the city",
    "the king is a man and the queen is a woman",
    "the prince is a boy and the princess is a girl",
    "the dog chases the cat in the garden",
    "the cat chases the mouse in the garden",
    "the dog and the cat are animals living in the house",
    "the mouse is a small animal and the dog is a big animal",
    "the dog barks loudly and the cat meows softly",
    "i eat a red apple and a yellow banana every day",
    "she eats a sweet mango and a juicy orange every day",
    "the apple banana mango and orange are fresh fruits",
    "fruits like apple and banana are sweet and healthy",
    "the farmer grows apple and orange fruits in the garden",
    "the programmer writes python code on the computer",
    "the engineer writes java code on the laptop",
    "the computer and the laptop run python and java programs",
    "the programmer and the engineer test the code on the computer",
] * 5  # repeat so the network sees enough training pairs

# 2. Preprocessing: lowercase, tokenize, remove stop words
STOP = {"the", "a", "an", "is", "are", "and", "in", "of", "on", "with", "his", "her", "i", "she",
        "like", "every", "to", "it"}
sentences = [[w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP] for s in corpus]
print("Example processed sentence:", sentences[0])

# 3. Vocabulary
vocab = sorted({w for s in sentences for w in s})
w2i = {w: i for i, w in enumerate(vocab)}
V, D = len(vocab), 12
print(f"Vocabulary size: {V} | Embedding size: {D}")

# 4. Skip-gram training pairs (centre word -> context word, window = 2)
WINDOW = 2
centers, contexts = [], []
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - WINDOW), min(len(s), i + WINDOW + 1)):
            if i != j:
                centers.append(w2i[w]); contexts.append(w2i[s[j]])
centers, contexts = np.array(centers), np.array(contexts)
print("Training pairs:", len(centers))

# Network: one-hot input -> hidden layer W1 (the embeddings) -> softmax over vocabulary (W2)
W1 = np.random.randn(V, D) * 0.1
W2 = np.random.randn(D, V) * 0.1


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# 5. Train with mini-batch gradient descent
EPOCHS, LR, BATCH = 400, 1.0, 128
losses = []
for epoch in range(EPOCHS):
    idx = np.random.permutation(len(centers))
    total = 0
    for b in range(0, len(idx), BATCH):
        bi = idx[b:b + BATCH]
        c, t = centers[bi], contexts[bi]
        h = W1[c]                                   # (B, D)
        p = softmax(h @ W2)                         # (B, V)
        total += -np.log(p[np.arange(len(bi)), t] + 1e-9).sum()
        grad = p.copy()
        grad[np.arange(len(bi)), t] -= 1            # dLoss/dlogits
        grad /= len(bi)
        dW2 = h.T @ grad
        dh = grad @ W2.T
        W2 -= LR * dW2
        np.add.at(W1, c, -LR * dh)
    losses.append(total / len(centers))
    if epoch % 50 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch + 1:>3}/{EPOCHS}  loss = {losses[-1]:.4f}")

plt.figure(figsize=(6, 4))
plt.plot(losses); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training loss")
plt.savefig("outputs/q6_training_loss.png", dpi=150)
plt.show()

# 6-7. Embeddings = rows of W1
emb = W1
for w in ["king", "dog", "apple", "python"]:
    print(f"\nVector for '{w}':\n", emb[w2i[w]].round(3))


# 8. Cosine similarity
def most_similar(word, n=4):
    v = emb[w2i[word]]
    sims = emb @ v / (np.linalg.norm(emb, axis=1) * np.linalg.norm(v) + 1e-9)
    order = np.argsort(-sims)
    return [(vocab[i], round(float(sims[i]), 3)) for i in order if vocab[i] != word][:n]


print("\nMost similar words (cosine similarity):")
for w in ["king", "queen", "dog", "apple", "python", "computer"]:
    print(f"  {w:<9}->", most_similar(w))

# 9. Visualize with PCA
xy = PCA(n_components=2).fit_transform(emb)
groups = {"royal/people": {"king", "queen", "prince", "princess", "man", "woman", "boy", "girl", "son", "daughter"},
          "animals": {"dog", "cat", "mouse", "animal", "animals", "barks", "meows"},
          "fruits": {"apple", "banana", "mango", "orange", "fruits", "sweet", "juicy"},
          "tech": {"python", "java", "code", "computer", "laptop", "programmer", "engineer", "programs"}}
colors = {"royal/people": "red", "animals": "blue", "fruits": "green", "tech": "purple", "other": "gray"}
plt.figure(figsize=(11, 8))
for w, (x, y) in zip(vocab, xy):
    g = next((k for k, s in groups.items() if w in s), "other")
    plt.scatter(x, y, c=colors[g], s=40)
    plt.annotate(w, (x, y), fontsize=9, xytext=(3, 3), textcoords="offset points")
plt.title("Word embeddings (PCA, 2-D)")
plt.savefig("outputs/q6_embeddings_pca.png", dpi=150)
plt.show()

print("""
Analysis:
- Words used in similar contexts (king/queen, dog/cat, apple/banana) end up with similar vectors.
- The corpus is tiny and hand-written, so results are noisy. Real Word2Vec needs millions of words.
- A full softmax over the vocabulary is fine for ~60 words; large vocabularies use negative sampling.
- PCA shows only 2 of 12 dimensions, so some clusters overlap in the plot even if they differ in full space.
""")
