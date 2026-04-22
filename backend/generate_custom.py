import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import faiss
import fitz
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ----------------------------
# CONFIG
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 256
EMB_DIM = 128

HIGHLIGHT_DIR = "C:\\Users\\swapnil02\\PycharmProjects\\PythonProject\\Document_Search\\backend\\highlighted\\"

# ----------------------------
# GLOBAL STATE
# ----------------------------
VOCAB = {}
MODEL = None

TFIDF = None
TFIDF_MATRIX = None

FAISS_INDEX = None
CHUNKS = []
CHUNK_EMB = None

def process_corpus(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# =========================================================
# 1. VOCAB
# =========================================================
def build_vocab(texts):
    global VOCAB
    words = set()

    for t in texts:
        words.update(t.lower().split())

    VOCAB = {w: i + 1 for i, w in enumerate(words)}  # 0 = OOV


def encode(text):
    return [VOCAB.get(w, 0) for w in text.lower().split()]


def process_query(query):
    q = query.lower()

    # detect intent
    if "what is" in q or "define" in q:
        intent = "definition"
    elif "how" in q:
        intent = "procedure"
    else:
        intent = "general"

    # extract keywords (important words only)
    words = q.split()
    keywords = [w for w in words if len(w) > 3]

    return intent, " ".join(keywords)

import random
import re
import random

def normalize(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    return text


def extract_keywords(sentence, top_k=2):
    words = normalize(sentence).split()

    # remove weak words
    stop = {"the", "is", "are", "was", "were", "this", "that", "with", "from", "into"}
    words = [w for w in words if w not in stop and len(w) > 3]

    # pick longest words as proxy for importance
    words = sorted(words, key=len, reverse=True)

    return words[:top_k] if words else []


def generate_queries(sentence):
    keywords = extract_keywords(sentence)

    if not keywords:
        return [sentence]

    queries = []
    for kw in keywords:
        queries.extend([
            f"what is {kw}",
            f"define {kw}",
            f"explain {kw}",
            f"{kw} meaning",
            f"{kw} concept"
        ])

    return list(set(queries))  # remove duplicates

def get_hard_negative(query, sentences):
    q_words = set(query.split())

    scored = []
    for s in sentences:
        overlap = len(q_words.intersection(set(s.split())))
        scored.append((s, overlap))

    scored.sort(key=lambda x: x[1], reverse=True)

    for s, _ in scored:
        if s != query:
            return s

    return random.choice(sentences)


def create_training_pairs(chunks):
    pairs = []

    all_sentences = []
    for chunk in chunks:
        all_sentences.extend([
            s.strip() for s in chunk.split(".") if len(s.strip()) > 20
        ])

    for chunk in chunks:
        sentences = [s.strip() for s in chunk.split(".") if len(s.strip()) > 20]

        for i, s1 in enumerate(sentences):

            queries = generate_queries(s1)

            # ✅ QUERY → ANSWER (HIGH WEIGHT)
            for q in queries:
                pairs.append((q, s1, 1, 2.0))  # 🔥 important

                neg = get_hard_negative(q, all_sentences)
                pairs.append((q, neg, 0, 1.5))  # 🔥 hard negative

            # ✅ CONTEXT (LOW WEIGHT)
            for j in range(i+1, min(i+3, len(sentences))):
                pairs.append((s1, sentences[j], 1, 0.5))

    return pairs

INTENT_MAP = {
    "definition": 0,
    "procedure": 1,
    "general": 2
}
# =========================================================
# 2. MODEL
# =========================================================
class TinyEmbed(nn.Module):
    def __init__(self, vocab_size, dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.intent_emb = nn.Embedding(3, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x,intent_id=None):
        emb = self.emb(x)

        # attention-like weighting
        weights = torch.softmax(emb.norm(dim=2), dim=1).unsqueeze(-1)

        x = (emb * weights).sum(dim=1)
        if intent_id is not None:
            intent_vec = self.intent_emb(intent_id)
            x = x + intent_vec
        x = self.proj(x)
        return F.normalize(x, dim=1)

def contrastive_loss(v1, v2, label, weight, margin=0.5):
    cos_sim = F.cosine_similarity(v1, v2)

    pos_loss = label * (1 - cos_sim)
    neg_loss = (1 - label) * torch.clamp(cos_sim - margin, min=0)

    return (weight * (pos_loss + neg_loss)).mean()


def train_embeddings(model, pairs, epochs=3, lr=1e-5):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0

        for s1, s2, label, weight in pairs:
            intent1, _ = process_query(s1)
            intent2, _ = process_query(s2)

            intent_id1 = torch.tensor([INTENT_MAP[intent1]]).to(DEVICE)
            intent_id2 = torch.tensor([INTENT_MAP[intent2]]).to(DEVICE)

            x1 = torch.tensor(encode(s1)).unsqueeze(0).to(DEVICE)
            x2 = torch.tensor(encode(s2)).unsqueeze(0).to(DEVICE)
            y = torch.tensor([label], dtype=torch.float32).to(DEVICE)

            v1 = model(x1, intent_id1)
            v2 = model(x2, intent_id2)

            loss = contrastive_loss(v1, v2, y, weight)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}")

    model.eval()



def init_model():
    global MODEL

    if MODEL is None:
        if len(VOCAB) == 0:
            raise ValueError("❌ Build vocab first!")

        MODEL = TinyEmbed(len(VOCAB) + 1, EMB_DIM).to(DEVICE)
        MODEL.eval()  # IMPORTANT
        print("✅ MODEL initialized")


# =========================================================
# 3. TF-IDF
# =========================================================
def build_tfidf(chunks):
    global TFIDF, TFIDF_MATRIX

    TFIDF = TfidfVectorizer()

    TFIDF_MATRIX = TFIDF.fit_transform(chunks)


def tfidf_score(query, idx):
    intent, query = process_query(query)
    q_vec = TFIDF.transform([query])
    return (q_vec @ TFIDF_MATRIX[idx].T).toarray()[0][0]


# =========================================================
# 4. EMBEDDINGS
# =========================================================
def embed_texts(texts, intent="general"):
    global MODEL

    if MODEL is None:
        raise ValueError("❌ MODEL is None.")

    intent_id = torch.tensor([INTENT_MAP[intent]]).to(DEVICE)

    vecs = []

    for t in texts:
        ids = encode(t)[:MAX_LEN]
        if len(ids) == 0:
            ids = [0]

        x = torch.tensor(ids).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            v = MODEL(x, intent_id)

        vecs.append(v.cpu().numpy()[0])

    return np.array(vecs).astype("float32")


# =========================================================
# 5. CORPUS
# =========================================================



def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)

def build_index(file_path):
    global CHUNKS, FAISS_INDEX, CHUNK_EMB, MODEL

    text = process_corpus(file_path)
    CHUNKS = split_text(text)

    build_vocab(CHUNKS)

    MODEL = TinyEmbed(len(VOCAB) + 1, EMB_DIM).to(DEVICE)

    build_tfidf(CHUNKS)

    # -------------------------
    # 🔥 TRAIN EMBEDDINGS FIRST
    # -------------------------
    pairs = create_training_pairs(CHUNKS)
    train_embeddings(MODEL, pairs)

    # -------------------------
    # Build FAISS index
    # -------------------------
    CHUNK_EMB = embed_texts(CHUNKS)
    faiss.normalize_L2(CHUNK_EMB)

    FAISS_INDEX = faiss.IndexFlatIP(CHUNK_EMB.shape[1])
    FAISS_INDEX.add(CHUNK_EMB)

    print(f"✅ TRAINED INDEX with {len(CHUNKS)} chunks")


# =========================================================
# 6. RETRIEVAL (HYBRID)
# =========================================================
def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

def retrieve(query, k=5):
    intent, clean_q  = process_query(query)
    if FAISS_INDEX is None:
        raise ValueError("❌ Index not built.")

    expanded_query = query + " " + " ".join(query.split()[:3])

    queries = [
        query,
        clean_q,
        f"{clean_q} meaning",
        f"{clean_q} explanation"
    ]

    q_vec = np.mean(embed_texts(queries, intent), axis=0, keepdims=True)

    faiss.normalize_L2(q_vec)

    _, I = FAISS_INDEX.search(q_vec, 25)  # 🔥 more candidates

    candidates = []

    for idx in I[0]:
        chunk = CHUNKS[idx]

        # strong TF-IDF score
        kw = tfidf_score(expanded_query, idx)

        # weak semantic
        sem = cosine(q_vec[0], CHUNK_EMB[idx])

        score = 0.6 * kw + 0.4 * sem
        candidates.append((chunk, score))

    # 🔥 rerank
    candidates.sort(key=lambda x: x[1], reverse=True)

    return [c[0] for c in candidates[:k]]


# =========================================================
# 7. ANSWER EXTRACTION (FIXED)
# =========================================================
import re

def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+', text)

def extract_answer(query, chunks):
    intent, clean_q = process_query(query)

    queries = [
        clean_q,
        f"{clean_q} meaning",
        f"{clean_q} explanation"
    ]

    query_vec = np.mean(embed_texts(queries, intent), axis=0)

    candidates = []

    for chunk in chunks:
        sentences = split_sentences(chunk)

        for i, sent in enumerate(sentences):
            sent = sent.strip()

            if len(sent) < 20:
                continue

            # -------------------------
            # KEYWORD COVERAGE
            # -------------------------
            q_words = set(clean_q.split())
            s_words = set(sent.lower().split())
            overlap = len(q_words & s_words) / (len(q_words) + 1e-6)

            if overlap < 0.2:
                continue

            # -------------------------
            # TF-IDF
            # -------------------------
            tfidf_sim = (
                TFIDF.transform([clean_q]) @ TFIDF.transform([sent]).T
            ).toarray()[0][0]

            # -------------------------
            # SEMANTIC
            # -------------------------
            sent_emb = embed_texts([sent], intent)[0]
            sem_sim = cosine(query_vec, sent_emb)

            score = 0.3 * tfidf_sim + 0.5 * sem_sim + 0.2 * overlap

            s_lower = sent.lower()

            # -------------------------
            # INTENT BOOST
            # -------------------------
            if intent == "definition":
                if " is " in s_lower or " refers to " in s_lower:
                    score += 0.5

            if intent == "procedure":
                if "step" in s_lower or "process" in s_lower:
                    score += 0.4

            candidates.append((sent, score))

    if not candidates:
        return chunks[0]

    candidates.sort(key=lambda x: x[1], reverse=True)

    # =====================================================
    # 🔥 SMART ANSWER CONSTRUCTION
    # =====================================================

    used = set()
    definition = None
    steps = []
    explanation = []

    for sent, _ in candidates:
        s_lower = sent.lower()

        if sent in used:
            continue

        # -------------------------
        # DEFINITION (only one)
        # -------------------------
        if intent == "definition":
            if not definition and (" is " in s_lower or " refers to " in s_lower):
                definition = sent
                used.add(sent)
                continue

        # -------------------------
        # PROCEDURE (steps)
        # -------------------------
        if intent == "procedure":
            if any(word in s_lower for word in ["step", "first", "second", "then"]):
                steps.append(sent)
                used.add(sent)
                continue

        # -------------------------
        # GENERAL EXPLANATION
        # -------------------------
        if len(explanation) < 3:
            explanation.append(sent)
            used.add(sent)

        if len(explanation) >= 3:
            break

    # -------------------------
    # FINAL STRUCTURE
    # -------------------------
    answer_parts = []

    if definition:
        answer_parts.append(definition)

    if steps:
        answer_parts.append("Steps:")
        for i, s in enumerate(steps[:3], 1):
            answer_parts.append(f"{i}. {s}")

    if explanation:
        answer_parts.append(" ".join(explanation))

    # fallback
    if not answer_parts:
        answer_parts.append(candidates[0][0])

    return "\n".join(answer_parts)
# =========================================================
# 8. MAIN
# =========================================================
def generate_answer(query):
    chunks = retrieve(query, k=3)
    answer = extract_answer(query, chunks)
    return answer, chunks

def highlight_pdf(file_path, results):
    doc = fitz.open(file_path)

    pages_to_keep = set()

    for res in results:

        # 🔥 HANDLE BOTH TYPES
        if isinstance(res, dict):
            text = res.get("text", "")
            page_num = res.get("page", 0)
        else:
            text = res
            page_num = 0  # fallback

        page = doc[page_num]
        pages_to_keep.add(page_num)

        matches = page.search_for(text[:200])  # partial match

        for inst in matches:
            highlight = page.add_highlight_annot(inst)
            highlight.set_colors(stroke=(1, 1, 0))
            highlight.update()

    # keep only relevant pages
    new_doc = fitz.open()
    for p in sorted(pages_to_keep):
        new_doc.insert_pdf(doc, from_page=p, to_page=p)

    output_path = os.path.join(
        HIGHLIGHT_DIR,
        f"highlighted_{os.path.basename(file_path)}"
    )

    new_doc.save(output_path)
    new_doc.close()
    doc.close()

    return output_path
