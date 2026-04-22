from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import fitz
import os
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL = None
TOKENIZER = None

def load_model():
    global MODEL, TOKENIZER

    if MODEL is None:
        print("🚀 Loading TinyLlama model...")

        TOKENIZER = AutoTokenizer.from_pretrained(
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        )

        MODEL = AutoModelForCausalLM.from_pretrained(
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            device_map="auto",   # 🔥 auto GPU/CPU
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

        print("✅ Model loaded!")


#MODEL = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
#TOKENIZER = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

embedder = SentenceTransformer("all-MiniLM-L6-v2")


HIGHLIGHT_DIR = "C:\\Users\\swapnil02\\PycharmProjects\\PythonProject\\Document_Search\\backend\\highlighted\\"



CHUNKS = []
EMBEDDINGS = None
INDEX = None

def process_document(file_path):
    global CHUNKS, EMBEDDINGS, INDEX

    import fitz
    doc = fitz.open(file_path)

    full_text = ""
    page_map = []

    # 🔥 Collect text with page tracking
    for page_num, page in enumerate(doc):
        text = page.get_text()
        full_text += text + "\n"

        # track page boundaries
        page_map.append({
            "page": page_num,
            "text": text
        })

    # 🔥 Recursive chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # 🔥 tune this
        chunk_overlap=100,     # 🔥 VERY IMPORTANT
        separators=["\n\n", "\n", ".", " ", ""]
    )

    split_chunks = splitter.split_text(full_text)

    # 🔥 Map chunks back to pages
    CHUNKS = []

    for chunk in split_chunks:
        # find which page contains this chunk
        for p in page_map:
            if chunk[:70] in p["text"]:  # partial match
                CHUNKS.append({
                    "text": chunk,
                    "page": p["page"]
                })
                break

    # 🔥 embeddings
    texts = [c["text"] for c in CHUNKS]



    # ✅ Create embeddings
    EMBEDDINGS = embedder.encode(texts)
    EMBEDDINGS = np.array(EMBEDDINGS).astype("float32")

    # ✅ CREATE FAISS INDEX
    dimension = EMBEDDINGS.shape[1]
    INDEX = faiss.IndexFlatL2(dimension)

    INDEX.add(EMBEDDINGS)



#def highlight_pdf(file_path, text_to_highlight):
 #   doc = fitz.open(file_path)

  #  for page in doc:
   #     text_instances = page.search_for(text_to_highlight)

    #    for inst in text_instances:
     #       highlight = page.add_highlight_annot(inst)
      #      highlight.update()

    #output_path = os.path.join(
     #   HIGHLIGHT_DIR,
      #  f"highlighted_{os.path.basename(file_path)}"
    #)

    #doc.save(output_path, garbage=4, deflate=True)
    #doc.close()

    #return output_path




#CHUNKS = []
#EMBEDDINGS = None

#def process_document(file_path):
    #global CHUNKS, EMBEDDINGS

    #doc = fitz.open(file_path)

    #texts = []
    #for page in doc:
     #   texts.append(page.get_text())

    #full_text = " ".join(texts)

    # simple chunking
    #CHUNKS = [full_text[i:i+500] for i in range(0, len(full_text), 500)]

    #EMBEDDINGS = embedder.encode(
       # CHUNKS,
      #  batch_size=32,
     #   convert_to_tensor=True,
    #    device="cuda" if torch.cuda.is_available() else "cpu"
   # )

#def process_document(file_path):
 #   global CHUNKS, EMBEDDINGS

  #  doc = fitz.open(file_path)
   # CHUNKS = []

    #for page_num, page in enumerate(doc):
     #   text = page.get_text()

        # 🔥 CLEAN TEXT
      #  text = text.replace("\n", " ").strip()

        # 🔥 RECURSIVE CHUNKING
       # chunks = recursive_split(text, max_length=400)

        #for chunk in chunks:
         #   CHUNKS.append({
          #      "text": chunk,
           #     "page": page_num
            #})

    #texts = [c["text"] for c in CHUNKS]

    #EMBEDDINGS = embedder.encode(
     #   texts,
      #  convert_to_tensor=True
    #)

    #print(f"✅ Recursive chunking done: {len(CHUNKS)} chunks")


#CHUNKS = []
#EMBEDDINGS = None

#def process_document(file_path):
 #   global CHUNKS, EMBEDDINGS

  #  doc = fitz.open(file_path)

   # CHUNKS = []

    #for page_num, page in enumerate(doc):
     #   text = page.get_text()

        # split into smaller chunks per page
      #  for i in range(0, len(text), 300):
       #     chunk_text = text[i:i+300]

#            CHUNKS.append({
 #               "text": chunk_text,
  #              "page": page_num
   #         })

    #texts = [c["text"] for c in CHUNKS]

    #EMBEDDINGS = embedder.encode(
     #   texts,
      #  convert_to_tensor=True
    #)

    #print(f"✅ Processed {len(CHUNKS)} chunks with page mapping")


def retrieve(query, k):
    global CHUNKS,INDEX

    #query_embedding = embedder.encode(query, convert_to_tensor=True)
    query_embedding = embedder.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = INDEX.search(query_embedding, k)

    #scores = util.cos_sim(query_embedding, EMBEDDINGS)[0]
    #top_k = torch.topk(scores, k)

    #results = [CHUNKS[i] for i in top_k.indices]
    results = [CHUNKS[i] for i in indices[0]]

    return results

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

#def process_document(file_path):
 #   global CHUNKS, EMBEDDINGS

  #  doc = fitz.open(file_path)

   # texts = []
    #for page in doc:
     #   texts.append(page.get_text())

    #full_text = " ".join(texts)

    # simple chunking
    #CHUNKS = [full_text[i:i+100] for i in range(0, len(full_text), 100)]

    #EMBEDDINGS = embedder.encode(CHUNKS, convert_to_tensor=True)

    #print("✅ Document processed:", len(CHUNKS), "chunks")

def generate_answer(query):
    load_model()
    context_chunks = retrieve(query,1)
    context_text = "\n".join([r["text"] for r in context_chunks])
    #context_text = "\n".join(context_chunks)

    prompt = f"""
You are a helpful assistant.Answer using only the context below. Return only the answer

Context:
{context_text}

Question:
{query}

Answer:
"""

    inputs = TOKENIZER(prompt, return_tensors="pt")

    outputs = MODEL.generate(
        **inputs,
        max_new_tokens=100,temperature=0
    )

    answer = TOKENIZER.decode(outputs[0], skip_special_tokens=True)

    return answer,context_text

