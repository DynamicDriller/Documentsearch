# ---------------------------
# Setup LLM (IMPORTANT)
# ---------------------------
# ragas_eval.py
import os
from datasets import Dataset
from ragas import EvaluationDataset
from ragas.evaluation import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from dotenv import load_dotenv
load_dotenv()
# ---------------------------
# Setup OpenAI API key
# ---------------------------
  # replace with your key

# ---------------------------
# Setup LLM and embeddings
# ---------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
ragas_llm = LangchainLLMWrapper(llm)  # ✅ wrap LLM for Ragas

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)  # ✅ wrap embeddings

# ---------------------------
# Safe helper to get float values
# ---------------------------
def safe_get(d, key):
    try:
        return float(d[key][0])
    except:
        return None

# ---------------------------
# Main evaluation function
# ---------------------------
def evaluate_rag(question, answer, contexts):
    try:
        # Ensure contexts is a list
        if isinstance(contexts, str):
            contexts = [contexts]

        # Flatten nested lists
        flat_contexts = []
        for c in contexts:
            if isinstance(c, list):
                flat_contexts.extend([str(x) for x in c])
            else:
                flat_contexts.append(str(c))

        # Join all chunks into a single string
        #joined_context = " ".join(flat_contexts)

        # Build Dataset
        dataset = Dataset.from_list([
            {
                "question": question,
                "answer": answer,
                "contexts": flat_contexts
            }
        ])

        # Build the dataset for Ragas
        #dataset = EvaluationDataset.from_dict({
         #   "question": [question],
          #  "answer": [answer],
           # "contexts": [joined_context],  # ✅ single string to avoid SingleTurnSample error
        #})

        print("DEBUG DATASET:", dataset)

        # Evaluate metrics
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=ragas_llm,
            embeddings=ragas_embeddings
        )

        df = result.to_pandas()
        print("DEBUG RESULT DF:\n", df)

        # Return numeric metrics
        return {
            "faithfulness": safe_get(df.to_dict(orient="list"), "faithfulness"),
            "relevancy": safe_get(df.to_dict(orient="list"), "answer_relevancy"),
            #"precision": safe_get(df.to_dict(orient="list"), "context_precision"),
        }

    except Exception as e:
        print("ERROR:", e)
        return {"error": str(e)}

