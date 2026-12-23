# SimuAI – Li–CO₂ Catalyst Assistant

A Streamlit app that helps researchers explore Li–CO₂ battery catalyst data, train a machine learning model on it, and ask questions about catalysts using a RAG (Retrieval-Augmented Generation) pipeline. Built for a hackathon (2026).

## Features

**1. Catalyst Explorer & Trainer**
- Filter the catalyst dataset by text and numeric ranges.
- Parse a catalyst name into its type, form, metals and structure.
- Train an XGBoost classifier from the app (choose features, target, test size and hyperparameters) and see Accuracy, Macro-F1, the confusion matrix and the classification report.

**2. RAG Question Answering**
- Ask a question about catalysts, mechanisms or design rules.
- Retrieves the most relevant chunks from a Chroma vector store, with optional filtering by chunk type (catalyst, mechanism, design rule, background).
- Answers in two modes: Gemini (LLM answer grounded only in the retrieved context) or a local extractive mode that works without an LLM.
- Shows a cosine similarity heatmap and a PCA scatter plot of the question and the retrieved chunks, to make the retrieval step transparent.

## How the RAG pipeline works

1. `build_rag_index.py` loads curated catalyst cards, mechanisms, design rules and background documents (JSON/JSONL), cleans the metadata and splits long documents (800-character chunks, 150 overlap).
2. The chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in a Chroma vector store.
3. `rag_query.py` retrieves the top-k chunks for a question and sends them with the question to Gemini, which is instructed to answer only from that context.

## Tech stack

Python, Streamlit, LangChain, ChromaDB, Hugging Face sentence-transformers, Google Gemini API, XGBoost, scikit-learn, pandas, Matplotlib

## Run locally

```bash
pip install -r requirements.txt
python build_rag_index.py
export GEMINI_API_KEY=your_key   # optional, only for the Gemini mode
streamlit run app.py
```
