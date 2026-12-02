# SmartLearn V2

SmartLearn is a small learning-resource finder built with Python and Streamlit.

## What is included

- Hybrid search: TF-IDF keyword search + Sentence Transformers semantic search.
- FAISS exact inner-product index for normalized sentence embeddings.
- Reciprocal Rank Fusion (RRF) to combine keyword and semantic rankings.
- Evidence-based answers: the app selects original sentences from its knowledge notes and links to the sources.
- A small labelled evaluation set with Precision@5, Recall@5 and MRR.
- No paid API key and no generative LLM in this version.

## Important accuracy note

No search model can guarantee that every result is correct. The app does not treat similarity as a probability. It uses initial relevance thresholds that should be checked against a larger, representative labelled dataset. Answers are extracts from the bundled notes, not newly generated claims. The quality depends on the coverage and correctness of those notes.

## Run on Windows / PowerShell

Use Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` model. This needs an internet connection and may take a few minutes.

## Run tests

```powershell
pytest -q
```

## Run the retrieval evaluation

```powershell
python evaluate.py
```

The evaluation questions are in `data/evaluation_queries.json`. Each query has manually assigned relevant document IDs. Review and expand these labels before treating the scores as meaningful.

## Deploy on Streamlit Community Cloud

1. Push the complete project to a GitHub repository.
2. Create an app on Streamlit Community Cloud.
3. Choose branch `main` and main file `app.py`.
4. In Advanced settings, choose Python 3.12.
5. Deploy.

The Sentence Transformers model is downloaded at app startup and cached for the running app. The model and PyTorch dependencies are larger than the V1 dependencies, so first startup may take longer. A free hosting tier may have memory or build-time limits; if deployment fails due to resource limits, use the lighter V1 app or move embedding generation to a separate service.

## Project structure

```text
SmartLearn_V2/
├── app.py
├── evaluate.py
├── requirements.txt
├── Dockerfile
├── smartlearn/
│   ├── __init__.py
│   ├── engine.py
│   └── evaluation.py
├── data/
│   ├── resources.csv
│   ├── knowledge_base.json
│   └── evaluation_queries.json
└── tests/
    └── test_evaluation.py
```

## How to add content

- Add a resource row to `data/resources.csv`.
- Add a knowledge item to `data/knowledge_base.json` with a unique `id`, `title`, `url` and reviewed `content`.
- Add test questions and expected relevant IDs to `data/evaluation_queries.json`.
- Restart the app so it rebuilds its indexes.

Only add material you have permission to use. Prefer concise notes written in your own words and link to the original source.

## What this version deliberately does not include

- No free hosted LLM endpoint is assumed.
- No generated answer is presented as verified fact.
- No Cross-Encoder reranker is included yet.
- No persistent user tracking or database is included.
