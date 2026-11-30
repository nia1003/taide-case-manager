# TAIDE Case Manager（TAIDE 個管師）

**Academia Sinica, Research Center for Information Technology Innovation (CITI)**
Oncology patient-education assistant for medical case managers, a research collaboration with Taichung Veterans General Hospital, advised by Dr. Chiu-Han Hsiao (Jul 2024 – Jul 2025).

> This repository is a project report plus the code for the part I built: the **feedback store**, which keeps rated answers in a vector database and feeds the good ones back into retrieval. The team's full pipeline and the hospital's patient-education documents stay private.

---

## 1. Problem

Case managers answer the same patient questions again and again: what to do after surgery, how to handle side effects of radiotherapy or chemotherapy, when to come back for follow-up. The answers already exist in the hospital's patient-education leaflets, but finding the right passage takes time.

**Goal:** let medical staff ask in Traditional Chinese and get an answer grounded in the hospital's own documents, and let the system improve from staff ratings.

## 2. System architecture

```mermaid
flowchart LR
    subgraph KB[Knowledge base]
        A[Patient-education PDFs] --> B[Chunking]
        B --> C[Embedding]
        C --> D[(Vector DB)]
    end
    subgraph QA[Q&A]
        E[Question from<br/>medical staff] --> F[Retriever<br/>cosine / MMR]
        D --> F
        F --> G[TAIDE LLM<br/>answer from passages]
        G --> H[Staff rating]
    end
    subgraph FS[Feedback store · this repo]
        H --> I[Rated Q&A log<br/>JSON]
        I --> J[Chunk + mistral-embed]
        J --> K[(Qdrant<br/>reward_score index)]
    end
    K -->|well-rated answers only<br/>reward_score > threshold| F
```

| Layer | What it does | Tech |
|---|---|---|
| Knowledge base | Split leaflets into overlapping chunks, embed, store | LangChain · multilingual-e5 · Chroma |
| Q&A | Retrieve passages, answer with a Traditional Chinese prompt | LangChain · TAIDE (NCHC API) · Streamlit |
| **Feedback store (mine)** | Store rated Q&A turns as vectors; retrieve only well-rated ones | **mistral-embed · Qdrant** |

## 3. The feedback store (my part)

![Feedback store flow](docs/feedback_store_flow.png)

**Write path:** each Q&A turn the staff rated is logged as JSON. The store chunks it, embeds each chunk with `mistral-embed` (1024-d), and upserts it into Qdrant with the original query, response, prompt and `reward_score` as payload.

**Read path:** a new question is embedded the same way. Qdrant searches by cosine similarity with a **payload filter `reward_score > threshold`**, so only answers that staff rated well can come back as extra context. An integer payload index on `reward_score` keeps the filter fast.

### Record format

```json
{
  "query": "高血壓病人平常需要注意什麼？",
  "retrieved_chunks": ["高血壓患者應控制鹽分攝取，每日不超過6克。", "..."],
  "chunk_ids": ["health_doc1_chunk2", "health_doc3_chunk4"],
  "prompt_used": "Q: 高血壓病人平常需要注意什麼？\nA:",
  "response": "高血壓患者應控制飲食、減少鹽分攝取……",
  "reward_score": 5
}
```

`feedback_store/data.json` holds three such records with generic health questions, not hospital data.

### Code

| File | Purpose |
|---|---|
| [`feedback_store/modules.py`](feedback_store/modules.py) | `chunk`, `json_chunks_with_metadata`, `get_or_create_collection`, `embed_text`, `upsert_text_embeddings`, `search_similar_texts` |
| [`feedback_store/demo.py`](feedback_store/demo.py) | End to end: load JSON → chunk → embed → upsert → filtered search |
| [`feedback_store/data.json`](feedback_store/data.json) | Sample rated Q&A log |

### Run

```bash
cd feedback_store
pip install -r requirements.txt
cp .env.example .env        # add MISTRAL_KEY
python demo.py
```

With `QDRANT_URL` left empty, the demo uses an in-memory Qdrant, so only a Mistral API key is needed. Set `QDRANT_URL` and `QDRANT_API_KEY` to write to a Qdrant Cloud cluster instead.

## 4. Design choices

- **Filter on rating, not re-rank.** Putting the rating in the payload and filtering at search time keeps poorly rated answers out completely, instead of only lowering their rank.
- **Store the whole turn.** The payload keeps query, chunk IDs, prompt and response, so a retrieved hit can be traced back to the source passages and the prompt that produced it.
- **Separate store from the knowledge base.** Hospital documents and staff feedback live in different collections, so feedback can be cleared or re-weighted without rebuilding the document index.

## 5. Limitations and next steps

- Character-based chunking (20 chars) is a demo setting; sentence-based chunking suits Chinese medical text better.
- Point IDs restart at 1 on each run, so re-running overwrites earlier points; production use needs stable IDs such as a hash of query + chunk.
- The rating threshold is fixed; weighting retrieval score by rating would use mid-rated answers too.

---

**Stack:** Python · Qdrant · mistral-embed · LangChain · TAIDE · Streamlit
