# TAIDE Case Manager（TAIDE 個管師）

**Academia Sinica, Research Center for Information Technology Innovation (CITI)**  
Question-answering assistant for hospital medical case managers, developed with Prof. Frank Yeong-Sung Lin for a Veterans General Hospital project.

> This is a showcase repository. It describes the system and my part in it; the code and the hospital's education materials are not public.

## What it does

Case managers answer many repeated questions from patients about treatment, care and follow-up. The system lets medical staff ask questions in Traditional Chinese and get answers grounded in the hospital's own patient-education documents, and it learns from staff ratings which answers were good.

## My part: the retrieval (RAG) layer

```mermaid
flowchart LR
    subgraph KB[Knowledge base]
        A[Patient-education PDFs] --> B[Sentence-based chunking]
        B --> C[Embedding<br/>mistral-embed]
        C --> D[(Qdrant<br/>vectors + metadata)]
    end
    subgraph QA[Q&A and feedback]
        E[Question from<br/>medical staff] --> F[LangChain RetrievalQA<br/>cosine / MMR retrieval]
        F --> G[Traditional Chinese prompt<br/>answer from retrieved passages]
        G --> H[User rating]
        H --> I[Feedback log JSON]
    end
    D -->|relevant passages| F
    H -.->|highly rated Q&A written back, weighted| D
```

- **Knowledge base:** split the patient-education PDFs into sentence-based chunks, embedded them, and built a Qdrant vector database with document metadata.
- **Retrieval:** combined two strategies, plain cosine similarity and Maximal Marginal Relevance (MMR), so answers draw on passages that are relevant but not redundant.
- **Feedback loop:** staff rate each answer; highly rated Q&A pairs are written back into the knowledge base with extra weight, so later answers improve.

**Stack:** Python · LangChain · Qdrant · mistral-embed · TAIDE
