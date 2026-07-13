# MedGraph RAG

A clinical intelligence chatbot that answers questions about hospital data, patient reviews, medical research, and drug information. Built with LangChain, Neo4j, FastAPI, and Streamlit.

## What it does

The chatbot uses a multi-tool LangChain agent to answer different types of questions by routing them to the right data source:

- Hospital data questions (patients, visits, billing, physicians) are answered by converting natural language to Cypher queries and running them on a Neo4j knowledge graph.
- Patient experience questions are answered using vector similarity search over patient reviews stored in Neo4j.
- Medical research questions are answered using hybrid search (BM25 + semantic + RRF reranking) over PubMed abstracts fetched in real time.
- Drug information questions are answered by querying the OpenFDA API for FDA-approved drug labels.
- Hospital wait time questions are answered using a real-time wait time simulation tool.

## Architecture

```
Streamlit (frontend)
      |
      | HTTP POST
      |
FastAPI (backend)
      |
LangChain Agent (decides which tool to use)
      |
      |--- GraphCypherQAChain --> Neo4j Knowledge Graph
      |--- MMR Vector Search   --> Neo4j Vector Index (reviews)
      |--- Hybrid Search       --> PubMed API + BM25 + FAISS + RRF
      |--- OpenFDA Tool        --> OpenFDA API
      |--- Wait Time Tool      --> Real-time simulation
```

## Tech Stack

- LangChain - agent orchestration, tool use, chains
- Neo4j AuraDB - knowledge graph and vector index
- FAISS - vector store for hybrid search
- BM25 - keyword search for hybrid retrieval
- RRF - merges BM25 and semantic search rankings
- OpenAI - GPT-4o-mini for generation, text-embedding-3-small for embeddings
- FastAPI - REST API backend
- Streamlit - chat frontend
- PubMed API - real-time medical research retrieval
- OpenFDA API - drug label information

## Project Structure

```
medgraph-rag/
├── chatbot_api/
│   └── src/
│       ├── agents/
│       │   └── hospital_rag_agent.py     # LangChain agent with all tools
│       ├── chains/
│       │   ├── hospital_cypher_chain.py  # Neo4j Cypher generation chain
│       │   └── hospital_review_chain.py  # Vector search chain for reviews
│       ├── tools/
│       │   ├── wait_times.py             # Hospital wait time tool
│       │   ├── pubmed.py                 # Hybrid search over PubMed abstracts
│       │   └── openfda.py                # FDA drug information tool
│       ├── models/
│       │   └── hospital_rag_query.py     # Pydantic request/response models
│       ├── utils/
│       │   ├── async_utils.py            # Retry decorator for async functions
│       │   └── create_vector_indexes.py  # One-time script to create Neo4j vector indexes
│       ├── langchain_custom/
│       │   └── graph_qa/
│       │       └── cypher.py             # Modified GraphCypherQAChain with few-shot retrieval
│       └── main.py                       # FastAPI app
├── chatbot_frontend/
│   └── src/
│       └── main.py                       # Streamlit chat UI
├── hospital_neo4j_etl/
│   └── src/
│       └── hospital_bulk_csv_write.py    # Loads CSV data into Neo4j
├── data/
│   ├── hospitals.csv
│   ├── patients.csv
│   ├── physicians.csv
│   ├── visits.csv
│   ├── payers.csv
│   ├── reviews.csv
│   └── example_cypher.csv
├── .env
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites

- Python 3.10+
- Neo4j AuraDB account (free tier works)
- OpenAI API key with billing enabled

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/medgraph-rag.git
cd medgraph-rag
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Set up environment variables

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_openai_key

NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password

HOSPITALS_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/hospitals.csv
PAYERS_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/payers.csv
PHYSICIANS_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/physicians.csv
PATIENTS_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/patients.csv
VISITS_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/visits.csv
REVIEWS_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/reviews.csv
EXAMPLE_CYPHER_CSV_PATH=https://raw.githubusercontent.com/hfhoffman1144/langchain_neo4j_rag_app/main/data/example_cypher.csv

HOSPITAL_AGENT_MODEL=gpt-4o-mini
HOSPITAL_QA_MODEL=gpt-4o-mini
HOSPITAL_CYPHER_MODEL=gpt-4o-mini

NEO4J_CYPHER_EXAMPLES_INDEX_NAME=question
NEO4J_CYPHER_EXAMPLES_TEXT_NODE_PROPERTY=question
NEO4J_CYPHER_EXAMPLES_NODE_NAME=Question
NEO4J_CYPHER_EXAMPLES_METADATA_NAME=cypher
```

### 4. Load data into Neo4j

```bash
export $(cat .env | xargs)
python3 hospital_neo4j_etl/src/hospital_bulk_csv_write.py
```

### 5. Create vector indexes

Run this once to create the Neo4j vector indexes and generate embeddings:

```bash
python3 chatbot_api/src/utils/create_vector_indexes.py
```

### 6. Run the backend

```bash
cd chatbot_api/src
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 7. Run the frontend

Open a second terminal:

```bash
source venv/bin/activate
export $(cat .env | xargs)
streamlit run chatbot_frontend/src/main.py
```

Open http://localhost:8501 in your browser.

## Example Questions

**Hospital data:**
- Which hospitals are in the system?
- What is the average billing amount for Medicaid visits?
- Which physician has the lowest average visit duration in days?
- What was the total billing amount charged to each payer for 2023?

**Patient reviews:**
- What are patients saying about the nursing staff at Castaneda-Hardy?
- At which hospitals are patients complaining about billing issues?

**Medical research:**
- What does recent research say about metformin for Type 2 diabetes?
- What are the latest treatment protocols for metformin in patients with renal failure?

**Drug information:**
- What are the warnings and side effects of lisinopril?
- What is metformin used for and what are its dosage instructions?

**Wait times:**
- What is the current wait time at wallace-hamilton hospital?
- Which hospital has the shortest wait time right now?

## How the agent decides which tool to use

The LangChain agent reads the docstring of each tool to decide which one to call. For example, a question about billing goes to the Graph tool which runs a Cypher query. A question about patient feelings goes to the Experiences tool which does vector search. A question about a drug goes to the OpenFDA tool. The agent can also chain multiple tools if needed.

## Key technical decisions

**Few-shot Cypher generation** - The Cypher chain retrieves 8 similar example questions from a Neo4j vector index before generating a query. This significantly improves query accuracy by showing the LLM how similar questions were solved.

**MMR retrieval for reviews** - Instead of pure similarity search, MMR (Maximum Marginal Relevance) is used to retrieve diverse reviews. This prevents one review from dominating the context and gives the LLM a balanced view of patient opinions.

**Hybrid search for PubMed** - Medical research retrieval combines BM25 keyword search and semantic vector search, merged using RRF (Reciprocal Rank Fusion). BM25 catches exact medical terms like drug names and ICD codes while semantic search catches meaning. RRF combines both rankings fairly.