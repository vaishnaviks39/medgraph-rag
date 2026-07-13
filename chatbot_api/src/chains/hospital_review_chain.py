import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.vectorstores import Neo4jVector

# This connects to Neo4j and does similarity search over Review.text embeddings

neo4j_vector_index = Neo4jVector.from_existing_index(
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    index_name="reviews",           # vector index name in Neo4j
    node_label="Review",
    text_node_property="text",
    embedding_node_property="embedding",
    database="6e833fde",
)

# Review QA prompt

review_system_template = """Your job is to use patient reviews to answer
questions about their experience at a hospital. Use the following context
to answer questions.

Important instructions:
- Reference ALL relevant reviews in your answer, not just one
- Highlight both positive and negative patterns across multiple reviews if present
- Give a comprehensive answer that reflects the full range of patient opinions
- Use specific details and examples from the reviews to support your points
- Pay attention to the proportion of positive vs negative reviews.
  If most reviews are positive, reflect that in your answer.
  Do not overrepresent a minority opinion.
- Do not make up any information that is not from the context
- If you don't know an answer, say you don't know

Context:
{context}
"""

review_human_template = "{question}"

review_prompt = ChatPromptTemplate(
    messages=[
        SystemMessagePromptTemplate.from_template(review_system_template),
        HumanMessagePromptTemplate.from_template(review_human_template),
    ],
    input_variables=["context", "question"],
)

# LLM 

chat_model = ChatOpenAI(
    model=os.getenv("HOSPITAL_AGENT_MODEL", "gpt-4o-mini"),
    temperature=0,
)

# Chain 

reviews_vector_chain = RetrievalQA.from_chain_type(
    llm=chat_model,
    chain_type="stuff",
    retriever=neo4j_vector_index.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 10, "fetch_k": 20}
    ),
    chain_type_kwargs={"prompt": review_prompt},
)