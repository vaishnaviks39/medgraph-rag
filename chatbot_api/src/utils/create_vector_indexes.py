import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = "6e833fde"

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

def create_index(index_name, node_label, property_name, dimensions=1536):
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(f"""
            CREATE VECTOR INDEX {index_name} IF NOT EXISTS
            FOR (n:{node_label})
            ON n.embedding
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dimensions},
                `vector.similarity_function`: 'cosine'
            }}}}
        """)
        print(f"Index '{index_name}' created.")

def embed_nodes(node_label, text_properties):
    print(f"Fetching {node_label} nodes...")
    with driver.session(database=NEO4J_DATABASE) as session:
        props = " + ' ' + ".join([f"coalesce(n.{p}, '')" for p in text_properties])
        result = session.run(f"""
            MATCH (n:{node_label})
            WHERE n.embedding IS NULL
            RETURN elementId(n) AS id, {props} AS text
        """)
        nodes = [(r["id"], r["text"]) for r in result]

    print(f"Embedding {len(nodes)} {node_label} nodes...")
    batch_size = 100
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i:i+batch_size]
        texts = [n[1] for n in batch]
        ids = [n[0] for n in batch]
        vectors = embeddings.embed_documents(texts)
        with driver.session(database=NEO4J_DATABASE) as session:
            for eid, vector in zip(ids, vectors):
                session.run("""
                    MATCH (n) WHERE elementId(n) = $id
                    SET n.embedding = $embedding
                """, id=eid, embedding=vector)
        print(f"  Embedded {min(i+batch_size, len(nodes))}/{len(nodes)}")

    print(f"Done embedding {node_label} nodes.")


# -- Create indexes --
print("Creating vector indexes...")
create_index("reviews", "Review", "embedding", dimensions=1536)
create_index("question", "Question", "embedding", dimensions=1536)

# -- Embed nodes --
embed_nodes("Review", ["text", "patient_name", "physician_name", "hospital_name"])
embed_nodes("Question", ["question"])

driver.close()
print("\nAll done! Vector indexes created and nodes embedded.")