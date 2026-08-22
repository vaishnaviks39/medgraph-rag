import os
import sys
import json

sys.path.append("/Users/vaishnavi/Documents/Projects/medgraph-rag/chatbot_api/src")

from dotenv import load_dotenv
load_dotenv(override=False)

from langchain_openai import ChatOpenAI
from langchain_community.graphs import Neo4jGraph
from chains.hospital_review_chain import reviews_vector_chain

llm_strong = ChatOpenAI(model="gpt-4o", temperature=0)

graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    database="6e833fde",
)

golden_dataset = []


# run a cypher query and return result as string
def run_cypher(query: str) -> str:
    try:
        result = graph.query(query)
        return str(result[0]) if result else "No data found."
    except Exception as e:
        return f"Error: {e}"


# generate ground truth answer from actual review documents
def generate_review_answer(question: str) -> dict:
    docs = reviews_vector_chain.retriever.get_relevant_documents(question)
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = f"""Based strictly on the following patient reviews, write a comprehensive ground truth answer.
    Do not add any information not present in the reviews.
    If the reviews do not contain enough information, say so clearly.

    Question: {question}

    Reviews:
    {context}

    Answer:"""
    answer = llm_strong.invoke(prompt).content
    return {"answer": answer, "context": [doc.page_content for doc in docs]}


# helper to add a test case to the dataset
def add(question, answer, category, context=None, answerable=True):
    golden_dataset.append({
        "input": question,
        "expected_output": answer,
        "category": category,
        "answerable": answerable,
        "retrieval_context": context or [],
    })


# billing questions with ground truth from Neo4j
print("Generating structured billing questions...")

add(
    "What is the average billing amount for Medicaid visits?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE toLower(p.name) CONTAINS 'medicaid' RETURN round(avg(c.billing_amount), 2) AS avg_billing"),
    "structured_billing"
)
add(
    "What is the average billing amount for Aetna visits?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE toLower(p.name) CONTAINS 'aetna' RETURN round(avg(c.billing_amount), 2) AS avg_billing"),
    "structured_billing"
)
add(
    "What is the average billing amount for Blue Cross visits?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE toLower(p.name) CONTAINS 'blue cross' RETURN round(avg(c.billing_amount), 2) AS avg_billing"),
    "structured_billing"
)
add(
    "What is the total billing amount for all visits in 2023?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE v.admission_date CONTAINS '2023' RETURN round(sum(c.billing_amount), 2) AS total_billing"),
    "structured_billing"
)
add(
    "What is the average billing amount per day for Aetna patients?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE toLower(p.name) CONTAINS 'aetna' AND v.admission_date IS NOT NULL AND v.discharge_date IS NOT NULL WITH c, duration.inDays(date(v.admission_date), date(v.discharge_date)).days AS days, c.billing_amount AS billing WHERE days > 0 RETURN round(avg(billing / days), 2) AS avg_per_day"),
    "structured_billing"
)
add(
    "What was the total billing amount charged to each payer for 2023?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE v.admission_date CONTAINS '2023' RETURN p.name AS payer, round(sum(c.billing_amount), 2) AS total ORDER BY total DESC"),
    "structured_billing"
)
add(
    "What is the average billing amount for emergency visits?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE toLower(v.admission_type) = 'emergency' RETURN round(avg(c.billing_amount), 2) AS avg_billing"),
    "structured_billing"
)
add(
    "What is the average billing amount for elective visits?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE toLower(v.admission_type) = 'elective' RETURN round(avg(c.billing_amount), 2) AS avg_billing"),
    "structured_billing"
)
add(
    "How much was billed for patient 789's stay?",
    run_cypher("MATCH (p:Patient {id: 789})-[:HAS]->(v:Visit)-[c:COVERED_BY]->(pay:Payer) RETURN round(sum(c.billing_amount), 2) AS total_billing"),
    "structured_billing"
)
add(
    "Which payer has the highest average billing amount?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) RETURN p.name AS payer, round(avg(c.billing_amount), 2) AS avg_billing ORDER BY avg_billing DESC LIMIT 1"),
    "structured_billing"
)


# patient questions with ground truth from Neo4j
print("Generating structured patient questions...")

add(
    "How many patients are in the database?",
    run_cypher("MATCH (p:Patient) RETURN count(p) AS total_patients"),
    "structured_patients"
)
add(
    "How many male patients are in the database?",
    run_cypher("MATCH (p:Patient) WHERE toLower(p.sex) = 'male' RETURN count(p) AS total"),
    "structured_patients"
)
add(
    "How many female patients are in the database?",
    run_cypher("MATCH (p:Patient) WHERE toLower(p.sex) = 'female' RETURN count(p) AS total"),
    "structured_patients"
)
add(
    "What blood types are represented in the patient database?",
    run_cypher("MATCH (p:Patient) RETURN DISTINCT p.blood_type AS blood_type ORDER BY blood_type"),
    "structured_patients"
)
add(
    "How many patients have blood type O+?",
    run_cypher("MATCH (p:Patient) WHERE p.blood_type = 'O+' RETURN count(p) AS total"),
    "structured_patients"
)
add(
    "What is the ID for physician James Cooper?",
    run_cypher("MATCH (p:Physician) WHERE toLower(p.name) CONTAINS 'james cooper' RETURN p.id AS id"),
    "structured_patients"
)
add(
    "How many visits occurred in 2023?",
    run_cypher("MATCH (v:Visit) WHERE v.admission_date CONTAINS '2023' RETURN count(v) AS total"),
    "structured_patients"
)
add(
    "How many open visits are there currently?",
    run_cypher("MATCH (v:Visit) WHERE v.status = 'OPEN' AND v.discharge_date IS NULL RETURN count(v) AS open_visits"),
    "structured_patients"
)
add(
    "How many visits have abnormal test results?",
    run_cypher("MATCH (v:Visit) WHERE toLower(v.test_results) = 'abnormal' RETURN count(v) AS total"),
    "structured_patients"
)
add(
    "How many reviews have been written from patients in Florida?",
    run_cypher("MATCH (p:Patient)-[:HAS]->(v:Visit)-[:WRITES]->(r:Review) MATCH (v)-[:AT]->(h:Hospital) WHERE toLower(h.state_name) = 'fl' RETURN count(r) AS total_reviews"),
    "structured_patients"
)


# physician questions with ground truth from Neo4j
print("Generating structured physician questions...")

add(
    "Which physician has the lowest average visit duration in days?",
    run_cypher("MATCH (p:Physician)-[:TREATS]->(v:Visit) WHERE v.admission_date IS NOT NULL AND v.discharge_date IS NOT NULL WITH p, avg(duration.inDays(date(v.admission_date), date(v.discharge_date)).days) AS avg_duration ORDER BY avg_duration ASC LIMIT 1 RETURN p.name AS physician, round(avg_duration, 2) AS avg_days"),
    "structured_physicians"
)
add(
    "Which physician has treated the most patients?",
    run_cypher("MATCH (p:Physician)-[:TREATS]->(v:Visit) RETURN p.name AS physician, count(v) AS total_visits ORDER BY total_visits DESC LIMIT 1"),
    "structured_physicians"
)
add(
    "Which physician has received the most reviews?",
    run_cypher("MATCH (p:Physician)-[:TREATS]->(v:Visit)-[:WRITES]->(r:Review) RETURN p.name AS physician, count(r) AS total_reviews ORDER BY total_reviews DESC LIMIT 1"),
    "structured_physicians"
)
add(
    "How many physicians are employed in the hospital system?",
    run_cypher("MATCH (p:Physician) RETURN count(p) AS total"),
    "structured_physicians"
)
add(
    "What is the average salary of physicians in the system?",
    run_cypher("MATCH (p:Physician) RETURN round(avg(p.salary), 2) AS avg_salary"),
    "structured_physicians"
)
add(
    "Which hospital employs the most physicians?",
    run_cypher("MATCH (h:Hospital)-[:EMPLOYS]->(p:Physician) RETURN h.name AS hospital, count(p) AS total ORDER BY total DESC LIMIT 1"),
    "structured_physicians"
)


# hospital questions with ground truth from Neo4j
print("Generating structured hospital questions...")

add(
    "Which hospitals are in the hospital system?",
    run_cypher("MATCH (h:Hospital) RETURN h.name AS hospital ORDER BY h.name"),
    "structured_hospitals"
)
add(
    "How many hospitals are in the system?",
    run_cypher("MATCH (h:Hospital) RETURN count(h) AS total"),
    "structured_hospitals"
)
add(
    "Which state has the most hospitals?",
    run_cypher("MATCH (h:Hospital) RETURN h.state_name AS state, count(h) AS total ORDER BY total DESC LIMIT 1"),
    "structured_hospitals"
)
add(
    "Which hospital has the most visits?",
    run_cypher("MATCH (v:Visit)-[:AT]->(h:Hospital) RETURN h.name AS hospital, count(v) AS total ORDER BY total DESC LIMIT 1"),
    "structured_hospitals"
)
add(
    "Which state had the largest percent increase in Medicaid visits from 2022 to 2023?",
    run_cypher("MATCH (v:Visit)-[:COVERED_BY]->(p:Payer) WHERE toLower(p.name) CONTAINS 'medicaid' WITH CASE WHEN v.admission_date CONTAINS '2022' THEN '2022' WHEN v.admission_date CONTAINS '2023' THEN '2023' END AS year, v MATCH (v)-[:AT]->(h:Hospital) WITH h.state_name AS state, year, count(v) AS visits WHERE year IS NOT NULL WITH state, sum(CASE WHEN year = '2022' THEN visits ELSE 0 END) AS v2022, sum(CASE WHEN year = '2023' THEN visits ELSE 0 END) AS v2023 WHERE v2022 > 0 WITH state, v2022, v2023, ((v2023 - v2022) * 100.0 / v2022) AS pct ORDER BY pct DESC LIMIT 1 RETURN state, round(pct, 2) AS pct_increase"),
    "structured_hospitals"
)
add(
    "What is the average duration in days for closed emergency visits?",
    run_cypher("MATCH (v:Visit) WHERE toLower(v.admission_type) = 'emergency' AND v.status = 'DISCHARGED' AND v.admission_date IS NOT NULL AND v.discharge_date IS NOT NULL RETURN round(avg(duration.inDays(date(v.admission_date), date(v.discharge_date)).days), 2) AS avg_days"),
    "structured_hospitals"
)
add(
    "What percentage of visits have reviews?",
    run_cypher("MATCH (v:Visit) WITH count(v) AS total MATCH (v2:Visit)-[:WRITES]->(r:Review) WITH total, count(DISTINCT v2) AS with_reviews RETURN round(with_reviews * 100.0 / total, 2) AS pct_with_reviews"),
    "structured_hospitals"
)


# review questions with ground truth generated by GPT-4o from actual reviews
print("Generating review questions...")

review_questions = [
    "What are patients saying about the nursing staff at Castaneda-Hardy?",
    "At which hospitals are patients complaining about billing and insurance issues?",
    "What do patients say about wait times at the hospitals?",
    "What are the most common complaints across all hospitals?",
    "What positive experiences do patients mention most often?",
    "What are patients saying about the quality of food at hospitals?",
    "How do patients rate the communication from physicians?",
    "What do patients say about the discharge process?",
    "Are patients satisfied with the cleanliness of the hospitals?",
    "What are patients saying about administrative processes?",
    "Which hospital has the best patient reviews overall?",
    "What are patients saying about the emergency care they received?",
    "How do patients describe their experience with billing departments?",
    "What improvements do patients most commonly suggest?",
    "What are patients saying about the facilities and equipment?",
]

for q in review_questions:
    result = generate_review_answer(q)
    add(q, result["answer"], "review", context=result["context"])

print(f"Review questions done. Total so far: {len(golden_dataset)}")


# edge case questions that test null values, missing data, and unusual scenarios
print("Generating edge cases...")

add(
    "What is the average billing for visits with zero duration?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) WHERE v.admission_date IS NOT NULL AND v.discharge_date IS NOT NULL AND duration.inDays(date(v.admission_date), date(v.discharge_date)).days = 0 RETURN round(avg(c.billing_amount), 2) AS avg_billing"),
    "edge_case"
)
add(
    "Are there any visits with missing chief complaints?",
    run_cypher("MATCH (v:Visit) WHERE v.chief_complaint IS NULL RETURN count(v) AS missing_complaints"),
    "edge_case"
)
add(
    "For visits that are not missing chief complaints, what percentage have reviews?",
    run_cypher("MATCH (v:Visit) WHERE v.chief_complaint IS NOT NULL WITH count(v) AS total MATCH (v2:Visit)-[:WRITES]->(r:Review) WHERE v2.chief_complaint IS NOT NULL WITH total, count(DISTINCT v2) AS with_reviews RETURN round(with_reviews * 100.0 / total, 2) AS pct"),
    "edge_case"
)
add(
    "What is the percentage of visits that have reviews for each hospital?",
    run_cypher("MATCH (v:Visit)-[:AT]->(h:Hospital) WITH h.name AS hospital, count(v) AS total MATCH (v2:Visit)-[:WRITES]->(r:Review) MATCH (v2)-[:AT]->(h2:Hospital) WITH hospital, total, h2.name AS h2name, count(DISTINCT v2) AS with_reviews WHERE hospital = h2name RETURN hospital, round(with_reviews * 100.0 / total, 2) AS pct ORDER BY pct DESC"),
    "edge_case"
)
add(
    "List every review for visits treated by physician 270. Don't leave any out.",
    run_cypher("MATCH (p:Physician {id: 270})-[:TREATS]->(v:Visit)-[:WRITES]->(r:Review) RETURN r.text AS review, r.patient_name AS patient"),
    "edge_case"
)


# questions the system should not be able to answer
print("Generating unanswerable questions...")

unanswerable = [
    ("What is the blood pressure reading for patient John Smith?", "This information is not available in the hospital system data."),
    ("What did Dr. Cooper say in his last staff meeting?", "This information is not available in the hospital system data."),
    ("What is the stock price of HCA Healthcare?", "This information is outside the scope of the hospital system data."),
    ("What is the weather like in Chicago today?", "This information is outside the scope of the hospital system data."),
    ("What medications was patient 456 prescribed?", "Prescription medication data is not available in this hospital system."),
    ("What is the hospital's annual revenue?", "Annual revenue data is not available in the hospital system."),
    ("Who is the CEO of the hospital?", "Executive information is not available in the hospital system data."),
    ("What are the visiting hours at City Hospital?", "Visiting hours information is not available in this system."),
    ("What is the malpractice history of physician 270?", "Malpractice history is not available in the hospital system data."),
    ("What is the patient satisfaction score for 2024?", "2024 data is not available in the hospital system."),
]

for q, a in unanswerable:
    add(q, a, "unanswerable", answerable=False)


# vague questions that could have multiple valid answers
print("Generating ambiguous questions...")

ambiguous = [
    "Which doctor is the best?",
    "What is the most popular hospital?",
    "Are patients happy?",
    "How is the care quality?",
    "Which hospital should I go to?",
    "Is the billing fair?",
    "How long do patients stay?",
    "What do people think about the hospitals?",
]

for q in ambiguous:
    result = generate_review_answer(q)
    add(q, result["answer"], "ambiguous", context=result["context"])


# questions that require traversing multiple relationships in the graph
print("Generating multi-hop questions...")

add(
    "Which hospital employs the physician who has treated the most patients?",
    run_cypher("MATCH (p:Physician)-[:TREATS]->(v:Visit) WITH p, count(v) AS total ORDER BY total DESC LIMIT 1 MATCH (h:Hospital)-[:EMPLOYS]->(p) RETURN h.name AS hospital, p.name AS physician, total AS visits_treated"),
    "multi_hop"
)
add(
    "What payer covers the most visits at the hospital with the highest billing?",
    run_cypher("MATCH (v:Visit)-[:AT]->(h:Hospital) MATCH (v)-[c:COVERED_BY]->(p:Payer) WITH h.name AS hospital, p.name AS payer, sum(c.billing_amount) AS total, count(v) AS visits ORDER BY total DESC LIMIT 1 RETURN hospital, payer, visits"),
    "multi_hop"
)
add(
    "Which state has the highest average billing amount per visit?",
    run_cypher("MATCH (v:Visit)-[c:COVERED_BY]->(p:Payer) MATCH (v)-[:AT]->(h:Hospital) RETURN h.state_name AS state, round(avg(c.billing_amount), 2) AS avg_billing ORDER BY avg_billing DESC LIMIT 1"),
    "multi_hop"
)
add(
    "Which physician works at the hospital with the most patient complaints about billing?",
    run_cypher("MATCH (v:Visit)-[:AT]->(h:Hospital) MATCH (v)-[:WRITES]->(r:Review) WHERE toLower(r.text) CONTAINS 'billing' WITH h.name AS hospital, count(r) AS complaints ORDER BY complaints DESC LIMIT 1 MATCH (h2:Hospital {name: hospital})-[:EMPLOYS]->(p:Physician) RETURN hospital, p.name AS physician LIMIT 5"),
    "multi_hop"
)


# save to json file
output_path = "golden_dataset.json"
with open(output_path, "w") as f:
    json.dump(golden_dataset, f, indent=2)

print(f"\nGolden dataset generated successfully.")
print(f"Total questions: {len(golden_dataset)}")
print(f"Saved to: {output_path}")

categories = {}
for item in golden_dataset:
    cat = item["category"]
    categories[cat] = categories.get(cat, 0) + 1

print("\nBreakdown by category:")
for cat, count in sorted(categories.items()):
    print(f"  {cat}: {count}")