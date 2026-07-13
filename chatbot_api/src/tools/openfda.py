import requests
from langchain.agents import tool

@tool
def search_drug_info(drug_name: str) -> str:
    """
    Fetch drug information from OpenFDA including indications,
    warnings, and dosage. Use when the user asks about a specific
    drug, medication, side effects, or drug safety information.
    Input should be the drug or medication name.
    """
    resp = requests.get(
        "https://api.fda.gov/drug/label.json",
        params={"search": f"openfda.brand_name:{drug_name}", "limit": 1}
    )

    if resp.status_code != 200 or not resp.json().get("results"):
        # try generic name
        resp = requests.get(
            "https://api.fda.gov/drug/label.json",
            params={"search": f"openfda.generic_name:{drug_name}", "limit": 1}
        )

    if resp.status_code != 200 or not resp.json().get("results"):
        return f"No FDA drug information found for: {drug_name}"

    result = resp.json()["results"][0]
    indications = result.get("indications_and_usage", ["N/A"])[0][:500]
    warnings = result.get("warnings", ["N/A"])[0][:500]
    dosage = result.get("dosage_and_administration", ["N/A"])[0][:300]

    return (
        f"Drug: {drug_name.title()}\n"
        f"Indications: {indications}\n"
        f"Warnings: {warnings}\n"
        f"Dosage: {dosage}"
    )