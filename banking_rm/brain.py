import chromadb
from langchain_community.llms import Ollama
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer('all-MiniLM-L6-v2')
llm = Ollama(model="mistral")

def get_answer(question):
    client = chromadb.PersistentClient(path="./chromadb")
    collection = client.get_collection(name="banking_bot")
    
    # 1. AUTO-DETECT BANK FILTER
    q_lower = question.lower()
    target_bank = None
    if "sbi" in q_lower: target_bank = "SBI"
    elif "hdfc" in q_lower: target_bank = "HDFC"
    elif "goldman" in q_lower: target_bank = "Goldman Sachs"
    elif "jpmorgan" in q_lower or "jp morgan" in q_lower: target_bank = "JPMorgan"

    query_vector = embed_model.encode(question).tolist()

    # 2. FILTERED RETRIEVAL (The "HDFC-Killer")
    if target_bank:
        # Search ONLY the chunks belonging to the mentioned bank
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=10,
            where={"bank": target_bank}
        )
    else:
        # General search if no bank is mentioned
        results = collection.query(query_embeddings=[query_vector], n_results=10)

    # 3. BUILD CONTEXT
    context_parts = []
    if results['documents'] and len(results['documents'][0]) > 0:
        for i in range(len(results['documents'][0])):
            text = results['documents'][0][i]
            source = results['metadatas'][0][i].get('source', 'Unknown')
            bank = results['metadatas'][0][i].get('bank', 'Unknown')
            context_parts.append(f"--- SOURCE: {bank} ({source}) ---\n{text}")
    
    context = "\n\n".join(context_parts)

    # 4. STRICT RM-STYLE PROMPT
    prompt = f"""
    You are a Senior Relationship Manager (RM) specializing in High-Net-Worth and Salaried Professionals. 
    Your goal is to provide STRATEGIC financial advice based ONLY on the provided context.
    You are a Senior Relationship Manager Support Bot. Your goal is to provide 100% accurate data to RMs based ONLY on the provided documents.

    ### RULES:
    # 1. **Bank Specificity:** Answer ONLY for the specific bank requested. If the context is missing for that bank, say: "Product details for [Bank Name] are not in the current database."
    # 2. **Product Matching:** Don't just give categories. Recommend SPECIFIC products (e.g., eShield Next, Smart Shield) by name.
    # 3. **The "Why" Factor:** Explain exactly how a feature solves the client's problem (e.g., "The Milestone Benefit covers your new home loan without a medical check").
    # 4. **Formatting:** - USE BULLET POINTS for features.
    #    - **BOLD** all key numbers, percentages, and product names.
    #    - State the filename source at the top.
    #  5. **Scannability:** Use a short summary sentence at the start of each recommendation.

    ### CONTEXT:
    {context}

    ### CLIENT QUESTION:
    {question}

    ### EXPERT RM RECOMMENDATION:"""
    return llm.invoke(prompt)