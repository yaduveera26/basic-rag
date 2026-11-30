import os
import numpy as np
import ollama
import fitz

DOCS_DIR = "docs"

LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "all-minilm"

# 1. Load Documents

def load_documents():
    documents = []
    for filename in os.listdir(DOCS_DIR):
        path = os.path.join(DOCS_DIR,filename)

        if filename.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        elif filename.endswith(".pdf"):
            pdf = fitz.open(path)
            text = "\n".join(page.get_text() for page in pdf)
        else:
            continue
        documents.append({
            "text":text,
            "source":filename
        })
    return documents

# 2. Split Documnets

def chunk_text(text, chunk_size=180, overlap=30):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

# 3. Generate Embeddings

def get_embedding(text):

    response = ollama.embed(
        model = EMBED_MODEL,
        input = text
    )

    return response["embeddings"][0]

# 4. Build vector database

def build_vector_store():

    documents = load_documents()

    print("\n=== LOADED DOCUMENTS ===")

    for doc in documents:
        print("Filename:", doc["source"])
        print("Characters:", len(doc["text"]))
        print("Content:", doc["text"][:200])

    chunks = []

    for document in documents:

        text_chunks = chunk_text(document["text"])

        for chunk in text_chunks:

            chunks.append({
                "text": chunk,
                "source": document["source"]
            })

    print("\n=== GENERATED CHUNKS ===")

    for i, chunk in enumerate(chunks):
        print(f"Chunk {i}: {chunk['source']}")
        print(chunk["text"])

    vectors = []

    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        vectors.append(vector)

    print(f"\nTotal documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    return chunks, np.array(vectors)

# 5. Retrieve relevant documents

def retrieve(query, chunks, vectors, top_k=3):

    query_vector = np.array(get_embedding(query))

    # Cosine Similarity

    similarities = np.dot(vectors, query_vector) / (
        np.linalg.norm(vectors, axis=1)
        * np.linalg.norm(query_vector)
        + 1e-10
    )

    # Get top matching chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "text": chunks[index]["text"],
            "source": chunks[index]["source"],
            "score": float(similarities[index])
        })

    return results

# 6. Generate answer using LLM

def generate_answer(query, retrieved_docs):
     context = "\n\n".join(
         f"Source: {doc['source']}\n{doc['text']}"
         for doc in retrieved_docs
     )

     prompt = f""" 
     You are a helpful assistant.
     Answer the question using ONLY the context below.
      
     If the answer is not present in the context, say that you do not have enough information.
     Context: {context}
     Question: {query}
     Answer:
     """
     print("\nDEBUG: Incoming question:", repr(query))
     print("\nDEBUG: Retrieved context:", repr(context))
     print("\nDEBUG: Final prompt:", repr(prompt))
     response = ollama.chat(
         model=LLM_MODEL,
         messages=[
             {
                 "role": "user",
                 "content": prompt
             }
         ]
     )

     return response["message"]["content"]

# 7. Main application

def main():

    print("Building RAG system....")

    chunks, vectors = build_vector_store()

    print("\nRAG system ready!")
    print("Ask questions about your documents.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break
        
        retrieved_docs = retrieve(
            query,
            chunks,
            vectors
        )
        print("\nDEBUG: Retrieved documents")

        for doc in retrieved_docs:
            print("Source:", doc["source"])
            print("Text:", repr(doc["text"]))
            print("Score:", doc["score"])

        print("\nRetrieved context:")

        for doc in retrieved_docs:
            print(
                f"\n[{doc['source']}] "
                f"Score: {doc['score']:.4f}"
            )
            print(doc["text"])

        answer = generate_answer(
            query,
            retrieved_docs
        )

        print("\nAI:", answer)
        print("\n"+"="*60)

if __name__ == "__main__":
    main()