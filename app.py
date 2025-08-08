from groq import Groq
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import os
import time
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -------- Load environment variables --------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# -------- Flask app setup --------
app = Flask(__name__)
CORS(app)

# -------- Initialize Groq client --------
groq = Groq(api_key=groq_api_key)

# -------- Chat history store --------
chat_sessions = {}
CHAT_TIMEOUT = 20 * 60  # 20 minutes

# -------- Load embedding model --------
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim


# -------- Load knowledge.txt into FAISS --------
def load_knowledge_to_faiss(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = [text[i : i + 500] for i in range(0, len(text), 500)]
    embeddings = embedder.encode(
        chunks, convert_to_numpy=True, show_progress_bar=False
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, chunks


# -------- Retrieve relevant chunks --------
def retrieve_context(query, k=3):
    query_vector = embedder.encode([query], convert_to_numpy=True).astype("float32")
    D, I = vector_index.search(query_vector, k)
    results = [knowledge_chunks[i] for i in I[0] if i < len(knowledge_chunks)]
    return "\n".join(results)


# Load the knowledge base once at startup
vector_index, knowledge_chunks = load_knowledge_to_faiss("knowledge.txt")


# -------- Chat endpoint --------
@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_input = data.get("message", "")
    session_id = data.get("session_id", "default")

    if not user_input:
        return jsonify({"error": "No message provided"}), 400

    cleanup_sessions()

    if session_id not in chat_sessions:
        chat_sessions[session_id] = {"history": [], "last_access": time.time()}

    chat_sessions[session_id]["last_access"] = time.time()
    history = chat_sessions[session_id]["history"]

    context = retrieve_context(user_input)

    messages = [
        {
            "role": "system",
            "content": f"You are a chatbot AI for Fedkiit website. Use this knowledge base:\n{context}",
        }
    ]
    for role, msg in history:
        messages.append({"role": role, "content": msg})
    messages.append({"role": "user", "content": user_input})

    try:
        response = groq.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.7,
            max_tokens=500,
        )

        bot_reply = response.choices[0].message.content

        history.append(("user", user_input))
        history.append(("assistant", bot_reply))

        return jsonify({"response": bot_reply})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -------- Session cleanup --------
def cleanup_sessions():
    now = time.time()
    expired = [
        sid
        for sid, data in chat_sessions.items()
        if now - data["last_access"] > CHAT_TIMEOUT
    ]
    for sid in expired:
        del chat_sessions[sid]


# -------- Health check route for Render --------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


# -------- Main entry point --------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # Render sets PORT env var
    app.run(host="0.0.0.0", port=port, debug=False)
