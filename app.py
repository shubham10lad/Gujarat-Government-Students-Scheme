import os
import json
import uuid
from datetime import datetime
import numpy as np
import ollama
from pypdf import PdfReader
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Configuration
PDF_FOLDER = "pdfs"
HISTORY_FILE = "chat_history.json"
CHAT_MODEL = "llama3.2"          # Make sure you ran: ollama pull llama3.2
EMBED_MODEL = "nomic-embed-text" # Make sure you ran: ollama pull nomic-embed-text

knowledge_base = []

def chunk_text(text, chunk_size=600, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def load_and_learn_pdfs():
    global knowledge_base
    knowledge_base = []

    if not os.path.exists(PDF_FOLDER):
        os.makedirs(PDF_FOLDER)
        print(f"Created '{PDF_FOLDER}' folder. Please add your scheme PDFs there.")
        return

    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    if not pdf_files:
        print("No PDFs found in the 'pdfs' folder.")
        return

    print(f"Learning from {len(pdf_files)} PDF(s)...")
    for filename in pdf_files:
        filepath = os.path.join(PDF_FOLDER, filename)
        reader = PdfReader(filepath)
        full_text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                full_text += extracted + "\n"

        chunks = chunk_text(full_text)
        for chunk in chunks:
            if chunk.strip():
                response = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)
                knowledge_base.append({
                    "source": filename,
                    "text": chunk.strip(),
                    "embedding": np.array(response["embedding"])
                })
    print(f"Successfully learned {len(knowledge_base)} knowledge chunks from PDFs!")

def retrieve_relevant_context(query, top_k=4):
    if not knowledge_base:
        return "No PDF documents loaded yet."

    query_embed = np.array(ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"])

    scored_chunks = []
    for item in knowledge_base:
        sim = np.dot(query_embed, item["embedding"]) / (
            np.linalg.norm(query_embed) * np.linalg.norm(item["embedding"])
        )
        scored_chunks.append((sim, item["source"], item["text"]))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_chunks = scored_chunks[:top_k]

    return "\n\n".join([f"[From {src}]: {txt}" for _, src, txt in top_chunks])

def load_sessions():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and data and "messages" not in data[0]:
                    return [{
                        "id": str(uuid.uuid4()),
                        "title": data[0]["content"][:35] + "...",
                        "timestamp": "",
                        "messages": data
                    }]
                return data
        except Exception:
            return []
    return []

def save_sessions(sessions):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, indent=2, ensure_ascii=False)

# --- ROUTES ---

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/history", methods=["GET"])
def get_history():
    sessions = load_sessions()
    return jsonify(list(reversed(sessions)))

@app.route("/history/<session_id>", methods=["GET"])
def get_single_session(session_id):
    sessions = load_sessions()
    for s in sessions:
        if s["id"] == session_id:
            return jsonify(s)
    return jsonify({"error": "Session not found"}), 404

@app.route("/history/<session_id>", methods=["DELETE"])
def delete_single_session(session_id):
    sessions = [s for s in load_sessions() if s["id"] != session_id]
    save_sessions(sessions)
    return jsonify({"status": "deleted"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json or {}
    user_message = data.get("message", "").strip()
    session_id = data.get("session_id")

    if not user_message:
        return jsonify({"reply": "Please type a question!"})

    sessions = load_sessions()
    current_session = None

    if session_id:
        for s in sessions:
            if s["id"] == session_id:
                current_session = s
                break

    if not current_session:
        session_id = str(uuid.uuid4())
        title = user_message[:38] + ("..." if len(user_message) > 38 else "")
        current_session = {
            "id": session_id,
            "title": title,
            "timestamp": datetime.now().strftime("%d %b, %I:%M %p"),
            "messages": []
        }
        sessions.append(current_session)

    pdf_context = retrieve_relevant_context(user_message)

    system_prompt = (
        "You are Sahayak, a friendly student counselor for the Gujarat Government Students Scheme Portal. "
        "Reply naturally like a real human chatting—warm, concise, and clear. "
        "Match the user's message length: "
        "- If the user says hi, hello, introduces themselves, or asks a simple/short question, give a short 1-2 sentence reply (for example: 'Hy Shubham! How can I help you today?'). "
        "- If the user asks a specific scheme question (eligibility, documents, benefits, steps), give a clear, direct answer without unnecessary filler or repeating the whole portal intro. "
        "- Never mention 'based on the provided context/PDF' or sound robotic. "
        "Use the Scheme Information below and our past conversation accurately. If something is not in the scheme info, briefly say so and point to the Digital Gujarat portal.\n\n"
        f"--- SCHEME INFORMATION ---\n{pdf_context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    for msg in current_session["messages"][-10:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    is_short_input = len(user_message.split()) <= 5
    try:
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=messages,
            options={
                "temperature": 0.6,
                "num_predict": 90 if is_short_input else 320,
            },
        )
        bot_reply = response["message"]["content"].strip()
    except Exception as e:
        return jsonify({"reply": f"Sorry, I'm having trouble connecting to Ollama right now. Error: {str(e)}"})

    current_session["messages"].append({"role": "user", "content": user_message})
    current_session["messages"].append({"role": "assistant", "content": bot_reply})
    save_sessions(sessions)

    return jsonify({"reply": bot_reply, "session_id": session_id})

if __name__ == "__main__":
    load_and_learn_pdfs()
    app.run(debug=True, port=5000)