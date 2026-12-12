import logging
import os
import threading

from flask import Flask, jsonify, request
from transformers import pipeline

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")

generator = None
model_lock = threading.Lock()


def get_generator():
    """Load the model once, the first time it is needed."""
    global generator

    if generator is None:
        with model_lock:
            if generator is None:
                app.logger.info("Loading model: %s", MODEL_ID)
                generator = pipeline(
                    "text-generation",
                    model=MODEL_ID,
                    device=-1,  # Run on CPU
                )
                app.logger.info("Model loaded")

    return generator


@app.get("/")
def home():
    return (
        "AI server is running. Send a POST request with a JSON "
        "message to /chat."
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Send a non-empty 'message' string."}), 400

    try:
        model = get_generator()

        result = model(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful, clear, and accurate assistant. "
                        "If you are unsure, say so."
                    ),
                },
                {"role": "user", "content": message.strip()},
            ],
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
        )

        conversation = result[0]["generated_text"]
        reply = conversation[-1]["content"].strip()

        return jsonify({"reply": reply})

    except Exception:
        app.logger.exception("Model inference failed")
        return jsonify({"error": "The model failed to generate a reply."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port)
