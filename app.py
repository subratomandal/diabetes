import os

from flask import Flask, Response, jsonify, render_template, request

from model import Model

app = Flask(__name__)
model = Model()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/status")
def status():
    return jsonify(model.status())


@app.post("/ask")
def ask():
    question = (request.get_json(silent=True) or {}).get("query", "").strip()[:500]
    if not question:
        return jsonify({"error": "empty question"}), 400
    if not model.ready:
        return jsonify({"error": model.error or "model is still loading"}), 503

    return Response(model.stream(question), mimetype="text/plain",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), threaded=True)
