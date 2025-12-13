from flask import Flask, request, jsonify
from camel_tools.morphology.database import MorphologyDB
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.tokenizers.word import simple_word_tokenize
from pyarabic.araby import strip_tashkeel
import re

app = Flask(__name__)

print("Loading morphology database...")
db = MorphologyDB.builtin_db()
analyzer = Analyzer(db)
print("Morphology database loaded.")


# -------------------------------
# Helper: Clean Arabic Only
# -------------------------------
def keep_arabic(text):
    """Remove all non-Arabic characters."""
    return re.sub(r'[^ء-يٓٱآإأةؤئًٌٍَُِّٰ ]+', '', text).strip()


# -------------------------------
# Extract clean root
# -------------------------------
def extract_root(best_analysis):
    root = best_analysis.get("root", "")

    # Remove invalid roots
    invalid_roots = ["", "0", "#", "##", "###", "####"]
    if root in invalid_roots:
        return None

    # Remove '#' characters
    root = root.replace("#", "")

    # Add dots between letters if needed
    if len(root) > 1 and "." not in root:
        root = ".".join(root)

    return root


# -------------------------------
# Clean segmentation
# -------------------------------
def build_segment(best_analysis, original_token):
    """Return clean word without CamelTools garbage tags."""
    parts = []

    prefix_fields = ["prc3", "prc2", "prc1", "prc0"]

    for p in prefix_fields:
        cleaned = keep_arabic(best_analysis.get(p, ""))
        if cleaned:
            parts.append(cleaned)

    stem = keep_arabic(best_analysis.get("stem", ""))
    if stem:
        parts.append(stem)

    enc = keep_arabic(best_analysis.get("enc0", ""))
    if enc:
        parts.append(enc)

    if not parts:
        return original_token

    # join Arabic without "+"
    return "".join(parts)


# -------------------------------
# /analyze endpoint
# -------------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Please send JSON with a 'text' key"}), 400

    text = strip_tashkeel(data["text"])
    tokens = simple_word_tokenize(text)

    results = []

    for token in tokens:
        analyses = analyzer.analyze(token)

        if analyses:
            best = analyses[0]

            segment_value = build_segment(best, token)
            root_value = extract_root(best)

            item = {
                "token": token,
                "lemma": keep_arabic(best.get("lex", token)),
                "segment": segment_value
            }

            if root_value:
                item["root"] = root_value

            results.append(item)

        else:
            results.append({
                "token": token,
                "lemma": token,
                "segment": token,
                "error": "Not analyzed"
            })

    return jsonify({"tokens": results})


# -------------------------------
# Health check
# -------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    print("=" * 50)
    print("Clean Arabic NLP API running at http://127.0.0.1:5005")
    print("POST to /analyze with {'text': '...'}")
    print("=" * 50)
    port = int(os.environ.get("PORT", 5005))
    app.run(host="0.0.0.0", port=port)
