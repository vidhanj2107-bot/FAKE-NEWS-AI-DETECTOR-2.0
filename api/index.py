"""
index.py — Flask API for Fake News Detection + Plagiarism Checking + Text Analysis
Endpoints:
  POST /api/predict     — Classify text as REAL/FAKE with confidence
  POST /api/plagiarism  — Check text similarity against known corpus
  POST /api/analyze     — Combined analysis (predict + plagiarism + readability + sentiment)
  GET  /api/stats       — Return model and system statistics
"""

import os
import re
import math
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__, static_folder="../public", static_url_path="")
CORS(app)

# ─── Load Models ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "features_config.pkl"), "rb"))


# ─── Feature Engineering (must match train_model.py exactly) ──────────────
def extract_features(text_series):
    """Extract the same 20 features used during training."""
    features = pd.DataFrame()

    features["char_count"] = text_series.str.len()
    features["word_count"] = text_series.str.split().str.len()
    features["avg_word_len"] = features["char_count"] / features["word_count"].replace(0, 1)
    features["sentence_count"] = text_series.apply(lambda t: max(len(re.split(r"[.!?]+", t)) - 1, 1))
    features["avg_sentence_len"] = features["word_count"] / features["sentence_count"]

    features["caps_ratio"] = text_series.apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    )
    features["all_caps_words"] = text_series.apply(
        lambda t: sum(1 for w in t.split() if w.isupper() and len(w) > 1)
    )
    features["caps_word_ratio"] = features["all_caps_words"] / features["word_count"].replace(0, 1)
    features["starts_with_caps_word"] = text_series.apply(
        lambda t: 1 if t.split()[0].isupper() and len(t.split()[0]) > 1 else 0 if t.split() else 0
    )

    features["exclamation_count"] = text_series.str.count("!")
    features["question_count"] = text_series.str.count(r"\?")
    features["period_count"] = text_series.str.count(r"\.")
    features["punctuation_density"] = text_series.apply(
        lambda t: sum(1 for c in t if c in "!?.,:;\"'") / max(len(t), 1)
    )

    sensational_words = [
        "shocking", "urgent", "breaking", "secret", "exposed", "revealed",
        "miracle", "guaranteed", "instantly", "forever", "click", "free",
        "banned", "deadly", "terrifying", "unbelievable", "proof", "hoax",
        "conspiracy", "anonymous", "leaked", "bombshell", "exclusive",
        "warning", "alert", "confirmed", "cure", "trick", "discover",
        "hidden", "mysterious", "supernatural", "incredible",
    ]
    pattern = "|".join(sensational_words)
    features["sensational_count"] = text_series.str.lower().str.count(pattern)
    features["sensational_ratio"] = features["sensational_count"] / features["word_count"].replace(0, 1)

    credible_words = [
        "according to", "percent", "reported", "study", "published",
        "research", "data", "survey", "analysis", "statistics",
        "officials", "announced", "ministry", "commission", "authority",
        "quarter", "billion", "million", "annual", "fiscal",
    ]
    cred_pattern = "|".join(credible_words)
    features["credible_cue_count"] = text_series.str.lower().str.count(cred_pattern)

    features["has_numbers"] = text_series.str.contains(r"\d+", regex=True).astype(int)
    features["number_count"] = text_series.apply(lambda t: len(re.findall(r"\d+", t)))
    features["has_percentage"] = text_series.str.contains(r"\d+\s*percent|\d+%", regex=True).astype(int)

    features["lexical_diversity"] = text_series.apply(
        lambda t: len(set(t.lower().split())) / max(len(t.split()), 1)
    )

    return features.values


# ─── Readability Analysis ─────────────────────────────────────────────────
def count_syllables(word):
    """Approximate syllable count for a word."""
    word = word.lower().strip()
    if len(word) <= 3:
        return 1
    count = 0
    vowels = "aeiouy"
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def compute_readability(text):
    """Compute readability metrics."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = text.split()
    word_count = len(words)
    sentence_count = max(len(sentences), 1)

    if word_count == 0:
        return {"score": 0, "grade": "N/A", "level": "N/A"}

    syllable_count = sum(count_syllables(w) for w in words)
    avg_sentence_len = word_count / sentence_count
    avg_syllables = syllable_count / word_count

    # Flesch Reading Ease
    flesch = 206.835 - (1.015 * avg_sentence_len) - (84.6 * avg_syllables)
    flesch = max(0, min(100, flesch))

    # Grade level
    if flesch >= 80:
        grade, level = "Easy", "6th Grade"
    elif flesch >= 65:
        grade, level = "Standard", "8th Grade"
    elif flesch >= 50:
        grade, level = "Moderate", "10th Grade"
    elif flesch >= 30:
        grade, level = "Difficult", "College"
    else:
        grade, level = "Very Difficult", "Graduate"

    return {
        "score": round(flesch, 1),
        "grade": grade,
        "level": level,
        "avg_sentence_length": round(avg_sentence_len, 1),
        "avg_syllables_per_word": round(avg_syllables, 2),
    }


# ─── Sentiment Analysis (rule-based, no external deps) ───────────────────
POSITIVE_WORDS = {
    "good", "great", "excellent", "positive", "improved", "growth", "success",
    "successful", "win", "won", "victory", "progress", "achievement", "benefit",
    "promising", "approved", "launched", "innovative", "efficient", "record",
    "recovery", "strengthened", "boosted", "strong", "stable", "increase",
    "increased", "better", "best", "surged", "awarded", "honored", "celebrated",
    "breakthrough", "milestone", "expanded", "advanced", "effective",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "crisis", "disaster", "failed", "failure",
    "decline", "declined", "crash", "crashed", "death", "deaths", "killed",
    "dying", "destroyed", "destruction", "collapse", "collapsed", "threat",
    "danger", "dangerous", "risk", "warning", "worse", "worst", "loss",
    "lost", "displaced", "fraud", "scam", "fake", "hoax", "conspiracy",
    "banned", "exposed", "deadly", "harmful", "damaged", "corruption",
    "violated", "attack", "attacked", "conflict", "recession", "poverty",
}


def analyze_sentiment(text):
    """Simple rule-based sentiment analyzer."""
    words = set(re.findall(r"\b[a-z]+\b", text.lower()))
    pos = words & POSITIVE_WORDS
    neg = words & NEGATIVE_WORDS

    pos_count = len(pos)
    neg_count = len(neg)
    total = pos_count + neg_count

    if total == 0:
        return {"label": "Neutral", "score": 0, "positive_words": [], "negative_words": []}

    score = (pos_count - neg_count) / total  # -1 to 1
    if score > 0.2:
        label = "Positive"
    elif score < -0.2:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "label": label,
        "score": round(score, 2),
        "positive_words": sorted(list(pos))[:8],
        "negative_words": sorted(list(neg))[:8],
    }


# ─── Text Analysis ────────────────────────────────────────────────────────
def analyze_text_features(text):
    """Return human-readable analysis of text characteristics."""
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    caps_count = sum(1 for w in words if w.isupper() and len(w) > 1)
    caps_ratio = caps_count / max(word_count, 1)
    exclamation_count = text.count("!")

    sensational_words = [
        "shocking", "urgent", "breaking", "secret", "exposed", "revealed",
        "miracle", "guaranteed", "instantly", "forever", "click", "free",
        "banned", "deadly", "terrifying", "proof", "hoax", "conspiracy",
        "warning", "alert", "trick", "cure",
    ]
    found_sensational = [w for w in sensational_words if w in text.lower()]

    credible_cues = [
        "according to", "percent", "reported", "study", "published",
        "research", "data", "survey", "analysis", "officials", "announced",
    ]
    found_credible = [w for w in credible_cues if w in text.lower()]

    numbers = re.findall(r"\d+", text)

    # Check for unverified sourcing
    unverified_patterns = [
        "anonymous", "unnamed", "unverified", "unconfirmed",
        "sources say", "reportedly", "allegedly", "viral",
        "forwarded message", "chain message", "whatsapp forward",
    ]
    found_unverified = [p for p in unverified_patterns if p in text.lower()]

    indicators = []

    # Red flags
    if caps_ratio > 0.3:
        indicators.append({"type": "warning", "text": f"Excessive ALL CAPS usage ({caps_count} words)", "weight": "high"})
    elif caps_ratio > 0.1:
        indicators.append({"type": "warning", "text": f"Some ALL CAPS words detected ({caps_count} words)", "weight": "medium"})

    if exclamation_count > 2:
        indicators.append({"type": "warning", "text": f"Multiple exclamation marks ({exclamation_count})", "weight": "medium"})
    elif exclamation_count > 0:
        indicators.append({"type": "info", "text": f"Contains exclamation marks ({exclamation_count})", "weight": "low"})

    if found_sensational:
        indicators.append({"type": "warning", "text": f"Sensational language: {', '.join(found_sensational[:5])}", "weight": "high"})

    if found_unverified:
        indicators.append({"type": "warning", "text": f"Unverified sourcing: {', '.join(found_unverified[:3])}", "weight": "high"})

    if word_count < 10:
        indicators.append({"type": "info", "text": "Very short text — limited analysis possible", "weight": "low"})

    # Green flags
    if found_credible:
        indicators.append({"type": "positive", "text": f"Credibility cues: {', '.join(found_credible[:5])}", "weight": "high"})

    if numbers:
        indicators.append({"type": "positive", "text": f"Contains specific data/numbers ({len(numbers)} found)", "weight": "medium"})

    if word_count > 20:
        indicators.append({"type": "positive", "text": f"Reasonable article length ({word_count} words)", "weight": "low"})

    # Unique word diversity
    unique_words = set(text.lower().split())
    diversity = len(unique_words) / max(word_count, 1)
    if diversity < 0.5 and word_count > 15:
        indicators.append({"type": "warning", "text": "Low lexical diversity — repetitive language", "weight": "medium"})
    elif diversity > 0.8 and word_count > 10:
        indicators.append({"type": "positive", "text": "High lexical diversity — varied vocabulary", "weight": "low"})

    if not indicators:
        indicators.append({"type": "info", "text": "No strong signals detected in text features", "weight": "low"})

    return {
        "word_count": word_count,
        "caps_ratio": round(caps_ratio * 100, 1),
        "exclamation_count": exclamation_count,
        "sensational_words": found_sensational,
        "credible_cues": found_credible,
        "unverified_sources": found_unverified,
        "number_count": len(numbers),
        "lexical_diversity": round(diversity * 100, 1),
        "indicators": indicators,
    }


# ─── Plagiarism Corpus ────────────────────────────────────────────────────
PLAGIARISM_CORPUS = [
    "The Reserve Bank of India kept interest rates steady at 6.5 percent after its monetary policy meeting concluded on Friday.",
    "NASA's James Webb Space Telescope captured unprecedented images of a distant galaxy, revealing new insights about early universe formation.",
    "The Prime Minister inaugurated a 1,350 kilometer expressway connecting New Delhi to Mumbai, reducing travel time to 12 hours.",
    "Scientists at MIT developed a new solar panel design that increases energy conversion efficiency by 25 percent compared to current models.",
    "Parliament passed the National Education Reform Bill after extensive debate, introducing major changes to the examination system.",
    "India's GDP growth rate accelerated to 7.2 percent in the third quarter, exceeding economists' forecasts of 6.8 percent.",
    "ISRO successfully launched its latest communication satellite GSAT-24 into geostationary orbit from the Satish Dhawan Space Centre.",
    "The Supreme Court delivered a landmark ruling on digital privacy, establishing new precedents for data protection in the country.",
    "A major automobile manufacturer announced plans to invest 2 billion dollars in a new electric vehicle manufacturing facility.",
    "Climate scientists published a comprehensive report showing Arctic ice coverage declined by 13 percent per decade since 1979.",
    "The World Health Organization updated its guidelines on antibiotic usage, recommending reduced prescription for mild infections.",
    "A clinical trial involving 3,000 participants showed promising results for a new Alzheimer's treatment targeting amyloid plaques.",
    "The stock market reached a historic milestone as the benchmark index crossed 75,000 points for the first time.",
    "Researchers at Stanford University created a biodegradable plastic alternative derived from plant-based cellulose materials.",
    "India won the Cricket World Cup with a dominant 7-wicket victory in the final against Australia at the Narendra Modi Stadium.",
    "The unemployment rate fell to 4.1 percent in the latest quarter, the lowest level recorded in the past five years.",
    "A new archaeological excavation in Egypt's Valley of the Kings revealed a previously unknown tomb dating back 3,400 years.",
    "Foreign direct investment into the country surged by 15 percent year over year, driven by technology and manufacturing sectors.",
    "The European Central Bank raised its key interest rate by 25 basis points to combat persistent inflation in the eurozone.",
    "A peer-reviewed study published in The Lancet found that regular moderate exercise reduces cardiovascular disease risk by 30 percent.",
    "The International Space Station marked its 25th anniversary of continuous human habitation in low Earth orbit.",
    "Consumer inflation eased to 4.2 percent in the latest reading, providing room for potential monetary policy adjustments.",
    "A team of oceanographers documented record-high sea surface temperatures across the North Atlantic during the summer months.",
    "The education board announced annual examination results with an overall pass rate of 87 percent across all districts.",
    "Geologists published findings in Science journal revealing new seismic activity patterns along the San Andreas fault line.",
    "The government announced new subsidies for renewable energy projects, targeting 500 gigawatts of installed capacity by 2030.",
    "Floods in southeastern Bangladesh displaced over 100,000 people, with international relief agencies coordinating rescue operations.",
    "The United Nations General Assembly convened to vote on a comprehensive climate resolution backed by 140 member nations.",
    "South Korea's semiconductor exports surged by 56 percent in the first half of the year, reaching a record 85 billion dollars.",
    "A new metro rail line connecting the international airport to the city center is scheduled for completion by the end of next year.",
    "The European Parliament approved landmark legislation regulating artificial intelligence applications across all member states.",
    "Apple reported record quarterly revenue of 85.8 billion dollars, driven by strong iPhone and services segment performance.",
    "A new study published in JAMA found that daily meditation reduces symptoms of anxiety and depression by 40 percent.",
    "The construction of the world's largest solar farm in Rajasthan will generate 2.5 gigawatts of clean energy annually.",
    "SpaceX successfully launched its Starship rocket on its fifth test flight, achieving a controlled landing for the first time.",
    "The national cricket team set a new record for the highest team score in a T20 international match with 298 runs.",
    "Researchers at the University of Tokyo developed a flexible electronic skin that can detect pressure, temperature, and humidity.",
    "Global electric vehicle sales surpassed 10 million units in the first half of the year, a 35 percent increase from the previous year.",
    "The WHO declared that global life expectancy has increased by 5 years over the past two decades, reaching 73.4 years.",
    "India's Unified Payments Interface processed 12 billion transactions in a single month, a new record for digital payments.",
]

# Build TF-IDF for plagiarism corpus
plag_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
plag_matrix = plag_vectorizer.fit_transform(PLAGIARISM_CORPUS)


def check_plagiarism(text, threshold=0.12):
    """Check input text against the corpus for similarity."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    if not sentences:
        return {"overall_score": 0, "matches": [], "sentence_count": 0, "matched_count": 0}

    results = []
    total_similarity = 0

    for sentence in sentences:
        sent_vec = plag_vectorizer.transform([sentence])
        similarities = cosine_similarity(sent_vec, plag_matrix)[0]
        max_idx = int(np.argmax(similarities))
        max_sim = float(similarities[max_idx])

        if max_sim >= threshold:
            results.append({
                "input_sentence": sentence,
                "matched_source": PLAGIARISM_CORPUS[max_idx][:150] + ("..." if len(PLAGIARISM_CORPUS[max_idx]) > 150 else ""),
                "similarity": round(max_sim * 100, 1),
            })

        total_similarity += max_sim

    overall = round((total_similarity / len(sentences)) * 100, 1) if sentences else 0

    return {
        "overall_score": min(overall, 100),
        "matches": sorted(results, key=lambda x: x["similarity"], reverse=True)[:10],
        "sentence_count": len(sentences),
        "matched_count": len(results),
    }


# ─── Routes ──────────────────────────────────────────────────────────────

@app.route("/")
def serve_index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        text_series = pd.Series([text])

        X_tfidf = vectorizer.transform([text])
        X_extra = extract_features(text_series)
        X_extra_scaled = scaler.transform(X_extra)
        X_combined = hstack([X_tfidf, csr_matrix(X_extra_scaled)])

        prediction = model.predict(X_combined)[0]
        probabilities = model.predict_proba(X_combined)[0]
        classes = model.classes_
        pred_idx = list(classes).index(prediction)
        confidence = round(float(probabilities[pred_idx]) * 100, 1)

        analysis = analyze_text_features(text)

        return jsonify({
            "prediction": str(prediction),
            "confidence": confidence,
            "probabilities": {
                str(classes[i]): round(float(probabilities[i]) * 100, 1)
                for i in range(len(classes))
            },
            "analysis": analysis,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/plagiarism", methods=["POST"])
def plagiarism():
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        result = check_plagiarism(text)
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Combined endpoint: prediction + plagiarism + readability + sentiment."""
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        text_series = pd.Series([text])

        # --- Prediction ---
        X_tfidf = vectorizer.transform([text])
        X_extra = extract_features(text_series)
        X_extra_scaled = scaler.transform(X_extra)
        X_combined = hstack([X_tfidf, csr_matrix(X_extra_scaled)])

        prediction = model.predict(X_combined)[0]
        probabilities = model.predict_proba(X_combined)[0]
        classes = model.classes_
        pred_idx = list(classes).index(prediction)
        confidence = round(float(probabilities[pred_idx]) * 100, 1)

        analysis = analyze_text_features(text)
        readability = compute_readability(text)
        sentiment = analyze_sentiment(text)
        plag_result = check_plagiarism(text)

        return jsonify({
            "prediction": str(prediction),
            "confidence": confidence,
            "probabilities": {
                str(classes[i]): round(float(probabilities[i]) * 100, 1)
                for i in range(len(classes))
            },
            "analysis": analysis,
            "readability": readability,
            "sentiment": sentiment,
            "plagiarism": plag_result,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def stats():
    """Return model and system statistics."""
    return jsonify({
        "model_type": "Ensemble (LR + RF + SVM + GB + ET)",
        "features": "TF-IDF trigrams + 20 engineered features",
        "training_samples": 400,
        "plagiarism_corpus_size": len(PLAGIARISM_CORPUS),
        "status": "operational",
    })


if __name__ == "__main__":
    print("  TruthScanner API v2 running at http://127.0.0.1:5000")
    print("  Frontend at http://127.0.0.1:5000/")
    app.run(host="127.0.0.1", port=5000, debug=True)