# filename: app_groq.py

import os
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from groq import Groq
import numpy as np

# -------------------- Load API Key --------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# -------------------- Flask App --------------------
app = Flask(__name__)

# -------------------- Helper Functions --------------------

def compute_groq_similarity(skill1: str, skill2: str) -> tuple[float, int]:
    """
    Uses Groq LLM to compute similarity score between two skills.
    Returns a float between 0.0 and 1.0 and tokens used.
    """
    prompt = f"""
You are a strict skill similarity evaluator.
Compare these two skills and return ONLY a float between 0 and 1:
Skill A: {skill1}
Skill B: {skill2}
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=10
    )
    score_str = response.choices[0].message.content.strip()
    tokens_used = response.usage.total_tokens
    try:
        score = float(score_str)
    except ValueError:
        score = 0.0
    return score, tokens_used

def compute_match_score(candidate_skills, job_skills) -> tuple[float, int]:
    """
    Compute average similarity between multiple candidate skills
    and job skills using Groq LLM.
    Returns average score and total tokens used.
    """
    scores = []
    total_tokens = 0
    for c_skill in candidate_skills:
        max_score = 0.0
        for j_skill in job_skills:
            score, tokens = compute_groq_similarity(c_skill, j_skill)
            max_score = max(max_score, score)
            total_tokens += tokens
        scores.append(max_score)
    avg_score = float(np.mean(scores)) if scores else 0.0
    return avg_score, total_tokens

def nearest_skills(skill, all_skills, top_k=10) -> tuple[list, int]:
    """
    Get top-k nearest skills from all_skills using Groq LLM.
    Returns list of top skills and total tokens used.
    """
    scores_list = []
    total_tokens = 0
    for s in all_skills:
        score, tokens = compute_groq_similarity(skill, s)
        scores_list.append({"skill": s, "score": score})
        total_tokens += tokens
    sorted_list = sorted(scores_list, key=lambda x: x["score"], reverse=True)
    return sorted_list[:min(top_k, len(sorted_list))], total_tokens

# -------------------- Endpoints --------------------

@app.route("/similarity", methods=["POST"])
def similarity():
    data = request.json
    skill1 = data.get("skill1")
    skill2 = data.get("skill2")

    if not skill1 or not skill2:
        return jsonify({"error": "Both skill1 and skill2 are required"}), 400

    score, tokens_used = compute_groq_similarity(skill1, skill2)
    return jsonify({
        "skill1": skill1,
        "skill2": skill2,
        "similarity_score": round(score, 4),
        "tokens_used": tokens_used
    })

@app.route("/match_score", methods=["POST"])
def match_score_endpoint():
    data = request.json
    candidate_skills = data.get("candidate_skills", [])
    job_skills = data.get("job_skills", [])

    if not candidate_skills or not job_skills:
        return jsonify({"error": "candidate_skills and job_skills are required"}), 400

    score, tokens_used  = compute_match_score(candidate_skills, job_skills)
    return jsonify({
        "match_score": round(score, 4),
        "tokens_used": tokens_used
    })

@app.route("/nearest_skills", methods=["POST"])
def nearest_skills_endpoint():
    data = request.json
    skill = data.get("skill")
    all_skills = data.get("all_skills", [])
    top_k = int(data.get("top_k", 10))

    if not skill or not all_skills:
        return jsonify({"error": "skill and all_skills are required"}), 400

    nearest, tokens_used = nearest_skills(skill, all_skills, top_k)
    return jsonify({
        "nearest_skills": nearest,
        "tokens_used": tokens_used
    })

# -------------------- Run App --------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
