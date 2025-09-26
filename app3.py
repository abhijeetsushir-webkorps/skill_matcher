# app.py
import os
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = Flask(__name__)

# ------------------- LLM Skill Similarity -------------------

def compute_llm_similarity(skill1: str, skill2: str) -> float:
    """
    Uses GPT model to compute similarity score between two skills.
    Score must be a float between 0.0 and 1.0.
    """
    prompt = f"""
You are a strict skill similarity evaluator.

Compare the following two skills:
Skill A: {skill1}
Skill B: {skill2}

Rules:
- Return ONLY a numeric similarity score.
- The score must be a float between 0.0 and 1.0.
- Do not return text, explanation, or any formatting.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a skill matcher. Always return a float between 0 and 1."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    score_str = response.choices[0].message.content.strip()
    try:
        return float(score_str)
    except ValueError:
        return 0.0

# ------------------- Endpoints -------------------

@app.route("/similarity", methods=["POST"])
def similarity():
    """Compare two skills"""
    data = request.json
    skill1 = data.get("skill1")
    skill2 = data.get("skill2")

    if not skill1 or not skill2:
        return jsonify({"error": "Both skill1 and skill2 are required"}), 400

    score = compute_llm_similarity(skill1, skill2)
    return jsonify({"skill1": skill1, "skill2": skill2, "similarity_score": score})

@app.route("/match_score", methods=["POST"])
def match_score():
    """
    Compare candidate skills vs job skills (up to 10 each)
    Returns:
    - similarity_matrix: each candidate vs each job skill
    - average_score: mean of max similarity for each candidate
    """
    data = request.json
    candidate_skills = data.get("candidate_skills", [])
    job_skills = data.get("job_skills", [])

    if not candidate_skills or not job_skills:
        return jsonify({"error": "Both candidate_skills and job_skills are required"}), 400

    # Limit to 10 each to avoid too many API calls
    candidate_skills = candidate_skills[:10]
    job_skills = job_skills[:10]

    similarity_matrix = []
    for c_skill in candidate_skills:
        row = []
        for j_skill in job_skills:
            score = compute_llm_similarity(c_skill, j_skill)
            row.append(round(score, 4))
        similarity_matrix.append(row)

    # Average of max similarity for each candidate
    max_per_candidate = [max(row) for row in similarity_matrix]
    average_score = round(sum(max_per_candidate)/len(max_per_candidate), 4)

    return jsonify({
        "candidate_skills": candidate_skills,
        "job_skills": job_skills,
        "similarity_matrix": similarity_matrix,
        "average_match_score": average_score
    })

@app.route("/nearest_skills", methods=["POST"])
def nearest_skills():
    """
    Returns top-k closest skills from job skills for a given candidate skill.
    """
    data = request.json
    skill = data.get("skill")
    job_skills = data.get("job_skills", [])
    top_k = int(data.get("top_k", 5))

    if not skill or not job_skills:
        return jsonify({"error": "Both skill and job_skills are required"}), 400

    scores = []
    for j_skill in job_skills:
        score = compute_llm_similarity(skill, j_skill)
        scores.append({"skill": j_skill, "score": round(score, 4)})

    # Sort descending and take top-k
    scores = sorted(scores, key=lambda x: x["score"], reverse=True)[:top_k]

    return jsonify({"skill": skill, "nearest_skills": scores})

# ------------------- Run Server -------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
