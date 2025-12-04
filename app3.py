# app.py
import os
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv
import json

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


@app.route("/nearest_skills", methods=["POST"])
def nearest_skills():
    """
    Returns top-k closest skills (only the skill names, no scores).
    """
    data = request.json
    skill = data.get("skill")
    top_k = int(data.get("top_k", 5))

    if not skill:
        return jsonify({"error": "skill is required"}), 400

    # Prompt asking LLM to return ONLY list of skill strings
    prompt = f"""
You are an expert skill similarity engine.

Task:
Given the skill: "{skill}"
Return ONLY the top {top_k} most related skills.

Rules:
- Return a pure JSON list of strings.
- DO NOT return any explanation.
- DO NOT return numbers or similarity scores.
Example of correct output:
["SkillA", "SkillB", "SkillC"]
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You return JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0
    )

    raw_output = response.choices[0].message.content.strip()

    # Safely parse JSON list from LLM
    try:
        skills_list = json.loads(raw_output)
    except:
        return jsonify({"error": "Invalid LLM response", "raw": raw_output}), 500

    return jsonify(skills_list)


@app.route("/similarity", methods=["POST"])
def similarity():
    """
    Returns LLM-based similarity score (0–1) between two skills.
    """
    data = request.json
    skill1 = data.get("skill1")
    skill2 = data.get("skill2")

    if not skill1 or not skill2:
        return jsonify({"error": "skill1 and skill2 are required"}), 400

    score = compute_llm_similarity(skill1, skill2)

    return jsonify({"similarity_score": round(score, 4)})



@app.route("/jd_cp_match", methods=["POST"])
def jd_cp_match():
    """
    Compare up to 10 candidate skills vs job skills.

    Returns:
    - overall_match_score: LLM-based similarity score (0–1)
    - exact_match_score: ratio of exact matches (case-insensitive)
    """
    data = request.json
    candidate_skills = data.get("candidate_skills", [])
    job_skills = data.get("job_skills", [])

    if not candidate_skills or not job_skills:
        return jsonify({"error": "Both candidate_skills and job_skills are required"}), 400

    # Normalize & limit input
    candidate_skills = [s.strip() for s in candidate_skills][:10]
    job_skills = [s.strip() for s in job_skills][:10]

    # ---------- EXACT MATCH SCORE ----------
    
    cand_lower = [s.lower() for s in candidate_skills]
    job_lower = [s.lower() for s in job_skills]

    exact_matches = sum(1 for s in cand_lower if s in job_lower)
    exact_match_score = round(exact_matches / len(candidate_skills), 4)


    # ---------- LLM SIMILARITY SCORE (OVERALL) ----------
    
    similarity_matrix = []
    for c_skill in candidate_skills:
        row = []
        for j_skill in job_skills:
            score = compute_llm_similarity(c_skill, j_skill)
            row.append(score)
        similarity_matrix.append(row)

    # Average of max match for each candidate
    max_per_candidate = [max(row) for row in similarity_matrix]
    overall_score = round(sum(max_per_candidate) / len(max_per_candidate), 4)

    # ---------- RESPONSE ----------
    return jsonify({
        "overall_match_score": overall_score,
        "exact_match_score": exact_match_score
    })


@app.route("/jd_cp_array", methods=["POST"])
def jd_cp_array():
    data = request.json
    candidate_skills = data.get("candidate_skills", [])
    job_skills = data.get("job_skills", [])

    if not candidate_skills or not job_skills:
        return jsonify({"error": "Both candidate_skills and job_skills are required"}), 400

    # Limit to 10 each
    candidate_skills = candidate_skills[:10]
    job_skills = job_skills[:10]

    skill_match_scores = []
    numeric_scores = []
    exact_matches = 0
    total_pairs = len(job_skills) * len(candidate_skills)

    for j in job_skills:
        for c in candidate_skills:
            score = compute_llm_similarity(j, c)  # returns 0–1

            # convert to 0–100
            match_score = int(score * 100)

            # exact match check (case-insensitive)
            is_exact = (j.strip().lower() == c.strip().lower())
            if is_exact:
                exact_matches += 1

            numeric_scores.append(score)

            skill_match_scores.append({
                "job_skill": j,
                "candidate_skill": c,
                "match_score": match_score
            })

    # Overall match score (0–1)
    overall_score = round(sum(numeric_scores) / len(numeric_scores), 4)

    # Exact match score (0–1)
    exact_match_score = round(exact_matches / total_pairs, 4)

    return jsonify({
        "score": overall_score,
        "exact_match_score": exact_match_score,
        "skill_match_scores": skill_match_scores
    })


# ------------------- Run Server -------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
