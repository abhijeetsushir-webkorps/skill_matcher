from flask import Flask, request, jsonify
import os
import openai
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")
app = Flask(__name__)

# -------------------- Helper Functions --------------------
def get_embedding(text, model="text-embedding-3-small"):
    """
    Get embedding vector from OpenAI for a single text string.
    """
    response = openai.embeddings.create(
        input=text,
        model=model
    )
    # Access with dot notation
    return np.array(response.data[0].embedding, dtype=np.float32)

def compute_similarity(skill1, skill2):
    """
    Compute cosine similarity between two skill embeddings.
    """
    emb1 = get_embedding(skill1)
    emb2 = get_embedding(skill2)
    score = cosine_similarity([emb1], [emb2])[0][0]
    return float(score)

def compute_match_score(candidate_skills, job_skills):
    """
    Compute match score between candidate and job skills.
    """
    cand_embeddings = np.array([get_embedding(s) for s in candidate_skills])
    job_embeddings = np.array([get_embedding(s) for s in job_skills])

    similarity_matrix = cosine_similarity(cand_embeddings, job_embeddings)
    max_similarities = similarity_matrix.max(axis=1)
    score = max_similarities.mean()
    return float(score)

def nearest_skills(skill, all_skills, top_k=10):
    """
    Find top-k nearest skills to a given skill.
    """
    query_emb = get_embedding(skill)
    skills_emb = np.array([get_embedding(s) for s in all_skills])
    scores = cosine_similarity([query_emb], skills_emb)[0]

    top_indices = scores.argsort()[::-1][:top_k]
    nearest = [{"skill": all_skills[i], "score": float(scores[i])} for i in top_indices]
    return nearest

# -------------------- API Endpoints --------------------
@app.route("/similarity", methods=["POST"])
def similarity():
    data = request.get_json()
    skill1 = data.get("skill1")
    skill2 = data.get("skill2")
    if not skill1 or not skill2:
        return jsonify({"error": "Both skill1 and skill2 are required"}), 400

    score = compute_similarity(skill1, skill2)
    return jsonify({"similarity_score": round(score, 4)})

@app.route("/match_score", methods=["POST"])
def match_score_endpoint():
    data = request.get_json()
    candidate_skills = data.get("candidate_skills", [])
    job_skills = data.get("job_skills", [])
    if not candidate_skills or not job_skills:
        return jsonify({"error": "candidate_skills and job_skills are required"}), 400

    score = compute_match_score(candidate_skills, job_skills)
    return jsonify({"match_score": round(score, 4)})

@app.route("/nearest_skills", methods=["POST"])
def nearest_skills_endpoint():
    data = request.get_json()
    skill = data.get("skill")
    all_skills = data.get("all_skills", [])
    top_k = int(data.get("top_k", 10))
    if not skill or not all_skills:
        return jsonify({"error": "skill and all_skills are required"}), 400

    nearest = nearest_skills(skill, all_skills, top_k)
    return jsonify({"nearest_skills": nearest})

# -------------------- Run Server --------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
