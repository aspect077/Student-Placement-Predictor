from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

model = joblib.load("placement_predictor.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        req = request.get_json()

        data = {
            'branch':                    req.get('branch', 'CSE'),
            'college_tier':              req.get('college_tier', 'Tier-2'),
            'cgpa':                      float(req['cgpa']),
            'backlogs':                  int(req.get('backlogs', 0)),
            'coding_skills':             float(req.get('coding_skills', 5)),
            'dsa_score':                 float(req.get('dsa_score', 5)),
            'aptitude_score':            float(req.get('aptitude_score', 5)),
            'communication_skills':      float(req.get('communication_skills', 5)),
            'ml_knowledge':              float(req.get('ml_knowledge', 5)),
            'system_design':             float(req.get('system_design', 5)),
            'internships':               int(req.get('internships', 0)),
            'projects_count':            int(req.get('projects_count', 0)),
            'certifications':            int(req.get('certifications', 0)),
            'hackathons':                int(req.get('hackathons', 0)),
            'open_source_contributions': int(req.get('open_source_contributions', 0)),
            'extracurriculars':          int(req.get('extracurriculars', 0)),
        }

        input_df = pd.DataFrame([data])

        prediction  = int(model.predict(input_df)[0])
        probability = model.predict_proba(input_df)[0]
        confidence  = round(probability[1] * 100 if prediction == 1 else probability[0] * 100, 1)

        return jsonify({
            'prediction': prediction,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)