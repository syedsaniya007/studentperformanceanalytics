from flask import Flask, render_template, request
import pandas as pd
import pickle
import sqlite3

app = Flask(__name__)

# ---------------- LOAD TRAINED MODEL ---------------- #
model = pickle.load(open("model/student_model.pkl", "rb"))

# ---------------- CREATE DATABASE ---------------- #
def init_db():
    conn = sqlite3.connect("students.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_hours REAL,
        attendance REAL,
        previous_score REAL,
        assignment_avg REAL,
        participation INTEGER,
        result TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

# ---------------- HOME PAGE ---------------- #
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- PREDICTION FORM PAGE ---------------- #
@app.route("/predict")
def predict():
    return render_template("predict.html")

# ---------------- RESULT PAGE ---------------- #
@app.route("/result", methods=["POST"])
def result():

    # Get values from form
    study_hours = float(request.form["study_hours"])
    attendance = float(request.form["attendance"])
    exam_days = float(request.form["exam_days"])
    internal_marks = float(request.form["internal_marks"])
    participation = int(request.form["participation"])

    # 🔥 IMPORTANT FIX → Use DataFrame with feature names
    data = pd.DataFrame([[study_hours, attendance, exam_days, internal_marks, participation]],
                        columns=["study_hours","attendance","exam_days","internal_marks","participation"])

    prediction = model.predict(data)[0]

    # ---------------- AI STUDY ADVICE LOGIC ---------------- #
    if prediction == "Excellent":
        advice = """
Amazing performance! 🎉\n  
• Start practicing advanced topics and competitive questions. \n 
• Solve mock tests every weekend.\n
• Help classmates — teaching improves mastery.\n  
• Maintain your current study routine and consistency.\n
"""

    elif prediction == "Good":
        advice = """
Good work 👍 but you can reach excellence!\n  
• Increase daily study time by 1–2 hours.\n  
• Revise weekly to avoid forgetting concepts.\n  
• Focus more on weak subjects.\n  
• Practice previous year question papers.\n
"""

    elif prediction == "Average":
        advice = """
You are doing okay but improvement is needed 📈\n  
• Create a daily timetable and follow it strictly.\n  
• Reduce distractions (mobile/social media).\n  
• Revise after every class.\n  
• Improve class participation and attendance.\n
"""

    else:
        advice = """
You need a strong comeback 💪\n  
• Study at least 3–4 hours daily.\n  
• Focus on basics before advanced topics.\n  
• Attend classes regularly.\n  
• Practice small topics every day instead of last-minute study.\n
"""

    # ---------------- SAVE TO DATABASE ---------------- #
    conn = sqlite3.connect("students.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO students (study_hours, attendance, previous_score, assignment_avg, participation, result) VALUES (?,?,?,?,?,?)",
        (study_hours, attendance, exam_days, internal_marks, participation, prediction)
    )
    conn.commit()
    conn.close()

    # Send data to result page
    return render_template("result.html", prediction=prediction, advice=advice)
@app.route("/planning")
def planning():
    return render_template("planning.html")

# ---------------- RUN APP ---------------- #
if __name__ == "__main__":
    app.run(debug=True)