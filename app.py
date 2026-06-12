from flask import Flask, render_template, request, jsonify, redirect, session
import joblib

app = Flask(__name__)
app.secret_key = "super_secret_key_123"

department_model = joblib.load("department_model.pkl")
priority_model = joblib.load("priority_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

USERS = {
    "admin": "admin123",
    "agent": "agent123"
}

#  LOGIN 
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username in USERS and USERS[username] == password:
            session["user"] = username
            return redirect("/")

        return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")


#  LOGOUT 
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


#  PROTECTED HOME 
@app.route("/")
def home():
    if "user" not in session:
        return redirect("/login")

    return render_template("index.html", user=session["user"])


#  PREDICT 
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.json
    text = data["text"]
    threshold = float(data.get("threshold", 50))

    X = vectorizer.transform([text])

    dept_probs = department_model.predict_proba(X)[0]
    dept_idx = dept_probs.argmax()
    department = department_model.classes_[dept_idx]
    dept_conf = round(dept_probs[dept_idx] * 100, 2)

    pri_probs = priority_model.predict_proba(X)[0]
    pri_idx = pri_probs.argmax()
    priority = priority_model.classes_[pri_idx]
    priority_conf = round(pri_probs[pri_idx] * 100, 2)

    routing_status = "Auto Routed" if dept_conf >= threshold else "Manual Review Required"

    urgency = int(priority_conf)

    dept_distribution = {
        department: 70,
        "Other": 30
    }

    return jsonify({
        "department": department,
        "department_conf": dept_conf,
        "priority": priority,
        "priority_conf": priority_conf,
        "urgency": urgency,
        "tags": ["support"],
        "summary": "Customer support ticket",
        "routing_status": routing_status,
        "dept_distribution": dept_distribution
    })


if __name__ == "__main__":
    app.run(debug=True)