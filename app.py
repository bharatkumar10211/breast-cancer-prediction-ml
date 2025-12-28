from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET","POST"])
def home():
    return render_template("index.html")

@app.route("/result", methods=["POST"])
def result():
    vals = []
    for i in range(1, 31):
        vals.append(float(request.form[f"f{i}"]))

    arr = np.array(vals).reshape(1, -1)
    arr = scaler.transform(arr)
    result = model.predict(arr)[0]
    proba = model.predict_proba(arr)[0]
        # probability score
    if result == 1:
        pred = "Benign (Non-cancerous)"
        confidence = round(proba[1] * 100, 2)
    else:
        pred = "Malignant (Cancer)"
        confidence = round(proba[0] * 100, 2)

    return render_template("result.html", prediction=pred, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
