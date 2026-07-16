# ==========================================
# CREDIT SCORING WEB APP
# CodeAlpha Internship
# ==========================================

from flask import Flask, render_template, request
import joblib
import numpy as np

# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load("model/credit_model.pkl")

# ==========================================
# CREATE APP
# ==========================================

app = Flask(__name__)

# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    income = float(request.form["income"])
    debts = float(request.form["debts"])
    payment_history = float(request.form["payment_history"])
    loan_amount = float(request.form["loan_amount"])
    employment_years = float(request.form["employment_years"])
    credit_history_years = float(request.form["credit_history_years"])
    credit_score = float(request.form["credit_score"])

    data = np.array([[

        age,
        income,
        debts,
        payment_history,
        loan_amount,
        employment_years,
        credit_history_years,
        credit_score

    ]])

    prediction = model.predict(data)

    if prediction[0] == 1:

        result = "✅ Good Credit"

    else:

        result = "❌ Bad Credit"
            # ==========================================
    # SHOW RESULT
    # ==========================================

    return render_template(

        "index.html",

        prediction_text=result,

        age=age,

        income=income,

        debts=debts,

        payment_history=payment_history,

        loan_amount=loan_amount,

        employment_years=employment_years,

        credit_history_years=credit_history_years,

        credit_score=credit_score

    )


# ==========================================
# RUN APP
# ==========================================

if __name__ == "__main__":

    app.run(

        debug=True

    )