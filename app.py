import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "svm.pkl"), "rb") as f:
    model = pickle.load(f)

# (column, label, options). Check these codes against your training notebook.
CHOICES = [
    ("Gender", "Gender", [(1, "Male"), (0, "Female")]),
    ("Married", "Married", [(1, "Yes"), (0, "No")]),
    ("Dependents", "Dependents", [(0, "0"), (1, "1"), (2, "2"), (3, "3+")]),
    ("Education", "Education", [(0, "Graduate"), (1, "Not graduate")]),
    ("Self_Employed", "Self employed", [(0, "No"), (1, "Yes")]),
    ("Credit_History", "Credit history", [(1, "Good"), (0, "None or poor")]),
    ("Property_Area", "Property area", [(2, "Urban"), (1, "Semiurban"), (0, "Rural")]),
]
# (column, label, minimum, example)
NUMBERS = [
    ("ApplicantIncome", "Applicant monthly income", 0, 5000),
    ("CoapplicantIncome", "Co-applicant monthly income", 0, 1500),
    ("LoanAmount", "Loan amount (in thousands)", 1, 128),
    ("Loan_Amount_Term", "Loan term (months)", 1, 360),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Sanction Desk</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&family=Karla:wght@400;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;padding:32px 16px;font-family:Karla,sans-serif;color:#10302f;
  background:#0b3b3c repeating-radial-gradient(circle at 100% 0,transparent 0 22px,#ffffff09 22px 23px)}
header{max-width:760px;margin:0 auto 20px;color:#f4fbf7}
h1{font:700 clamp(2rem,6vw,3.2rem)/1.1 Fraunces,serif;margin:0 0 8px}
main{max-width:760px;margin:auto;background:#f6faf7;padding:clamp(18px,4vw,36px);
  border-radius:6px;border-top:10px solid #f2a900;box-shadow:0 24px 60px #0007}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:20px 28px}
fieldset{border:0;margin:0;padding:0;min-width:0}
legend,label{font-weight:700;display:block;margin-bottom:6px}
.seg{display:flex;border:1.5px solid #0b3b3c;border-radius:6px;overflow:hidden}
.seg label{flex:1;margin:0;font-weight:400;text-align:center}
.seg input{position:absolute;opacity:0}
.seg span{display:block;padding:9px 4px;cursor:pointer}
.seg input:checked+span{background:#0b3b3c;color:#fff}
.seg input:focus-visible+span{outline:3px solid #f2a900;outline-offset:-3px}
input[type=number]{width:100%;font:inherit;padding:9px 2px;background:transparent;
  border:0;border-bottom:2px solid #0b3b3c}
input[type=number]:focus{outline:0;border-color:#f2a900;background:#fff4d6}
button{width:100%;margin-top:28px;padding:15px;font:700 1.1rem Karla,sans-serif;
  background:#f2a900;color:#10302f;border:0;border-radius:6px;cursor:pointer}
button:hover{background:#ffbd1f}
.result{text-align:center;padding:0 0 28px}
.stamp{display:inline-block;font:700 clamp(1.8rem,7vw,3rem) Fraunces,serif;padding:8px 28px;
  border:6px double;border-radius:10px;transform:rotate(-7deg);animation:hit .45s ease-in}
.Y{color:#12704f}.N{color:#b3261e}
@keyframes hit{from{transform:scale(2.6) rotate(8deg);opacity:0}}
@media(prefers-reduced-motion:reduce){.stamp{animation:none}}
</style>
</head>
<body>
<header>
  <h1>Loan Sanction Desk</h1>
  <p>Fill in the application and see what the model decides.</p>
</header>
<main>
  {% if result %}
  <div class="result" role="status">
    <div class="stamp {{ result }}">{{ "Approved" if result == "Y" else "Not approved" }}</div>
    <p>This is a model prediction, not a lending decision.</p>
  </div>
  {% endif %}
  {% if error %}<p class="N" role="alert">{{ error }}</p>{% endif %}
  <form method="post">
    <div class="grid">
    {% for name, label, options in choices %}
      <fieldset>
        <legend>{{ label }}</legend>
        <div class="seg">
        {% for value, text in options %}
          <label><input type="radio" name="{{ name }}" value="{{ value }}"
            {% if form.get(name, options[0][0]|string) == value|string %}checked{% endif %}><span>{{ text }}</span></label>
        {% endfor %}
        </div>
      </fieldset>
    {% endfor %}
    {% for name, label, low, example in numbers %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" step="any" required
          value="{{ form.get(name, example) }}">
      </div>
    {% endfor %}
    </div>
    <button>Check eligibility</button>
  </form>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            data = {}
            for name, _, options in CHOICES:
                value = int(request.form[name])
                if value not in [v for v, _ in options]:
                    raise ValueError
                data[name] = value
            for name, _, low, _ in NUMBERS:
                value = float(request.form[name])
                if not low <= value < float("inf"):
                    raise ValueError
                data[name] = value
            row = pd.DataFrame([data])[list(model.feature_names_in_)]
            result = model.predict(row)[0]
        except (KeyError, ValueError):
            error = "Check the form: every field needs a valid, non-negative number."
    return render_template_string(PAGE, choices=CHOICES, numbers=NUMBERS,
                                  form=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
