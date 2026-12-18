import os

import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# --------------------------------------------------------------------------
# Load model once at startup
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "linear_regression.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Order MUST match the order used during training
FEATURES = [
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality",
]

# (min, max) sanity limits used for validation
LIMITS = {
    "Square_Footage": (200, 20000),
    "Num_Bedrooms": (0, 20),
    "Num_Bathrooms": (0, 20),
    "Year_Built": (1800, 2035),
    "Lot_Size": (0, 100),
    "Garage_Size": (0, 10),
    "Neighborhood_Quality": (1, 10),
}

# --------------------------------------------------------------------------
# HTML (single file so you only need app.py + requirements.txt + the .pkl)
# --------------------------------------------------------------------------
PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0f172a; --bg2:#1e1b4b; --card:rgba(255,255,255,.07); --border:rgba(255,255,255,.14);
    --text:#e2e8f0; --muted:#94a3b8; --accent:#8b5cf6; --accent2:#06b6d4; --danger:#f87171;
    --input:rgba(15,23,42,.55);
  }
  @media (prefers-color-scheme: light){
    :root{
      --bg1:#eef2ff; --bg2:#e0f2fe; --card:rgba(255,255,255,.75); --border:rgba(15,23,42,.1);
      --text:#0f172a; --muted:#475569; --input:rgba(255,255,255,.9);
    }
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Inter',system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
    color:var(--text); min-height:100vh; padding:32px 16px;
    background:linear-gradient(135deg,var(--bg1),var(--bg2)) fixed;
  }
  body::before,body::after{
    content:"";position:fixed;border-radius:50%;filter:blur(90px);opacity:.35;z-index:-1
  }
  body::before{width:380px;height:380px;background:var(--accent);top:-90px;left:-90px}
  body::after{width:340px;height:340px;background:var(--accent2);bottom:-90px;right:-90px}
  .wrap{max-width:980px;margin:0 auto}
  header{text-align:center;margin-bottom:28px}
  header .logo{font-size:44px}
  h1{font-size:clamp(26px,5vw,40px);font-weight:800;letter-spacing:-.02em;
     background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;
     background-clip:text;color:transparent}
  header p{color:var(--muted);margin-top:8px}
  .grid{display:grid;grid-template-columns:1.4fr 1fr;gap:22px}
  @media(max-width:820px){.grid{grid-template-columns:1fr}}
  .card{
    background:var(--card);border:1px solid var(--border);border-radius:20px;padding:26px;
    backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);box-shadow:0 20px 50px rgba(0,0,0,.18)
  }
  .card h2{font-size:18px;margin-bottom:18px}
  .fields{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  @media(max-width:520px){.fields{grid-template-columns:1fr}}
  .field.full{grid-column:1/-1}
  label{display:flex;justify-content:space-between;font-size:13px;font-weight:600;color:var(--muted);margin-bottom:6px}
  label span{color:var(--text)}
  input[type=number]{
    width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--border);
    background:var(--input);color:var(--text);font:inherit;outline:none;transition:.2s
  }
  input[type=number]:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(139,92,246,.25)}
  input[type=range]{width:100%;accent-color:var(--accent);margin-top:10px}
  button{
    margin-top:22px;width:100%;padding:14px;border:0;border-radius:14px;cursor:pointer;
    font:inherit;font-weight:700;font-size:16px;color:#fff;
    background:linear-gradient(90deg,var(--accent),var(--accent2));transition:.2s;
    box-shadow:0 10px 24px rgba(139,92,246,.35)
  }
  button:hover{transform:translateY(-2px)}
  button:disabled{opacity:.6;cursor:wait;transform:none}
  .result{display:flex;flex-direction:column;justify-content:center;text-align:center;min-height:260px}
  .result .label{color:var(--muted);font-size:13px;text-transform:uppercase;letter-spacing:.12em}
  .price{font-size:clamp(34px,6vw,50px);font-weight:800;margin:10px 0;letter-spacing:-.02em;
         background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;
         background-clip:text;color:transparent;word-break:break-word}
  .hint{color:var(--muted);font-size:14px}
  .error{color:var(--danger);font-weight:600;font-size:14px;margin-top:10px}
  .pill-row{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:16px}
  .pill{font-size:12px;padding:6px 10px;border-radius:999px;border:1px solid var(--border);color:var(--muted)}
  footer{text-align:center;color:var(--muted);font-size:12px;margin-top:26px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="logo">🏡</div>
    <h1>House Price Predictor</h1>
    <p>Enter the property details and get an instant estimate from a Linear Regression model.</p>
  </header>

  <div class="grid">
    <form class="card" id="form" autocomplete="off">
      <h2>Property details</h2>
      <div class="fields">
        <div class="field full">
          <label for="Square_Footage">Square footage <span id="v_Square_Footage">2000</span></label>
          <input type="number" id="Square_Footage" name="Square_Footage" min="200" max="20000" step="1" value="2000" required>
          <input type="range" data-for="Square_Footage" min="500" max="6000" step="50" value="2000">
        </div>
        <div class="field">
          <label for="Num_Bedrooms">Bedrooms</label>
          <input type="number" id="Num_Bedrooms" name="Num_Bedrooms" min="0" max="20" step="1" value="3" required>
        </div>
        <div class="field">
          <label for="Num_Bathrooms">Bathrooms</label>
          <input type="number" id="Num_Bathrooms" name="Num_Bathrooms" min="0" max="20" step="1" value="2" required>
        </div>
        <div class="field">
          <label for="Year_Built">Year built</label>
          <input type="number" id="Year_Built" name="Year_Built" min="1800" max="2035" step="1" value="2005" required>
        </div>
        <div class="field">
          <label for="Lot_Size">Lot size (acres)</label>
          <input type="number" id="Lot_Size" name="Lot_Size" min="0" max="100" step="0.01" value="1.5" required>
        </div>
        <div class="field">
          <label for="Garage_Size">Garage size (cars)</label>
          <input type="number" id="Garage_Size" name="Garage_Size" min="0" max="10" step="1" value="1" required>
        </div>
        <div class="field">
          <label for="Neighborhood_Quality">Neighborhood quality <span id="v_Neighborhood_Quality">5</span>/10</label>
          <input type="number" id="Neighborhood_Quality" name="Neighborhood_Quality" min="1" max="10" step="1" value="5" required>
          <input type="range" data-for="Neighborhood_Quality" min="1" max="10" step="1" value="5">
        </div>
      </div>
      <button type="submit" id="btn">Predict price</button>
    </form>

    <div class="card result">
      <div class="label">Estimated price</div>
      <div class="price" id="price">$ —</div>
      <div class="hint" id="hint">Fill in the form and press <b>Predict price</b>.</div>
      <div class="error" id="error"></div>
      <div class="pill-row" id="pills"></div>
    </div>
  </div>

  <footer>Built with Flask &amp; scikit-learn · Estimates are for demonstration only.</footer>
</div>

<script>
  const $ = id => document.getElementById(id);
  const form = $('form'), btn = $('btn');

  // keep sliders and number inputs in sync
  document.querySelectorAll('input[type=range]').forEach(r => {
    const num = $(r.dataset.for);
    const badge = $('v_' + r.dataset.for);
    const sync = () => { if (badge) badge.textContent = num.value; };
    r.addEventListener('input', () => { num.value = r.value; sync(); });
    num.addEventListener('input', () => { r.value = num.value; sync(); });
  });

  const fmt = n => new Intl.NumberFormat('en-US', {style:'currency', currency:'USD', maximumFractionDigits:0}).format(n);

  function animate(target){
    const el = $('price'), start = performance.now(), dur = 700;
    (function tick(now){
      const t = Math.min((now - start) / dur, 1), e = 1 - Math.pow(1 - t, 3);
      el.textContent = fmt(target * e);
      if (t < 1) requestAnimationFrame(tick);
    })(start);
  }

  form.addEventListener('submit', async e => {
    e.preventDefault();
    $('error').textContent = '';
    btn.disabled = true; btn.textContent = 'Predicting…';
    const payload = Object.fromEntries(new FormData(form).entries());
    try {
      const res = await fetch('/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Something went wrong');
      animate(data.prediction);
      $('hint').textContent = 'Based on the details you entered.';
      $('pills').innerHTML = [
        `${payload.Square_Footage} sq ft`, `${payload.Num_Bedrooms} bed`, `${payload.Num_Bathrooms} bath`,
        `built ${payload.Year_Built}`, `${payload.Lot_Size} acres`, `${payload.Garage_Size}-car garage`,
        `quality ${payload.Neighborhood_Quality}/10`
      ].map(t => `<span class="pill">${t}</span>`).join('');
    } catch (err) {
      $('error').textContent = err.message;
    } finally {
      btn.disabled = false; btn.textContent = 'Predict price';
    }
  });
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    values = {}

    for name in FEATURES:
        raw = data.get(name)
        if raw in (None, ""):
            return jsonify(error=f"Missing value for {name.replace('_', ' ')}"), 400
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return jsonify(error=f"{name.replace('_', ' ')} must be a number"), 400

        lo, hi = LIMITS[name]
        if not lo <= val <= hi:
            return jsonify(error=f"{name.replace('_', ' ')} must be between {lo} and {hi}"), 400
        values[name] = val

    # DataFrame keeps column names, matching how the model was trained
    X = pd.DataFrame([values], columns=FEATURES)
    prediction = float(model.predict(X)[0])

    return jsonify(prediction=max(prediction, 0.0))


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
