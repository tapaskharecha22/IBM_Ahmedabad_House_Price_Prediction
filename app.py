"""Run this file, then open http://127.0.0.1:5050"""
from flask import Flask, render_template, request
from model import NUMERIC, predict, train

app = Flask(__name__)
bundle = train()
df = bundle["df"]
localities = sorted(df["locality"].unique())
limits = {c: (int(df[c].min()), int(df[c].max())) for c in NUMERIC}
LABELS = {"area_sqft": "Area (sq ft)", "bhk": "BHK", "bath": "Bathrooms",
          "floor": "Floor", "age_years": "Property age (years)"}


@app.route("/", methods=["GET", "POST"])
def home():
    values = {"locality": "Bopal", "area_sqft": 1400, "bhk": 3,
              "bath": 2, "floor": 4, "age_years": 5}
    result = error = None
    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            if values["locality"] not in localities:
                raise ValueError("Choose a locality from the list.")
            for col in NUMERIC:
                low, high = limits[col]
                values[col] = int(values[col])
                if not low <= values[col] <= high:
                    raise ValueError(f"{LABELS[col]} must be from {low} to {high}.")
            price, low, high = predict(bundle, values)
            local = df[df["locality"] == values["locality"]]
            result = {"price": price, "low": low, "high": high,
                      "sqft": price * 100000 / values["area_sqft"],
                      "count": len(local), "median": local["price_lakhs"].median()}
        except ValueError as exc:
            error = str(exc) if "invalid literal" not in str(exc) else "Enter whole numbers only."
    rate = (df["price_lakhs"] * 100000 / df["area_sqft"]).groupby(df["locality"]).median()
    top = rate.sort_values(ascending=False).head(10)
    return render_template("index.html", values=values, result=result, error=error,
                           localities=localities, limits=limits, labels=LABELS,
                           top=top.items(), peak=top.max(), bundle=bundle, rows=len(df))


if __name__ == "__main__":
    app.run(port=5050)
