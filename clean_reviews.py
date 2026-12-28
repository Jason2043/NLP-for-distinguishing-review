"""Prepare review data and write audit tables. Source files stay unchanged."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
REPORT = ROOT / "reports"
ASPECTS = ["seat_comfort", "staff_service", "food_beverages",
           "inflight_entertainment", "value_for_money"]


def normalize(series):
    return series.str.replace(r"\s+", " ", regex=True).str.strip()


def clean(raw):
    d = raw.copy()
    d.columns = d.columns.str.lower().str.replace(r"\W+", "_", regex=True)
    d = d.drop(columns="name").rename(columns={"reviews": "text", "class": "cabin"})
    d.insert(0, "review_id", range(1, len(d) + 1))
    for col in d.select_dtypes(include="object"):
        d[col] = normalize(d[col]).replace("", pd.NA)
    for col in ["airline", "text", "review_date", "recommended"]:
        if d[col].isna().any():
            raise ValueError(f"Missing required field {col}")
    d["review_date"] = pd.to_datetime(d.review_date, format="%Y-%m-%d")
    flown = pd.to_datetime(d.month_flown, format="%B %Y", errors="coerce")
    d["invalid_month"] = flown.isna() | (flown > d.review_date)
    d["month_flown"] = flown.mask(d.invalid_month).dt.strftime("%Y-%m")
    verified = d.verified.str.lower()
    d["verification_repaired"] = ~verified.isin(["true", "false"])
    d["verified"] = verified.map({"true": True, "false": False, "*unverified*": False,
                                  "notverified": False}).astype("boolean")
    d["recommended"] = d.recommended.str.lower().map({"yes": 1, "no": 0}).astype("Int64")
    if d.recommended.isna().any():
        raise ValueError("Unexpected recommendation")
    for col in ASPECTS + ["overall_rating"]:
        high = 10 if col == "overall_rating" else 5
        values = pd.to_numeric(d[col], errors="coerce")
        d[col] = values.where(values.isin(range(1, high + 1))).astype("Int64")
    d["invalid_rating"] = d[ASPECTS + ["overall_rating"]].isna().any(axis=1)
    d["word_count"] = d.text.str.split().str.len()
    key = d.text.str.casefold()
    d["duplicate_group"] = key.duplicated(keep=False)
    # Keep the earliest publication per airline and text. Break ties by source order.
    d["excluded_repeat"] = (d.assign(key=key).sort_values(["review_date", "review_id"])
                            .duplicated(["airline", "key"]))
    # Diagnostic only. Never move values between rows.
    route = d.route.str.casefold()
    opening = key.str.split(".", regex=False).str[0].str.strip()
    known = opening.isin(route.dropna())
    d["route_mismatch"] = opening.ne(route).astype("boolean").where(known)
    offsets = []
    for lag in range(-6, 11):
        other = route.groupby(d.airline).shift(lag)
        offsets.append((lag, int((known & opening.eq(other)).sum())))
    audit = pd.DataFrame(offsets, columns=["rows_earlier", "matches"])
    return d, audit


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True)
    raw = pd.read_csv(RAW / "airlines_reviews.csv")
    d, offsets = clean(raw)
    flags = ["invalid_month", "invalid_rating", "verification_repaired",
             "duplicate_group", "excluded_repeat", "route_mismatch"]
    d[["review_id", "airline", "review_date"] + flags].to_csv(OUT / "audit.csv", index=False)
    reviews = d.loc[~d.excluded_repeat].drop(columns="excluded_repeat").copy()
    reviews.to_csv(OUT / "airlines_clean.csv", index=False)
    offsets.to_csv(REPORT / "route_check.csv", index=False)
    for col in ["airline", "cabin", "type_of_traveller", "overall_rating", "year"]:
        group = reviews.review_date.dt.year.rename("year") if col == "year" else col
        summary = reviews.groupby(group).agg(
            reviews=("review_id", "size"), recommended_pct=("recommended", "mean"),
            mean_rating=("overall_rating", "mean"), median_words=("word_count", "median"))
        summary["recommended_pct"] *= 100
        summary.round(2).to_csv(REPORT / f"{col}.csv")
    return d, reviews, offsets


if __name__ == "__main__":
    source, cleaned, _ = run()
    print(f"{len(source):,} input reviews, {len(cleaned):,} retained")
