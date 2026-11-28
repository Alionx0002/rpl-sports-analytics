from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss


FEATURES = ["ppg_diff", "gf_diff", "ga_diff", "gd_diff", "form_diff", "home"]


def load_data(path: str | None, html: str | None) -> pd.DataFrame:
    if path:
        df = pd.read_csv(path)
    elif html:
        tables = pd.read_html(html)
        if not tables:
            raise ValueError("В HTML не найдена таблица")
        df = tables[0]
    else:
        raise ValueError("Укажите --input или --html")
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={"дата": "date", "тур": "round", "хозяева": "home_team", "гости": "away_team"})
    required = ["date", "home_team", "away_team", "home_goals", "away_goals"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Не хватает колонок: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    for c in ["home_goals", "away_goals"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    if "round" not in df:
        df["round"] = np.nan
    if "status" not in df:
        df["status"] = np.where(df.home_goals.notna() & df.away_goals.notna(), "finished", "scheduled")
    return df.drop_duplicates(["date", "home_team", "away_team"]).sort_values("date").reset_index(drop=True)


def result(hg, ag):
    if pd.isna(hg) or pd.isna(ag):
        return "scheduled"
    return "H" if hg > ag else "A" if hg < ag else "D"


def summaries(matches):
    played = matches[matches.home_goals.notna() & matches.away_goals.notna()]
    rows = []
    for _, r in played.iterrows():
        for side in ["home", "away"]:
            gf, ga = r[f"{side}_goals"], r["away_goals" if side == "home" else "home_goals"]
            res = "W" if gf > ga else "D" if gf == ga else "L"
            rows.append({"date": r.date, "team": r[f"{side}_team"], "gf": gf, "ga": ga,
                         "result": res, "points": 3 if res == "W" else 1 if res == "D" else 0})
    events = pd.DataFrame(rows)
    table = events.groupby("team").agg(
        played=("team", "size"), wins=("result", lambda x: (x == "W").sum()),
        draws=("result", lambda x: (x == "D").sum()), losses=("result", lambda x: (x == "L").sum()),
        goals_for=("gf", "sum"), goals_against=("ga", "sum"), points=("points", "sum")).reset_index()
    table["goal_diff"] = table.goals_for - table.goals_against
    table["ppg"] = (table.points / table.played).round(3)
    table = table.sort_values(["points", "goal_diff", "goals_for"], ascending=False).reset_index(drop=True)
    table.insert(0, "position", table.index + 1)
    form = events.sort_values("date").groupby("team", group_keys=False).tail(5)
    form = form.groupby("team").agg(last5=("result", lambda x: " ".join(x)), form_points=("points", "sum")).reset_index()
    return table, form


def state(history, team):
    games = history.get(team, [])[-5:]
    if not games:
        return {"ppg": 1.0, "gf": 1.0, "ga": 1.0, "gd": 0.0, "form": 0.0}
    return {"ppg": np.mean([x["points"] for x in games]), "gf": np.mean([x["gf"] for x in games]),
            "ga": np.mean([x["ga"] for x in games]), "gd": np.mean([x["gf"] - x["ga"] for x in games]),
            "form": sum(x["points"] for x in games)}


def build_features(matches):
    history, X, y, upcoming = {}, [], [], []
    for _, r in matches.sort_values("date").iterrows():
        h, a = state(history, r.home_team), state(history, r.away_team)
        features = {"ppg_diff": h["ppg"] - a["ppg"], "gf_diff": h["gf"] - a["gf"],
                    "ga_diff": h["ga"] - a["ga"], "gd_diff": h["gd"] - a["gd"],
                    "form_diff": h["form"] - a["form"], "home": 1.0}
        if pd.isna(r.home_goals) or pd.isna(r.away_goals):
            upcoming.append((r, features))
            continue
        X.append(features)
        y.append(result(r.home_goals, r.away_goals))
        for team, gf, ga in [(r.home_team, r.home_goals, r.away_goals), (r.away_team, r.away_goals, r.home_goals)]:
            res = "W" if gf > ga else "D" if gf == ga else "L"
            history.setdefault(team, []).append({"gf": float(gf), "ga": float(ga), "points": 3 if res == "W" else 1 if res == "D" else 0})
    return pd.DataFrame(X), pd.Series(y), upcoming


def model(matches):
    X, y, upcoming = build_features(matches)
    if len(X) < 20 or y.nunique() < 2:
        return pd.DataFrame(), {"status": "not_enough_history", "matches": len(X)}
    split = int(len(X) * 0.8)
    clf = LogisticRegression(max_iter=2000, random_state=42).fit(X.iloc[:split][FEATURES], y.iloc[:split])
    metrics = {"status": "ok", "train_matches": split, "test_matches": len(X) - split}
    if len(X) > split:
        pred = clf.predict(X.iloc[split:][FEATURES])
        prob = clf.predict_proba(X.iloc[split:][FEATURES])
        metrics["accuracy"] = round(float(accuracy_score(y.iloc[split:], pred)), 4)
        metrics["log_loss"] = round(float(log_loss(y.iloc[split:], prob, labels=clf.classes_)), 4)
    predictions = []
    for r, features in upcoming:
        prob = dict(zip(clf.classes_, clf.predict_proba(pd.DataFrame([features])[FEATURES])[0]))
        predictions.append({"date": r.date, "round": r.get("round"), "home_team": r.home_team, "away_team": r.away_team,
                            "p_home_win": round(prob.get("H", 0), 4), "p_draw": round(prob.get("D", 0), 4),
                            "p_away_win": round(prob.get("A", 0), 4), "prediction": max(prob, key=prob.get)})
    return pd.DataFrame(predictions), metrics


def main():
    p = argparse.ArgumentParser(description="Парсинг и аналитика матчей РПЛ")
    p.add_argument("--input", help="CSV с матчами")
    p.add_argument("--html", help="локально сохранённый HTML")
    p.add_argument("--out", default="output")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matches = load_data(args.input, args.html)
    table, form = summaries(matches)
    predictions, metrics = model(matches)
    matches.to_csv(out / "matches_clean.csv", index=False)
    table.to_csv(out / "team_summary.csv", index=False)
    form.to_csv(out / "form_last5.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    ax = table.head(10).sort_values("points").plot.barh(x="team", y="points", legend=False, figsize=(9, 5), title="Очки команд")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "points.png", dpi=150)
    print(f"Готово: {out.resolve()}")


if __name__ == "__main__":
    main()
