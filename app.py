#  Cloud-Based Predictive Analytics System (UPGRADED)
#  College Project | Python + Flask + Scikit-Learn

from flask import (Flask, render_template, request, jsonify,
                   redirect, url_for, session, flash)
import numpy as np
import pandas as pd
import json, os, base64, io
from functools import wraps

# Scikit-learn ML tools
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

import matplotlib
matplotlib.use('Agg')          # No display needed (server-side rendering)
import matplotlib.pyplot as plt

# ── Flask App ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "edupredict_secret_key_change_in_production"  # Change this in production!


# ── In-Memory User Store ───────────────────────────
USERS = {
    "admin": {
        "password": "admin123",
        "first_name": "Admin",
        "last_name": "User",
        "email": "admin@edupredict.ai",
        "role": "admin"
    }
}


# ── Auth Decorator ─────────────────────────────────────────
def login_required(f):
    """Redirect to login if user is not authenticated."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            flash("Please sign in to access the dashboard.", "error")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ── 1. GENERATE SAMPLE DATASET (2000 STUDENTS) ────────────

def generate_dataset():
    np.random.seed(42)
    n = 2000  # 2000 student records for higher accuracy

    data = {
        "study_hours":    np.round(np.random.uniform(1, 12, n), 1),
        "attendance_pct": np.random.randint(45, 100, n),
        "assignments":    np.random.randint(0, 10, n),
        "prev_score":     np.random.randint(35, 98, n),
        "sleep_hours":    np.round(np.random.uniform(3, 10, n), 1),
        "extracurricular":np.random.choice([0, 1, 2, 3], n),
    }

    # Target: final exam score (reduced noise std: 5→2.5 for cleaner signal)
    data["final_score"] = (
        data["study_hours"]     * 3.2 +
        data["attendance_pct"]  * 0.3 +
        data["assignments"]     * 1.5 +
        data["prev_score"]      * 0.5 +
        data["sleep_hours"]     * 1.2 +
        data["extracurricular"] * 0.8 +
        np.random.normal(0, 2.5, n)   # tighter noise → higher signal fidelity
    )
    data["final_score"] = np.clip(np.round(data["final_score"], 1), 25, 100)

    df = pd.DataFrame(data)

    # ── Feature Engineering ──────────────────────────────
    # Interaction terms that capture combined effects
    df["study_x_attendance"] = df["study_hours"] * df["attendance_pct"] / 100
    df["study_x_sleep"]      = df["study_hours"] * df["sleep_hours"]
    df["prev_x_assignments"] = df["prev_score"]  * df["assignments"] / 10
    df["wellness_score"]     = (df["sleep_hours"] / 10 + df["attendance_pct"] / 100) / 2

    return df


# ── 2. TRAIN ALL THREE MODELS ─────────────────────────────

# Core + engineered feature list
FEATURES = [
    "study_hours", "attendance_pct", "assignments", "prev_score",
    "sleep_hours", "extracurricular",
    "study_x_attendance", "study_x_sleep", "prev_x_assignments", "wellness_score"
]

def train_models(df):
    X = df[FEATURES]
    y = df["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree":     DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest":     RandomForestRegressor(
                                n_estimators=300,
                                max_depth=None,
                                min_samples_leaf=1,
                                random_state=42
                             ),
    }

    results = {}
    trained = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[name] = {
            "r2":   round(r2_score(y_test, preds) * 100, 2),
            "mae":  round(mean_absolute_error(y_test, preds), 2),
            "rmse": round(np.sqrt(mean_squared_error(y_test, preds)), 2)
        }
        trained[name] = model

    return trained, results, X_test, y_test


# ── 3. CHART HELPERS ─────────────────────────────────────

def fig_to_base64(fig):
    """Convert matplotlib figure to base64 PNG for HTML embedding."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor="#0f172a", dpi=110)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def make_accuracy_chart(results):
    names = list(results.keys())
    r2s   = [results[n]["r2"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    colors = ["#38bdf8", "#818cf8", "#34d399"]
    bars = ax.barh(names, r2s, color=colors, height=0.5)

    for bar, val in zip(bars, r2s):
        ax.text(bar.get_width() - 1.5, bar.get_y() + bar.get_height()/2,
                f"{val}%", va="center", ha="right",
                color="white", fontsize=11, fontweight="bold")

    ax.set_xlim(0, 105)
    ax.set_xlabel("R² Score (Accuracy %)", color="#94a3b8", fontsize=10)
    ax.set_title("Model Accuracy Comparison (2000 Students)", color="white", fontsize=12, fontweight="bold", pad=15)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.5)

    return fig_to_base64(fig)


def make_scatter_chart(models, X_test, y_test):
    best_model = models["Random Forest"]
    preds = best_model.predict(X_test)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    ax.scatter(y_test, preds, alpha=0.5, color="#38bdf8", edgecolors="#0f172a", s=30)
    ax.plot([25, 100], [25, 100], color="#f87171", linestyle="--", linewidth=2, label="Perfect prediction")

    ax.set_xlabel("Actual Score", color="#94a3b8", fontsize=10)
    ax.set_ylabel("Predicted Score", color="#94a3b8", fontsize=10)
    ax.set_title("Random Forest: Actual vs Predicted", color="white", fontsize=12, fontweight="bold", pad=15)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.legend(fontsize=9, labelcolor="#94a3b8", facecolor="#1e293b", edgecolor="#334155")
    ax.set_xlim(20, 105)
    ax.set_ylim(20, 105)

    return fig_to_base64(fig)


def make_feature_chart(models, df):
    importances = models["Random Forest"].feature_importances_
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    colors = ["#fb923c","#34d399","#818cf8","#38bdf8","#f87171",
              "#c084fc","#fbbf24","#60a5fa","#4ade80","#f472b6"]
    ax.barh([FEATURES[i] for i in sorted_idx],
            importances[sorted_idx],
            color=colors[:len(FEATURES)], height=0.6)

    ax.set_xlabel("Importance Score", color="#94a3b8", fontsize=10)
    ax.set_title("Feature Importance (Random Forest)", color="white", fontsize=12, fontweight="bold", pad=15)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.5)

    return fig_to_base64(fig)


def make_score_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    ax.hist(df["final_score"], bins=30, color="#38bdf8", edgecolor="#0f172a", alpha=0.8)
    ax.axvline(df["final_score"].mean(), color="#f87171", linestyle="--", linewidth=2, label=f"Mean: {df['final_score'].mean():.1f}")
    ax.axvline(df["final_score"].median(), color="#34d399", linestyle="--", linewidth=2, label=f"Median: {df['final_score'].median():.1f}")

    ax.set_xlabel("Final Score", color="#94a3b8", fontsize=10)
    ax.set_ylabel("Number of Students", color="#94a3b8", fontsize=10)
    ax.set_title("Distribution of Final Exam Scores (2000 Students)", color="white", fontsize=12, fontweight="bold", pad=15)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.legend(fontsize=9, labelcolor="#94a3b8", facecolor="#1e293b", edgecolor="#334155")
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)

    return fig_to_base64(fig)


def make_study_vs_score(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    ax.scatter(df["study_hours"], df["final_score"], alpha=0.4, color="#818cf8", edgecolors="#0f172a", s=25)

    # Add trend line
    z = np.polyfit(df["study_hours"], df["final_score"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
    ax.plot(x_line, p(x_line), color="#34d399", linestyle="-", linewidth=2, label="Trend")

    ax.set_xlabel("Study Hours", color="#94a3b8", fontsize=10)
    ax.set_ylabel("Final Score", color="#94a3b8", fontsize=10)
    ax.set_title("Study Hours vs Final Score", color="white", fontsize=12, fontweight="bold", pad=15)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.legend(fontsize=9, labelcolor="#94a3b8", facecolor="#1e293b", edgecolor="#334155")
    ax.grid(True, color="#334155", linestyle="--", alpha=0.3)

    return fig_to_base64(fig)


# ── 4. PREPARE EVERYTHING ON STARTUP ─────────────────────

df      = generate_dataset()
models, results, X_test, y_test = train_models(df)

chart_accuracy     = make_accuracy_chart(results)
chart_scatter      = make_scatter_chart(models, X_test, y_test)
chart_features     = make_feature_chart(models, df)
chart_distribution = make_score_distribution(df)
chart_study        = make_study_vs_score(df)

sample_data = df.sample(10).to_dict(orient="records")

# Calculate statistics
stats = {
    "total_students": len(df),
    "avg_score":      round(df["final_score"].mean(), 2),
    "max_score":      df["final_score"].max(),
    "min_score":      df["final_score"].min(),
    "avg_study_hours":round(df["study_hours"].mean(), 2),
    "avg_attendance": round(df["attendance_pct"].mean(), 2),
    "total_records":  len(df)
}


# ── 5. AUTH ROUTES ────────────────────────────────────────

@app.route("/")
def welcome():
    """Public welcome / landing page."""
    return render_template("welcome.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    # Already logged in → go to dashboard
    if "username" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        form_type = request.form.get("form_type", "login")

        # ── SIGN IN ──
        if form_type == "login":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            user = USERS.get(username)
            if user and user["password"] == password:
                session["username"]   = username
                session["first_name"] = user["first_name"]
                session["role"]       = user["role"]
                flash(f"Welcome back, {user['first_name']}! 🎉", "success")
                return redirect(url_for("index"))
            else:
                flash("Invalid username or password. Try admin / admin123.", "error")
                return redirect(url_for("login"))

        # ── REGISTER ──
        elif form_type == "register":
            username         = request.form.get("username", "").strip()
            password         = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            first_name       = request.form.get("first_name", "").strip()
            last_name        = request.form.get("last_name", "").strip()
            email            = request.form.get("email", "").strip()
            role             = request.form.get("role", "student")

            if username in USERS:
                flash("Username already taken. Please choose another.", "error")
                return redirect(url_for("login"))

            if password != confirm_password:
                flash("Passwords do not match.", "error")
                return redirect(url_for("login"))

            if len(password) < 6:
                flash("Password must be at least 6 characters.", "error")
                return redirect(url_for("login"))

            USERS[username] = {
                "password":   password,
                "first_name": first_name,
                "last_name":  last_name,
                "email":      email,
                "role":       role
            }

            session["username"]   = username
            session["first_name"] = first_name
            session["role"]       = role
            flash(f"Account created! Welcome, {first_name}! 🎉", "success")
            return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    first_name = session.pop("first_name", "User")
    session.clear()
    flash(f"You've been signed out, {first_name}. See you soon!", "success")
    return redirect(url_for("login"))


# ── 6. MAIN DASHBOARD (protected) ────────────────────────

@app.route("/dashboard")
@login_required
def index():
    return render_template("index.html",
        results=results,
        stats=stats,
        chart_accuracy=chart_accuracy,
        chart_scatter=chart_scatter,
        chart_features=chart_features,
        chart_distribution=chart_distribution,
        chart_study=chart_study,
        sample_data=sample_data,
        best_model=max(results, key=lambda x: results[x]["r2"]),
        user_name=session.get("first_name", "User"),
        user_role=session.get("role", "student")
    )


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    """Receive form inputs and return predictions from all 3 models."""
    try:
        study_hours     = float(request.form.get("study_hours", 0))
        attendance_pct  = float(request.form.get("attendance_pct", 0))
        assignments     = float(request.form.get("assignments", 0))
        prev_score      = float(request.form.get("prev_score", 0))
        sleep_hours     = float(request.form.get("sleep_hours", 0))
        extracurricular = float(request.form.get("extracurricular", 0))

        # Engineered features (must match training)
        study_x_attendance = study_hours * attendance_pct / 100
        study_x_sleep      = study_hours * sleep_hours
        prev_x_assignments = prev_score  * assignments / 10
        wellness_score     = (sleep_hours / 10 + attendance_pct / 100) / 2

        input_data = np.array([[
            study_hours, attendance_pct, assignments, prev_score,
            sleep_hours, extracurricular,
            study_x_attendance, study_x_sleep, prev_x_assignments, wellness_score
        ]])

        predictions = {}
        for name, model in models.items():
            pred = float(model.predict(input_data)[0])
            pred = round(min(max(pred, 25), 100), 1)
            predictions[name] = pred

        avg_pred   = round(np.mean(list(predictions.values())), 1)
        spread     = max(predictions.values()) - min(predictions.values())
        confidence = "High" if spread < 5 else "Medium" if spread < 10 else "Low"

        return jsonify({
            "success":     True,
            "predictions": predictions,
            "average":     avg_pred,
            "confidence":  confidence
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/stats")
@login_required
def get_stats():
    """API endpoint for statistics."""
    return jsonify(stats)


# ── 7. RUN THE APP ────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  🚀 Cloud-Based ML Predictive Analytics System (UPGRADED)")
    print("  College Project | Python + Flask + Scikit-Learn")
    print("="*60)
    print(f"  📊 Dataset: {stats['total_records']} student records (+ 4 engineered features)")
    print(f"  📈 Average Score: {stats['avg_score']} | Range: {stats['min_score']:.0f}-{stats['max_score']:.0f}")
    print(f"  🤖 Models trained: {', '.join(models.keys())}")
    print()
    for name, res in results.items():
        print(f"    ✓ {name:20s} → R²: {res['r2']}%  MAE: {res['mae']}  RMSE: {res['rmse']}")
    print()
    print("  🌐 Welcome page:  http://127.0.0.1:5000/")
    print("  🔑 Login page:    http://127.0.0.1:5000/login")
    print("  📊 Dashboard:     http://127.0.0.1:5000/dashboard")
    print()
    print("  🔐 Demo login →  username: admin  |  password: admin123")
    print("="*60 + "\n")
    app.run(debug=True)