"""MovieIQ: Predictive Analytics on Film Success (Streamlit app)

Run with:  streamlit run MovieIQ.py
Needs these files in the same folder: movies.csv, model.pkl
"""

import ast

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

# ---------- Page setup ----------
st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")
sns.set_theme(style="whitegrid")


# ---------- Load and prepare data (same steps as the notebook) ----------
@st.cache_data  # cache = Streamlit does not reload the file on every click
def load_data():
    df = pd.read_csv("movies.csv")
    # Target: success = revenue > budget
    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    # Convert the genres text into a single genre name; empty lists -> "Unknown"
    names = df["genres"].apply(lambda t: [g["name"] for g in ast.literal_eval(t)])
    df["main_genre"] = names.apply(lambda g: g[0] if len(g) > 0 else "Unknown")
    return df


@st.cache_resource  # load the trained model only once
def load_model():
    saved = joblib.load("model.pkl")  # dict with "model" and "columns"
    return saved["model"], saved["columns"]


df = load_data()
model, model_columns = load_model()

# ---------- Title ----------
st.title("🎬 MovieIQ: Predicting Film Success")
st.write("A movie is **successful** when its revenue is greater than its budget.")

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
all_genres = sorted(df["main_genre"].unique())
chosen_genres = st.sidebar.multiselect("Genre", all_genres, default=all_genres)
min_vote = st.sidebar.slider(
    "Minimum vote average",
    float(df["vote_average"].min()),
    float(df["vote_average"].max()),
    float(df["vote_average"].min()),
    step=0.1,
)

# Apply the filters
filtered = df[(df["main_genre"].isin(chosen_genres)) & (df["vote_average"] >= min_vote)]

if filtered.empty:
    st.warning("No movies match these filters. Try widening them.")
    st.stop()  # stop here so the charts below do not crash

# ---------- Key numbers ----------
c1, c2, c3 = st.columns(3)
c1.metric("Movies shown", len(filtered))
c2.metric("Success rate", f"{filtered['success'].mean() * 100:.1f}%")
c3.metric("Average vote", f"{filtered['vote_average'].mean():.2f}")

tab1, tab2, tab3 = st.tabs(["📊 EDA charts", "🧪 Statistical tests", "🔮 Predict a movie"])

# ---------- Tab 1: EDA charts (update with the filters) ----------
with tab1:
    left, right = st.columns(2)

    with left:
        st.subheader("Budget vs Revenue")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.scatterplot(data=filtered, x="budget", y="revenue", hue="success", alpha=0.5, ax=ax)
        top = max(filtered["budget"].max(), filtered["revenue"].max())
        ax.plot([0, top], [0, top], color="black", linestyle="--", label="Break-even")
        ax.legend()
        st.pyplot(fig)

    with right:
        st.subheader("Success rate per genre")
        rate = filtered.groupby("main_genre")["success"].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(x=rate.values, y=rate.index, color="seagreen", ax=ax)
        ax.set_xlabel("Success rate")
        ax.set_ylabel("")
        st.pyplot(fig)

    st.subheader("Popularity, runtime and vote average by success")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["popularity", "runtime", "vote_average"]):
        sns.boxplot(data=filtered, x="success", y=col, ax=ax)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "success"]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(filtered[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)

# ---------- Tab 2: Statistical tests (always on the full dataset, like the notebook) ----------
with tab2:
    st.caption("These tests use the full dataset, so they match the notebook.")
    won = df[df["success"] == 1]
    lost = df[df["success"] == 0]

    st.subheader("T-test: popularity (successful vs unsuccessful)")
    t_stat, p_val = stats.ttest_ind(won["popularity"], lost["popularity"], equal_var=False)
    st.write(f"Mean popularity: {won['popularity'].mean():.2f} (successful) vs "
             f"{lost['popularity'].mean():.2f} (unsuccessful)")
    st.write(f"t = {t_stat:.2f}, p-value = {p_val:.4f}")
    if p_val < 0.05:
        st.success("p < 0.05: reject H0. The difference is statistically significant, but small.")
    else:
        st.info("p >= 0.05: no significant difference.")

    st.subheader("Chi-square test: genre vs success")
    table = pd.crosstab(df["main_genre"], df["success"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(table)
    st.write(f"chi-square = {chi2:.2f}, degrees of freedom = {dof}, p-value = {p_chi:.4f}")
    if p_chi < 0.05:
        st.success("p < 0.05: genre is associated with success.")
    else:
        st.info("p >= 0.05: no evidence that genre is associated with success.")

# ---------- Tab 3: Prediction form ----------
with tab3:
    st.subheader("Enter a movie's details")
    with st.form("predict_form"):
        a, b = st.columns(2)
        budget = a.number_input("Budget ($)", min_value=1_000_000, max_value=500_000_000,
                                value=100_000_000, step=5_000_000)
        popularity = a.slider("Popularity", 0.0, 100.0, 50.0)
        runtime = b.slider("Runtime (minutes)", 60, 200, 120)
        vote_avg = b.slider("Vote average", 1.0, 10.0, 6.0, step=0.1)
        genre = st.selectbox("Genre", all_genres)
        submitted = st.form_submit_button("Predict")

    if submitted:
        # Build one row with exactly the same columns the model was trained on
        row = pd.DataFrame([[0] * len(model_columns)], columns=model_columns)
        row["budget"] = budget
        row["popularity"] = popularity
        row["runtime"] = runtime
        row["vote_average"] = vote_avg
        genre_col = f"main_genre_{genre}"
        if genre_col in row.columns:
            row[genre_col] = 1

        prediction = model.predict(row)[0]
        prob = model.predict_proba(row)[0][1]

        if prediction == 1:
            st.success(f"Prediction: SUCCESS (estimated probability {prob * 100:.1f}%)")
        else:
            st.error(f"Prediction: NOT successful (probability of success {prob * 100:.1f}%)")

    st.info(
        "Limitation: in this dataset, most movies (about 81%) are successful and the features "
        "are only weakly linked to success, so this model is barely better than always guessing "
        "'success'. Treat its predictions with caution."
    )
