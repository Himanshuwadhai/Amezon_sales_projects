# Generated from: Amazon sale report .ipynb
# Converted at: 2026-12-07T13:22:52.475Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Amazon Sales Dashboard", page_icon="🛒", layout="wide")
sns.set_theme(style="whitegrid")
st.markdown(
    """<style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {background:#1F2A44; border-radius:12px; padding:14px 18px;}
    div[data-testid="stMetric"] * {color:#FFFFFF !important;}
    h1 {color:#1F2A44;}
    h2 {color:#1F2A44; border-bottom:3px solid #E67E00; padding-bottom:4px; margin-top:2rem;}
    </style>""",
    unsafe_allow_html=True,
)

st.title("🛒 Amazon Sales Dashboard")
st.caption("Discounts, ratings, sentiment, ranking, anomalies and rating prediction")

# Show print() output and charts on the page (Streamlit does not show them by default)
_NEW_ST = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)

def _table(obj):
    if isinstance(obj, pd.Series):
        obj = obj.to_frame()
    long_text = any(obj[c].astype(str).str.len().max() > 60
                    for c in obj.columns if obj[c].dtype == object) if len(obj) else False
    if long_text:
        st.table(obj)                      # st.table wraps long text properly
    else:
        if _NEW_ST:
            st.dataframe(obj, width="stretch")
        else:
            st.dataframe(obj, use_container_width=True)

def print(*args, **kwargs):
    if len(args) == 1 and isinstance(args[0], (pd.DataFrame, pd.Series)):
        _table(args[0])
    elif len(args) == 1 and hasattr(args[0], "as_text"):       # statsmodels summary
        st.code(args[0].as_text(), language=None)
    elif len(args) == 1 and isinstance(args[0], list) and all(isinstance(a, str) for a in args[0]):
        for a in args[0]:                                      # list of review texts -> paragraphs
            st.markdown("> " + a.replace("$", "\\$").replace("\n", " "))
    else:
        st.write(" ".join(str(a) for a in args).replace("$", "\\$").replace("\n", "  \n"))

def _show(*args, **kwargs):
    fig = plt.gcf()
    fig.set_facecolor("white")
    n = len(fig.axes)
    # Box plots with extreme outliers collapse into flat lines -> use a log-style scale on those axes
    if n >= 4:
        for ax in fig.axes:
            lo, hi = ax.get_ylim()
            if not ax.patches and ax.lines and hi > 1000:
                ax.set_yscale("symlog", linthresh=10)
                ax.set_ylim(0, hi * 1.5)
    # Legends go outside the plotting area so they never cover the data
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            try:
                leg.set_loc("upper left")
                leg.set_bbox_to_anchor((1.01, 1))
            except Exception:
                pass
    # Rotate crowded x labels so they do not collide with each other
    for ax in fig.axes:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if n >= 4 or (len(labels) > 3 and max([len(x) for x in labels] + [0]) > 8):
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    # Sensible size per chart type: more panels -> wider, never too flat
    w, h = fig.get_size_inches()
    if n >= 4:
        w, h = (9, 7) if any(ax.patches for ax in fig.axes) else (10, 5)
    else:
        s = min(1.0, 8.5 / w)
        w, h = w * s, max(h * s, 4.0)
    fig.set_size_inches(w, h)
    fig.set_dpi(100)
    try:
        fig.set_layout_engine("constrained")   # keeps titles, labels and legends from overlapping
    except Exception:
        fig.tight_layout()
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        if _NEW_ST:
            st.pyplot(fig, width="content")
        else:
            st.pyplot(fig, use_container_width=False)
    plt.close("all")

plt.show = _show

df = pd.read_csv("amazon.csv")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Products", f"{df.shape[0]:,}")
k2.metric("Columns", df.shape[1])
k3.metric("Main categories", df["category"].str.split("|").str[0].nunique())
k4.metric("Avg rating", f"{pd.to_numeric(df['rating'], errors='coerce').mean():.2f} ⭐")

# ===== 1. Data Overview & Cleaning =====
print(df.shape)
df.head()

df[["discounted_price", "discount_percentage","rating","rating_count"]].info()

df["discounted_price"] =pd.to_numeric (
    df["discounted_price"].astype(str)
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False),
    errors = "coerce" 
)
df["discount_percentage"] = pd.to_numeric(
    df["discount_percentage"].astype(str)
    .str.replace("%","" ,regex = False)
    .str.replace("," , "", regex = False),
    errors = "coerce"
)
df["rating"] = pd.to_numeric(
    df["rating"],errors = "coerce"
)
df["rating_count"] =pd.to_numeric (
    df["rating_count"].astype(str)
    .str.replace("," , "", regex = False),
    errors = "coerce"
)

df["actual_price"] = pd.to_numeric(
    df["actual_price"].astype(str)
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False),
    errors = "coerce"
)

df.isna().sum()

df["rating"] = df["rating"].fillna(df["rating"].median())
df["rating_count"] = df["rating_count"].fillna(0)

df.isna().sum()

df.duplicated().sum()

# ===== 2. Distributions & Outliers =====
seg = df[["discounted_price", "discount_percentage","rating","rating_count"]].copy()
seg.info()
seg.hist(bins = 30, figsize = (10,8))
plt.suptitle("Distributions of Price, Discount, Rating and Rating Count")
plt.tight_layout()
plt.savefig("seg_distributions.png")
plt.show()
print("discounted_price:", df["discounted_price"].skew())
print("discount_percentage:", df["discount_percentage"].skew())
print("rating:", df["rating"].skew())
print("rating_count:", df["rating_count"].skew())

seg.plot(kind = "box", subplots = True,
         layout = (1,4) , figsize =(12,4))
plt.suptitle("Box Plots of Price, Discount, Rating and Rating Count")
plt.tight_layout()
plt.savefig("seg_boxplots.png")
plt.show()
def count_outliers(s):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return ((s < lower) | (s > upper)).sum()
print("discounted_price:", count_outliers(seg["discounted_price"]))
print("discount_percentage:", count_outliers(seg["discount_percentage"]))
print("rating:", count_outliers(seg["rating"]))
print("rating_count:", count_outliers(seg["rating_count"]))
print(count_outliers(seg["rating_count"]) / len(seg) * 100, "% of rows")

df = df.drop_duplicates()
print(f"Final dataset shape (rows, columns): {df.shape}")
print(f"Remaining missing values:\n{df.isna().sum().sum()}")

# ===== 3. Do Discounts Affect Ratings? =====
df["maincategory"]= df["category"].str.split('|').str[0]
df["subcategory"]= df["category"].str.split('|').str[-1]
df["money_saved"] = df["actual_price"] - df["discounted_price"]
cat_count = df["maincategory"].value_counts()
print(cat_count)

plt.figure(figsize=(8, 5))
sns.regplot(data = df,x="discount_percentage", y="rating",
            scatter_kws={"alpha": 0.5}, line_kws={"color": "red"})
plt.title("Discount Percentage vs Rating")
plt.xlabel("Discount Percentage (%)")
plt.ylabel("Rating")
plt.savefig("discount_rating_scatter.png", bbox_inches="tight")
plt.show()

df["discount_range"] = pd.cut(
    df["discount_percentage"],
    bins=[0, 20, 40, 60, 100],
    labels=["0-20%", "20-40%", "40-60%", "60%+"],
    include_lowest=True
)
range_avg= df.groupby("discount_range")["rating"].mean()
plt.figure(figsize=(8, 5))
sns.barplot(x=range_avg.index, y=range_avg.values, color="#1F4E79")
plt.title("Average Rating by Discount Range")
plt.xlabel("Discount Range")
plt.ylabel("Average Rating")
plt.ylim(3, 5)
plt.savefig("avg_rating_by_discount_range.png", bbox_inches="tight")
plt.show()

pearson = df["discount_percentage"].corr(df["rating"], method = "pearson")
spearman = df["discount_percentage"].corr(df["rating"], method = "spearman")
print("Pearson", pearson)
print("Spearman", spearman)

from scipy.stats import pearsonr, spearmanr

pr, pp = pearsonr(df["discount_percentage"], df["rating"])
sr, sp = spearmanr(df["discount_percentage"], df["rating"])
print(f"Pearson r = {pr:.4f}, p-value = {pp:.6f}")
print(f"Spearman rho = {sr:.4f}, p-value = {sp:.6f}")
print("Pearson:", "Reject H0" if pp < 0.05 else "Fail to reject H0")
print("Spearman:", "Reject H0" if sp < 0.05 else "Fail to reject H0")

import statsmodels.formula.api as smf
counts = df["maincategory"].value_counts()
small = counts[counts < 30].index
df["maincategory"] = df["maincategory"].replace(small, "Other")
model1 = smf.ols("rating ~ discount_percentage", data=df).fit()
print(model1.summary())
model2 = smf.ols(
    "rating ~ discount_percentage + discounted_price + rating_count + C(maincategory)",
    data=df
).fit()
print(model2.summary())
print("Discount coefficient:", model2.params["discount_percentage"])
print("p-value:", model2.pvalues["discount_percentage"])
print("R-squared:", model2.rsquared)
print("Simple model coefficient:", model1.params["discount_percentage"])
print("Full model coefficient:", model2.params["discount_percentage"])
print("Simple R-squared:", model1.rsquared)
print("Full R-squared:", model2.rsquared)
df["log_price"] = np.log1p(df["discounted_price"])
df["log_rating_count"] = np.log1p(df["rating_count"])

model3 = smf.ols(
    "rating ~ discount_percentage + log_price + log_rating_count + C(maincategory)",
    data=df
).fit()
print(model3.summary())
print("Log model discount coefficient:", model3.params["discount_percentage"])
print("Log model p-value:", model3.pvalues["discount_percentage"])
print("Log model R-squared:", model3.rsquared)

st.subheader("Summary")
st.markdown(
    f"There is very little correlation between discounts and ratings. The correlations are almost zero "
    f"(Pearson {pr:.3f}, Spearman {sr:.3f}), and even after controlling for price, rating count and category, "
    f"discounts explain next to no variation in ratings (coefficient {model2.params['discount_percentage']:.4f}, "
    f"R-squared {model2.rsquared:.3f}). Therefore, discounts do not really describe customer satisfaction."
)
st.markdown(
    "A correlation does not imply causation. Brand and product quality can influence both the discount and the "
    "rating. Sellers may also discount a product to attract more buyers, so the cause could run in reverse. "
    "Not every buyer leaves a rating, and the data is purely observational, with no experiment behind it."
)


# ===== 4. Review Sentiment Analysis =====
rev = df[["product_id", "product_name", "category", "maincategory",
         "rating", "review_title", "review_content"]].copy()
rev.info()
print(rev[["review_title", "review_content"]].isnull().sum())
rev = rev.dropna(subset =["review_title", "review_content"])
print("Duplicate products:", rev.duplicated(subset="product_id").sum())
rev = rev.drop_duplicates(subset="product_id").reset_index(drop=True)
print("Final rows:", rev.shape[0])

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
analyzer = SentimentIntensityAnalyzer()
rev["sentiment_score"] = rev["review_content"].apply(
    lambda t: analyzer.polarity_scores(str(t))["compound"])
rev["sentiment"] = np.select(
    [rev["sentiment_score"] >= 0.05, rev["sentiment_score"] <= -0.05],
    ["positive", "negative"],
    default="neutral")
counts = rev["sentiment"].value_counts()
percent = (rev["sentiment"].value_counts(normalize=True) * 100).round(1)
sentiment_summary = pd.DataFrame({"products": counts, "percentage": percent})
print(counts)
print(sentiment_summary)
print("Total products:", len(rev))

counts = rev["sentiment"].value_counts().reindex(["positive", "neutral", "negative"])
plt.figure(figsize=(7, 5))
bars = plt.bar(counts.index, counts.values, color=["#1B7F4B", "#D98E04", "#B03A2E"])
plt.bar_label(bars)
plt.title("Overall Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Products")
plt.savefig("sentiment_bar.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(rev["sentiment_score"], bins=30, kde=True, color="#1F4E79")
plt.axvline(-0.05, color="red", linestyle="--")
plt.axvline(0.05, color="red", linestyle="--")
plt.title("Distribution of Sentiment Scores")
plt.xlabel("VADER Compound Score")
plt.ylabel("Number of Products")
plt.savefig("sentiment_hist.png", dpi=300, bbox_inches="tight")
plt.show()

mix = pd.crosstab(rev["maincategory"], rev["sentiment"], normalize="index") * 100
mix = mix.reindex(columns=["positive", "neutral", "negative"]).round(1)
print(mix)
mix.plot(kind="bar", stacked=True, figsize=(10, 6), color=["#1B7F4B", "#D98E04", "#B03A2E"])
plt.title("Sentiment Mix by Product Category")
plt.xlabel("Category")
plt.ylabel("Percentage of Products")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Sentiment")
plt.savefig("sentiment_by_category.png", bbox_inches="tight")
plt.show()
cat_summary = rev.groupby("maincategory").agg(avg_score=("sentiment_score", "mean"),products=("sentiment_score", "count")).sort_values("avg_score", ascending=False)
print(cat_summary)

from scipy.stats import kruskal
groups = rev.groupby("maincategory")["sentiment_score"].apply(list)
stat, p = kruskal(*groups)
print("Kruskal-Wallis H =", round(stat, 3))
print("p-value =", p)
print("Decision:", "Reject H0" if p < 0.05 else "Fail to reject H0")
print(rev.groupby("maincategory")["sentiment_score"].mean().sort_values(ascending=False))

rev["is_negative"] = (rev["sentiment"] == "negative")
overall_neg = rev["is_negative"].mean() * 100
print("Overall negative share:", round(overall_neg, 1), "%")
cat_neg = (rev.groupby("maincategory")["is_negative"].mean() * 100).round(1)
print(cat_neg.sort_values(ascending=False))
print(rev.nsmallest(10, "sentiment_score")[["product_name", "maincategory", "rating", "sentiment_score"]])

high_rating_negative = rev[(rev["rating"] >= 4) & (rev["sentiment"] == "negative")]
low_rating_positive = rev[(rev["rating"] < 3.5) & (rev["sentiment"] == "positive")]
print("High rating but negative sentiment:", len(high_rating_negative))
print("Low rating but positive sentiment:", len(low_rating_positive))
print(high_rating_negative[["product_name", "rating", "sentiment_score"]].head(5))
print(high_rating_negative["review_content"].str[:300].head(3).tolist())
print(low_rating_positive[["product_name", "rating", "sentiment_score"]].head(5))
print(low_rating_positive["review_content"].str[:300].head(3).tolist())

st.subheader("Limitations")
st.markdown(
    "All reviews are consolidated into one text per product, giving an average sentiment score. This can mask "
    "negative opinions and pull the score toward the positive end, making the share of negative products look "
    "smaller than it is. VADER analyses words rather than meaning, so it can misread sarcasm and reviews that "
    "criticise delivery or packaging instead of the product. Ratings and reviews come from different customers, "
    "and categories with few products give less reliable results. The analysis shows association, not why "
    "customers feel a certain way."
)


# ===== 5. Product Ranking Score =====
C = df["rating"].mean()                  
m = df["rating_count"].quantile(0.75) 
v = df["rating_count"]                   
R = df["rating"]
df["adj_rating"] = (v / (v + m)) * R + (m / (v + m)) * C
print("C =", round(C, 3), "| m =", m)
cols = ["product_name", "rating", "rating_count", "adj_rating"]
print(df.nsmallest(5, "rating_count")[cols]) 
print(df.nlargest(5, "rating_count")[cols])  
print("C =", round(C, 3), "| m =", m)



C = df["rating"].mean()
m = df["rating_count"].quantile(0.75)
df["adj_rating"] = (
    (df["rating_count"] / (df["rating_count"] + m)) * df["rating"]
    + (m / (df["rating_count"] + m)) * C
)
df["log_rating_count"] = np.log1p(df["rating_count"])
df["log_price"] = np.log1p(df["discounted_price"])
df["rating_n"] = (df["adj_rating"] - df["adj_rating"].min()) / (df["adj_rating"].max() - df["adj_rating"].min())
df["count_n"] = (df["log_rating_count"] - df["log_rating_count"].min()) / (df["log_rating_count"].max() - df["log_rating_count"].min())
df["price_n"] = (df["log_price"] - df["log_price"].min()) / (df["log_price"].max() - df["log_price"].min())
df["discount_n"] = (df["discount_percentage"] - df["discount_percentage"].min()) / (df["discount_percentage"].max() - df["discount_percentage"].min())
df["price_n"] = 1 - df["price_n"]
print(df[["rating_n", "count_n", "price_n", "discount_n"]].describe())

w_rating = 0.40
w_count = 0.30
w_discount = 0.15
w_price = 0.15
print("Total weight:", w_rating + w_count + w_discount + w_price)
df["score"] = (
    w_rating * df["rating_n"]
    + w_count * df["count_n"]
    + w_discount * df["discount_n"]
    + w_price * df["price_n"]
)
print(df["score"].describe())

df["rank"] = df["score"].rank(ascending=False, method="first")
top10 = df.sort_values("score", ascending=False).head(10)[
    ["rank", "product_name", "rating", "rating_count", "discounted_price", "discount_percentage", "score"]].copy()
top10["product_name"] = top10["product_name"].str[:50]
print(top10)
print(df.sort_values("score", ascending=False).head(10)["maincategory"].value_counts())

def calc_score(w_rating, w_count, w_discount, w_price):
    return (
        w_rating * df["rating"]
        + w_count * df["rating_count"]
        + w_discount * df["discount_percentage"]
        + w_price * df["discounted_price"]
    )
scores = pd.DataFrame()
scores["original"] = calc_score(0.40, 0.30, 0.15, 0.15)
scores["v1_rating_up"] = calc_score(0.45, 0.25, 0.15, 0.15)     
scores["v2_count_up"] = calc_score(0.35, 0.35, 0.15, 0.15)      
scores["v3_discount_up"] = calc_score(0.40, 0.30, 0.20, 0.10)   
scores["v4_price_up"] = calc_score(0.40, 0.30, 0.10, 0.20)
top_orig = set(scores["original"].nlargest(10).index)
top_v1 = set(scores["v1_rating_up"].nlargest(10).index)
top_v2 = set(scores["v2_count_up"].nlargest(10).index)
top_v3 = set(scores["v3_discount_up"].nlargest(10).index)
top_v4 = set(scores["v4_price_up"].nlargest(10).index)
print("v1 stays in top 10:", len(top_orig & top_v1), "of 10")
print("v2 stays in top 10:", len(top_orig & top_v2), "of 10")
print("v3 stays in top 10:", len(top_orig & top_v3), "of 10")
print("v4 stays in top 10:", len(top_orig & top_v4), "of 10")
always = top_orig & top_v1 & top_v2 & top_v3 & top_v4
print("Products in the top 10 in every version:", len(always))
print(df.loc[list(always), ["product_id", "product_name", "rating", "rating_count"]])
dropped = top_orig - always
print("Original top 10 products that drop out in at least one version:")
print(df.loc[list(dropped), ["product_id", "product_name", "rating", "rating_count"]])
entered = (top_v1 | top_v2 | top_v3 | top_v4) - top_orig
print("New products that enter the top 10 in some version:")
print(df.loc[list(entered), ["product_id", "product_name", "rating", "rating_count"]])

# ===== 6. Anomaly Detection (IQR vs Isolation Forest) =====
num = ["actual_price", "discounted_price", "discount_percentage", "rating", "rating_count"]
q1 = df[num].quantile(0.25)
q3 = df[num].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
print(pd.DataFrame({"lower_limit": lower, "upper_limit": upper}))
flags = (df[num] < lower) | (df[num] > upper)
print(flags.sum())
iqr_anomaly = flags.sum(axis=1) >= 1
print("IQR anomalies:", iqr_anomaly.sum())
print("Share of products:", round(iqr_anomaly.mean() * 100, 1), "%")

num = ["actual_price", "discounted_price", "discount_percentage", "rating", "rating_count"]
X = df[num].copy()
X["actual_price"] = np.log1p(X["actual_price"])
X["discounted_price"] = np.log1p(X["discounted_price"])
X["rating_count"] = np.log1p(X["rating_count"])
X = X.fillna(X.median())
X = ((X - X.mean()) / X.std()).to_numpy()
rng = np.random.default_rng(42)
def c_factor(n):
    if n <= 1:
        return 0
    if n == 2:
        return 1
    return 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
def build_tree(data, depth, max_depth):
    n = data.shape[0]
    if depth >= max_depth or n <= 1:
        return {"size": n}
    q = rng.integers(0, data.shape[1])     
    lo, hi = data[:, q].min(), data[:, q].max()
    if lo == hi:
        return {"size": n}
    split = rng.uniform(lo, hi)                   
    return {"q": q, "split": split,
            "left": build_tree(data[data[:, q] < split], depth + 1, max_depth),
            "right": build_tree(data[data[:, q] >= split], depth + 1, max_depth)}
def path_length(x, tree, depth=0):
    if "size" in tree:
        return depth + c_factor(tree["size"])
    if x[tree["q"]] < tree["split"]:
        return path_length(x, tree["left"], depth + 1)
    return path_length(x, tree["right"], depth + 1)
n_trees = 100
psi = min(256, len(X))
max_depth = int(np.ceil(np.log2(psi)))
trees = [build_tree(X[rng.choice(len(X), psi, replace=False)], 0, max_depth) for _ in range(n_trees)]
avg_path = np.array([np.mean([path_length(x, t) for t in trees]) for x in X])
if_score = pd.Series(2 ** (-avg_path / c_factor(psi)), index=df.index)
if_anomaly = if_score >= if_score.quantile(0.95)    
print("Isolation Forest anomalies:", if_anomaly.sum())
print("Share of products:", round(if_anomaly.mean() * 100, 1), "%")
print(if_score.describe())

both = iqr_anomaly & if_anomaly
iqr_only = iqr_anomaly & ~if_anomaly
if_only = ~iqr_anomaly & if_anomaly
neither = ~iqr_anomaly & ~if_anomaly
print(both.sum())
print( iqr_only.sum())
print(if_only.sum())
print( neither.sum())
num = ["actual_price", "discounted_price", "discount_percentage", "rating", "rating_count"]
print("Isolation Forest only (normal in every single feature, unusual together):")
print(df.loc[if_score[if_only].nlargest(5).index, ["product_name"] + num])
print("IQR only (extreme in one feature, but not unusual overall):")
print(df.loc[iqr_only & (df["rating_count"] > 0)].head(5)[["product_name"] + num])

num = ["actual_price", "discounted_price", "discount_percentage", "rating", "rating_count"]
df[num].plot(kind="box", subplots=True, layout=(1, 5), figsize=(16, 4), sharey=False)
plt.suptitle("Box Plots of the Five Features")
plt.gcf().supxlabel("Features")
plt.gcf().supylabel("Value")
plt.show()
group = pd.Series("normal", index=df.index, name="Anomaly type")
group[iqr_only] = "IQR only"
group[if_only] = "Isolation Forest only"
group[both] = "both"
sns.scatterplot(x=df["discounted_price"], y=df["rating_count"], hue=group)
plt.xscale("log")
plt.title("Discounted Price vs Rating Count")
plt.xlabel("Discounted Price (log scale)")
plt.ylabel("Rating Count")
plt.show()
sns.scatterplot(x=df["discount_percentage"], y=df["rating"], hue=group)
plt.title("Discount Percentage vs Rating")
plt.xlabel("Discount Percentage (%)")
plt.ylabel("Rating")
plt.show()

top_idx = if_score[both].nlargest(10).index
print("Number selected:", len(top_idx))
cols = ["product_name", "maincategory", "actual_price", "discounted_price",
        "discount_percentage", "rating", "rating_count"]
print(df.loc[top_idx, cols])
reviews = df.loc[top_idx, ["product_name", "review_content"]].copy()
reviews["review_content"] = reviews["review_content"].str[:200]
print(reviews)

t = df.loc[top_idx, ["product_name", "actual_price", "discounted_price",
                     "discount_percentage", "rating", "rating_count"]].copy()
calc_disc = (t["actual_price"] - t["discounted_price"]) / t["actual_price"] * 100

rules = [
    (t["discounted_price"] > t["actual_price"]) | (t["rating"] > 5) | ((calc_disc - t["discount_percentage"]).abs() > 2),
    t["discount_percentage"] >= 80,
    (t["rating_count"] > upper["rating_count"]) & (t["rating"] >= 4),
    (t["actual_price"] > upper["actual_price"]) & (t["rating"] >= 4),
    (t["rating"] >= 4.3) & (t["rating_count"] < df["rating_count"].median()),
]

t["class"] = np.select(
    rules,
    ["possible database error", "suspicious discount", "unusually popular product",
     "legitimate premium product", "potential commercial opportunity"],
    default="needs manual check")

t["reason"] = np.select(
    rules,
    ["prices, discount or rating do not match each other",
     "discount is 80% or more",
     "rating count is above the IQR limit and rating is 4 or higher",
     "actual price is above the IQR limit and rating is 4 or higher",
     "high rating but few ratings, so demand may be untapped"],
    default="no rule matched, read the name and reviews")
t["product_name"] = t["product_name"].str[:50]
print(t[["product_name", "class", "reason"]])

# ===== 7. Rating Prediction Models =====
X = pd.DataFrame({
    "discounted_price": df["discounted_price"],
    "actual_price": df["actual_price"],
    "discount_percentage": df["discount_percentage"],
    "rating_count": df["rating_count"],
    "review_length": df["review_content"].astype(str).str.len(),
    "maincategory": df["maincategory"],
})
y = df["rating"]

keep = y.notna()
X = X[keep]
y = y[keep]
print(X.select_dtypes("number").assign(rating=y).corr().round(2))
X = X.drop(columns="actual_price")
rng = np.random.default_rng(42)
idx = rng.permutation(len(X))
cut = int(len(X) * 0.8)
X_train, X_test = X.iloc[idx[:cut]], X.iloc[idx[cut:]]
y_train, y_test = y.iloc[idx[:cut]], y.iloc[idx[cut:]]
log_cols = ["discounted_price", "rating_count", "review_length"]
num_cols = ["discount_percentage"]
def preprocess(train, test):
    train, test = train.copy(), test.copy()
    nums = log_cols + num_cols
    train[nums] = train[nums].fillna(train[nums].median())        
    test[nums] = test[nums].fillna(train[nums].median())
    mode = train["maincategory"].mode()[0]
    train["maincategory"] = train["maincategory"].fillna(mode)   
    test["maincategory"] = test["maincategory"].fillna(mode)
    train[log_cols] = np.log1p(train[log_cols])                 
    test[log_cols] = np.log1p(test[log_cols])
    mean, std = train[nums].mean(), train[nums].std()
    train[nums] = (train[nums] - mean) / std                     
    test[nums] = (test[nums] - mean) / std
    train = pd.get_dummies(train, columns=["maincategory"], dtype=float)
    test = pd.get_dummies(test, columns=["maincategory"], dtype=float)
    test = test.reindex(columns=train.columns, fill_value=0)
    return train, test
def mae(a, p): return np.mean(np.abs(a - p))
def rmse(a, p): return np.sqrt(np.mean((a - p) ** 2))
def r2(a, p): return 1 - np.sum((a - p) ** 2) / np.sum((a - np.mean(a)) ** 2)
def fit_base(X, y): return y.mean()
def pred_base(m, X): return np.full(len(X), m)
def fit_lr(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]
def pred_lr(m, X):
    return np.column_stack([np.ones(len(X)), X]) @ m
def fit_tree(X, r, depth=0, max_depth=3, min_leaf=10):
    if depth == max_depth or len(r) < 2 * min_leaf:
        return r.mean()
    best = None
    for j in range(X.shape[1]):
        for t in np.unique(np.quantile(X[:, j], np.linspace(0.05, 0.95, 19))):
            left = X[:, j] <= t
            if left.sum() < min_leaf or (~left).sum() < min_leaf:
                continue
            sse = ((r[left] - r[left].mean()) ** 2).sum() + ((r[~left] - r[~left].mean()) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, j, t)
    if best is None:
        return r.mean()
    _, j, t = best
    left = X[:, j] <= t
    return (j, t, fit_tree(X[left], r[left], depth + 1, max_depth, min_leaf),
                  fit_tree(X[~left], r[~left], depth + 1, max_depth, min_leaf))

def pred_tree(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    j, t, l, r = tree
    out = np.empty(len(X))
    mask = X[:, j] <= t
    out[mask] = pred_tree(l, X[mask])
    out[~mask] = pred_tree(r, X[~mask])
    return out

def fit_gb(X, y, n_trees=100, lr=0.1):
    X, y = np.asarray(X), np.asarray(y)
    base = y.mean()
    pred = np.full(len(y), base)
    trees = []
    for _ in range(n_trees):
        tree = fit_tree(X, y - pred)
        pred = pred + lr * pred_tree(tree, X)
        trees.append(tree)
    return base, trees, lr

def pred_gb(m, X):
    base, trees, lr = m
    X = np.asarray(X)
    pred = np.full(len(X), base)
    for tree in trees:
        pred = pred + lr * pred_tree(tree, X)
    return pred

models = {
    "Baseline (mean)": (fit_base, pred_base),
    "Linear Regression": (fit_lr, pred_lr),
    "Gradient Boosting": (fit_gb, pred_gb),
}
def cross_val(fit, predict, Xr, yr, k=5):
    folds = np.array_split(np.random.default_rng(1).permutation(len(Xr)), k)
    scores_r2, scores_mae = [], []
    for i in range(k):
        val = folds[i]
        trn = np.concatenate([folds[j] for j in range(k) if j != i])
        a, b = preprocess(Xr.iloc[trn], Xr.iloc[val])
        m = fit(a.to_numpy(), yr.iloc[trn].to_numpy())
        p = predict(m, b.to_numpy())
        scores_r2.append(r2(yr.iloc[val].to_numpy(), p))
        scores_mae.append(mae(yr.iloc[val].to_numpy(), p))
    return np.mean(scores_r2), np.std(scores_r2), np.mean(scores_mae)
Xtr, Xte = preprocess(X_train, X_test)
fitted, preds, rows = {}, {}, []
for name, (fit, predict) in models.items():
    m = fit(Xtr.to_numpy(), y_train.to_numpy())
    p = pd.Series(predict(m, Xte.to_numpy()), index=y_test.index)
    cv_r2, cv_std, cv_mae = cross_val(fit, predict, X_train, y_train)
    fitted[name], preds[name] = m, p
    rows.append({"model": name, "MAE": mae(y_test, p), "RMSE": rmse(y_test, p), "R2": r2(y_test, p),
                 "CV R2 mean": cv_r2, "CV R2 std": cv_std, "CV MAE": cv_mae})

results = pd.DataFrame(rows).set_index("model").round(3)
print(results)
best = results.drop("Baseline (mean)")["R2"].idxmax()
pred = preds[best]
err = y_test - pred
print("Best model:", best)
print(err.describe())
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(err, bins=30, color="#1F4E79")
axes[0].set_title("Prediction Errors (Actual - Predicted)")
axes[0].set_xlabel("Error")
axes[0].set_ylabel("Number of Products")
axes[1].scatter(y_test, pred, alpha=0.6)
axes[1].plot([y.min(), y.max()], [y.min(), y.max()], color="red")
axes[1].set_title("Actual vs Predicted Rating")
axes[1].set_xlabel("Actual Rating")
axes[1].set_ylabel("Predicted Rating")
plt.suptitle("Rating Prediction: Error Spread and Actual vs Predicted")
plt.tight_layout()
plt.show()
abs_err = err.abs()
print(abs_err.groupby(X_test["maincategory"]).agg(["mean", "count"]).round(3))
print(abs_err.groupby(pd.cut(X_test["rating_count"], [-1, 100, 1000, 10000, np.inf])).agg(["mean", "count"]).round(3))
print(abs_err.groupby(pd.cut(y_test, [0, 3.5, 4.0, 4.5, 5.0])).agg(["mean", "count"]).round(3))

worst_idx = abs_err.nlargest(10).index
print(pd.DataFrame({"product_name": df.loc[worst_idx, "product_name"].str[:50],
                    "actual": y_test[worst_idx], "predicted": pred[worst_idx].round(2)}))
fit, predict = models[best]
base_r2 = r2(y_test.to_numpy(), predict(fitted[best], Xte.to_numpy()))
groups = {
    "discounted_price": ["discounted_price"],
    "discount_percentage": ["discount_percentage"],
    "rating_count": ["rating_count"],
    "review_length": ["review_length"],
    "maincategory": [c for c in Xte.columns if c.startswith("maincategory_")],
}
imp = {}
for feat, cols in groups.items():
    drops = []
    for seed in range(10):
        Xs = Xte.copy()
        Xs[cols] = Xs[cols].sample(frac=1, random_state=seed).to_numpy()
        drops.append(base_r2 - r2(y_test.to_numpy(), predict(fitted[best], Xs.to_numpy())))
    imp[feat] = np.mean(drops)
importance = pd.Series(imp).sort_values()
print(importance.round(4))

importance.plot(kind="barh", figsize=(8, 4), color="#1F4E79")
plt.title("Feature Importance (drop in R² when the feature is shuffled)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
