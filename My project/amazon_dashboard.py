import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, kruskal
import statsmodels.formula.api as smf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ==========================================
# 1. DATA LOADING & CLEANING
# ==========================================
df = pd.read_csv("C:/Users/HP/Downloads/Downloads/Himanshu files/IRL Projects/amazon.csv")
print(df.shape)
display(df.head())

df[["discounted_price", "discount_percentage", "rating", "rating_count"]].info()

df["discounted_price"] = pd.to_numeric(df["discounted_price"].astype(str).str.replace("₹", "", regex=False).str.replace(",", "", regex=False), errors="coerce")
df["discount_percentage"] = pd.to_numeric(df["discount_percentage"].astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False), errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["rating_count"] = pd.to_numeric(df["rating_count"].astype(str).str.replace(",", "", regex=False), errors="coerce")
df["actual_price"] = pd.to_numeric(df["actual_price"].astype(str).str.replace("₹", "", regex=False).str.replace(",", "", regex=False), errors="coerce")

print(df.isna().sum())

df["rating"] = df["rating"].fillna(df["rating"].median())
df["rating_count"] = df["rating_count"].fillna(0)

print(df.isna().sum())
print("Duplicates:", df.duplicated().sum())

df = df.drop_duplicates()
print(f"Final dataset shape (rows, columns): {df.shape}")
print(f"Remaining missing values:\n{df.isna().sum().sum()}")

# ==========================================
# 2. EXPLORATORY DISTRIBUTIONS & OUTLIERS
# ==========================================
seg = df[["discounted_price", "discount_percentage", "rating", "rating_count"]].copy()
seg.info()
seg.hist(bins=30, figsize=(10, 8))
plt.tight_layout()
plt.savefig("seg_distributions.png")
plt.show()

print("discounted_price skew:", df["discounted_price"].skew())
print("discount_percentage skew:", df["discount_percentage"].skew())
print("rating skew:", df["rating"].skew())
print("rating_count skew:", df["rating_count"].skew())

seg.plot(kind="box", subplots=True, layout=(1, 4), figsize=(12, 4))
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

print("discounted_price outliers:", count_outliers(seg["discounted_price"]))
print("discount_percentage outliers:", count_outliers(seg["discount_percentage"]))
print("rating outliers:", count_outliers(seg["rating"]))
print("rating_count outliers:", count_outliers(seg["rating_count"]))
print(count_outliers(seg["rating_count"]) / len(seg) * 100, "% of rows")

# ==========================================
# 3. FEATURE ENGINEERING & DISCOUNT-RATING ANALYSIS
# ==========================================
df["maincategory"] = df["category"].str.split('|').str[0]
df["subcategory"] = df["category"].str.split('|').str[-1]
df["money_saved"] = df["actual_price"] - df["discounted_price"]
cat_count = df["maincategory"].value_counts()
print(cat_count)

plt.figure(figsize=(8, 5))
sns.regplot(data=df, x="discount_percentage", y="rating", scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
plt.title("Discount Percentage vs Rating")
plt.xlabel("Discount Percentage (%)")
plt.ylabel("Rating")
plt.savefig("discount_rating_scatter.png", bbox_inches="tight")
plt.show()

df["discount_range"] = pd.cut(df["discount_percentage"], bins=[0, 20, 40, 60, 100], labels=["0-20%", "20-40%", "40-60%", "60%+"], include_lowest=True)
range_avg = df.groupby("discount_range", observed=False)["rating"].mean()
plt.figure(figsize=(8, 5))
sns.barplot(x=range_avg.index, y=range_avg.values, color="steelblue")
plt.title("Average Rating by Discount Range")
plt.xlabel("Discount Range")
plt.ylabel("Average Rating")
plt.ylim(3, 5)
plt.savefig("avg_rating_by_discount_range.png", bbox_inches="tight")
plt.show()

pearson = df["discount_percentage"].corr(df["rating"], method="pearson")
spearman = df["discount_percentage"].corr(df["rating"], method="spearman")
print("Pearson:", pearson)
print("Spearman:", spearman)

pr, pp = pearsonr(df["discount_percentage"], df["rating"])
sr, sp = spearmanr(df["discount_percentage"], df["rating"])
print(f"Pearson r = {pr:.4f}, p-value = {pp:.6f}")
print(f"Spearman rho = {sr:.4f}, p-value = {sp:.6f}")
print("Pearson:", "Reject H0" if pp < 0.05 else "Fail to reject H0")
print("Spearman:", "Reject H0" if sp < 0.05 else "Fail to reject H0")

# ==========================================
# 4. REGRESSION MODELING
# ==========================================
counts = df["maincategory"].value_counts()
small = counts[counts < 30].index
df["maincategory"] = df["maincategory"].replace(small, "Other")

model1 = smf.ols("rating ~ discount_percentage", data=df).fit()
print(model1.summary())

model2 = smf.ols("rating ~ discount_percentage + discounted_price + rating_count + C(maincategory)", data=df).fit()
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
model3 = smf.ols("rating ~ discount_percentage + log_price + log_rating_count + C(maincategory)", data=df).fit()
print(model3.summary())

print("Log model discount coefficient:", model3.params["discount_percentage"])
print("Log model p-value:", model3.pvalues["discount_percentage"])
print("Log model R-squared:", model3.rsquared)

# ==========================================
# 5. SENTIMENT ANALYSIS (VADER)
# ==========================================
rev = df[["product_id", "product_name", "category", "maincategory", "rating", "review_title", "review_content"]].copy()
rev.info()
print(rev[["review_title", "review_content"]].isnull().sum())
rev = rev.dropna(subset=["review_title", "review_content"])
print("Duplicate products:", rev.duplicated(subset="product_id").sum())
rev = rev.drop_duplicates(subset="product_id").reset_index(drop=True)
print("Final rows:", rev.shape[0])

analyzer = SentimentIntensityAnalyzer()
rev["sentiment_score"] = rev["review_content"].apply(lambda t: analyzer.polarity_scores(str(t))["compound"])
rev["sentiment"] = "neutral"
rev.loc[rev["sentiment_score"] >=