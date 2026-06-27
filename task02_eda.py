

import os, sys, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

# ══════════════════════════════════════════════════════════════════════════════
# 0.  PATH SETUP  (auto-detect from any folder)
# ══════════════════════════════════════════════════════════════════════════════
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR,  exist_ok=True)

SEARCH = [
    os.path.join(DATASET_DIR, "train.csv"),
    os.path.join(BASE_DIR,    "train.csv"),
    os.path.join(os.getcwd(), "train.csv"),
]
CSV_PATH = next((p for p in SEARCH if os.path.exists(p)), None)

# ── AUTO-GENERATE dataset if not found ───────────────────────────────────────
if CSV_PATH is None:
    print("⚠️  train.csv not found — generating realistic Titanic dataset …")

    np.random.seed(42)
    n = 891

    first_male   = ["James","John","Robert","Michael","William","David","Thomas",
                    "Charles","George","Henry","Arthur","Walter","Harold","Edward",
                    "Frank","Ernest","Frederick","Alfred","Albert","Herbert"]
    first_female = ["Mary","Anna","Emma","Elizabeth","Margaret","Rose","Florence",
                    "Edith","Alice","Ethel","Helen","Clara","Ida","Lillian","Grace",
                    "Bertha","Mabel","Ruth","Eva","Nellie"]
    last_names   = ["Smith","Johnson","Williams","Brown","Jones","Miller","Davis",
                    "Wilson","Moore","Taylor","Anderson","Thomas","Jackson","White",
                    "Harris","Martin","Thompson","Garcia","Martinez","Lee",
                    "Robinson","Clark","Rodriguez","Lewis","Walker","Hall",
                    "Allen","Young","King","Wright"]

    def gen_name(sex):
        if sex == "male":
            t = np.random.choice(["Mr.","Master.","Rev.","Dr."], p=[0.85,0.08,0.04,0.03])
            f = np.random.choice(first_male)
        else:
            t = np.random.choice(["Miss.","Mrs.","Ms.","Lady."], p=[0.45,0.50,0.03,0.02])
            f = np.random.choice(first_female)
        return f"{np.random.choice(last_names)}, {t} {f}"

    sex    = np.random.choice(["male","female"], n, p=[0.647, 0.353])
    pclass = np.random.choice([1,2,3], n, p=[0.242, 0.207, 0.551])

    age = []
    for i in range(n):
        if np.random.rand() < 0.20:
            age.append(np.nan)
        else:
            mu = {1:39, 2:30, 3:25}[pclass[i]]
            age.append(round(max(0.42, min(80, np.random.normal(mu, 13))), 1))

    sibsp = np.random.choice([0,1,2,3,4,5,8], n, p=[0.682,0.235,0.031,0.020,0.015,0.010,0.007])
    parch_p = [0.760,0.133,0.071,0.016,0.010,0.007,0.003]
    parch = np.random.choice([0,1,2,3,4,5,6], n, p=parch_p)

    fare = []
    for i in range(n):
        mu = {1:np.log(80), 2:np.log(20), 3:np.log(10)}[pclass[i]]
        fare.append(round(min(512, max(0, np.random.lognormal(mu, 0.7))), 4))

    embarked_raw = np.random.choice(["S","C","Q",""], n, p=[0.720,0.187,0.090,0.003])
    embarked = [e if e != "" else np.nan for e in embarked_raw]

    survived = []
    for i in range(n):
        base = 0.38
        if sex[i] == "female": base += 0.40
        if pclass[i] == 1:     base += 0.15
        elif pclass[i] == 3:   base -= 0.15
        survived.append(int(np.random.rand() < min(0.95, max(0.05, base))))

    def gen_cabin():
        if np.random.rand() < 0.77: return np.nan
        return f"{np.random.choice(['A','B','C','D','E','F','G'])}{np.random.randint(1,150)}"

    df_gen = pd.DataFrame({
        "PassengerId": range(1, n+1),
        "Survived":    survived,
        "Pclass":      pclass,
        "Name":        [gen_name(s) for s in sex],
        "Sex":         sex,
        "Age":         age,
        "SibSp":       sibsp,
        "Parch":       parch,
        "Ticket":      [f"{np.random.randint(10000,999999)}" for _ in range(n)],
        "Fare":        fare,
        "Cabin":       [gen_cabin() for _ in range(n)],
        "Embarked":    embarked,
    })

    CSV_PATH = os.path.join(DATASET_DIR, "train.csv")
    df_gen.to_csv(CSV_PATH, index=False)
    print(f"✅  Dataset auto-generated → {CSV_PATH}  ({n} rows, 12 cols)\n")
else:
    print(f"✅  Dataset found : {CSV_PATH}\n")

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL STYLE
# ══════════════════════════════════════════════════════════════════════════════
BG      = "#0d0d1a"
AX_BG   = "#12122a"
C1,C2,C3,C4,C5,C6 = "#7c6aff","#ff6b9d","#00d9c0","#ffd166","#06d6a0","#ef476f"
PALETTE = [C1,C2,C3,C4,C5,C6]

plt.rcParams.update({
    "figure.facecolor":"#0d0d1a","axes.facecolor":"#12122a",
    "axes.edgecolor":"#333355","axes.labelcolor":"#ccccee",
    "axes.titlesize":13,"axes.titleweight":"bold","axes.titlecolor":"#ffffff",
    "xtick.color":"#9999bb","ytick.color":"#9999bb","text.color":"#ddddff",
    "grid.color":"#1e1e3a","grid.linestyle":"--","grid.alpha":0.7,
    "legend.framealpha":0.2,"legend.labelcolor":"white","font.family":"DejaVu Sans",
})

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    print(f"   💾  Saved → {path}")
    plt.close(fig)

def spine_off(ax):
    ax.spines[["top","right"]].set_visible(False)

# ══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD
# ══════════════════════════════════════════════════════════════════════════════
print("═"*60)
print("  STEP 1 — LOAD DATA")
print("═"*60)
df_raw = pd.read_csv(CSV_PATH)
print(f"  Shape   : {df_raw.shape}")
print(f"  Columns : {list(df_raw.columns)}")
print(df_raw.head(3).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# 2.  DATA CLEANING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  STEP 2 — DATA CLEANING")
print("═"*60)

df = df_raw.copy()
miss_before = df.isnull().sum()
miss_pct    = (miss_before / len(df) * 100).round(2)
print("\n  Missing values BEFORE cleaning:")
print(pd.DataFrame({"Count": miss_before, "%": miss_pct})[miss_before > 0].to_string())

# Fill Age with grouped median
df["Age"] = df.groupby(["Pclass","Sex"])["Age"].transform(
    lambda x: x.fillna(x.median()))
df["Age"].fillna(df["Age"].median(), inplace=True)

# Embarked mode fill
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Drop Cabin (too many missing)
df.drop(columns=["Cabin"], inplace=True)

dupes = df.duplicated().sum()
df.drop_duplicates(inplace=True)
print(f"\n  Duplicates removed : {dupes}")

# Feature engineering
df["FamilySize"]    = df["SibSp"] + df["Parch"] + 1
df["IsAlone"]       = (df["FamilySize"] == 1).astype(int)
df["FarePerPerson"] = (df["Fare"] / df["FamilySize"]).round(4)
df["AgeBand"]       = pd.cut(df["Age"], bins=[0,12,18,35,60,100],
                              labels=["Child","Teen","Adult","Middle-Age","Senior"])
df["Title"] = df["Name"].str.extract(r",\s*([^.]+)\.")
df["Title"] = df["Title"].replace(
    ["Lady","Countess","Capt","Col","Don","Dr","Major","Rev","Sir","Jonkheer","Dona"],"Rare")
df["Title"] = df["Title"].replace({"Mlle":"Miss","Ms":"Miss","Mme":"Mrs"})

miss_after = df.isnull().sum()
print("\n  Missing values AFTER cleaning:")
print("  ✅  None!" if miss_after.sum()==0 else miss_after[miss_after>0].to_string())
print(f"\n  Final shape : {df.shape}")
print("  New features: FamilySize, IsAlone, FarePerPerson, AgeBand, Title")

# ══════════════════════════════════════════════════════════════════════════════
# 3.  STATS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  STEP 3 — DESCRIPTIVE STATISTICS")
print("═"*60)
num_cols = ["Survived","Pclass","Age","SibSp","Parch","Fare","FamilySize","IsAlone","FarePerPerson"]
print(df[num_cols].describe().round(2).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Missing Value Heatmap
# ══════════════════════════════════════════════════════════════════════════════
print("\n  📊  Chart 1 — Missing Value Analysis …")
cols_miss = miss_before[miss_before>0].index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(16,5))
fig.patch.set_facecolor(BG)
fig.suptitle("Missing Value Analysis — Before vs After Cleaning",
             fontsize=16, fontweight="bold", color="white", y=1.02)

for ax, data, title in zip(axes,
    [df_raw[cols_miss].isnull().astype(int),
     pd.DataFrame({c:[0]*len(df) for c in cols_miss})],
    ["BEFORE Cleaning","AFTER Cleaning"]):
    sns.heatmap(data.T, ax=ax, cmap="RdPu", cbar=False,
                yticklabels=cols_miss, xticklabels=False, linewidths=0)
    ax.set_title(title, color="white", fontsize=13, fontweight="bold")
    ax.set_xlabel("Passengers →", color="#9999bb")
    ax.tick_params(colors="white"); ax.set_facecolor(AX_BG)
plt.tight_layout()
save(fig, "01_missing_value_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Univariate Analysis
# ══════════════════════════════════════════════════════════════════════════════
print("  📊  Chart 2 — Univariate Analysis …")
fig = plt.figure(figsize=(20,12))
fig.patch.set_facecolor(BG)
fig.suptitle("Univariate Analysis — Key Variable Distributions",
             fontsize=17, fontweight="bold", color="white", y=1.01)
gs = gridspec.GridSpec(2,4, figure=fig, hspace=0.45, wspace=0.38)

# Age
ax = fig.add_subplot(gs[0,0]); ax.set_facecolor(AX_BG)
n_v,bins,patches = ax.hist(df["Age"],bins=25,color=C1,edgecolor="#ffffff15")
norm = plt.Normalize(n_v.min(),n_v.max())
for p,h in zip(patches,n_v): p.set_facecolor(plt.cm.cool(norm(h)))
ax.axvline(df["Age"].mean(),color=C2,lw=2,linestyle="--",label=f"Mean {df['Age'].mean():.1f}")
ax.axvline(df["Age"].median(),color=C3,lw=2,linestyle=":",label=f"Med {df['Age'].median():.1f}")
ax.legend(fontsize=8); ax.set_title("Age Distribution")
ax.set_xlabel("Age"); ax.set_ylabel("Count"); spine_off(ax); ax.grid(axis="y")

# Fare
ax = fig.add_subplot(gs[0,1]); ax.set_facecolor(AX_BG)
n_v,bins,patches = ax.hist(np.log1p(df["Fare"]),bins=25,color=C4,edgecolor="#ffffff15")
norm = plt.Normalize(n_v.min(),n_v.max())
for p,h in zip(patches,n_v): p.set_facecolor(plt.cm.YlOrRd(norm(h)))
ax.set_title("Fare Distribution (log scale)")
ax.set_xlabel("log(Fare+1)"); ax.set_ylabel("Count"); spine_off(ax); ax.grid(axis="y")

# Pclass
ax = fig.add_subplot(gs[0,2]); ax.set_facecolor(AX_BG)
pc = df["Pclass"].value_counts().sort_index()
bars = ax.bar([f"Class {i}" for i in pc.index],pc.values,color=PALETTE[:3],edgecolor="#ffffff15")
for b,v in zip(bars,pc.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+4,str(v),
            ha="center",color="white",fontweight="bold")
ax.set_title("Passenger Class"); spine_off(ax); ax.grid(axis="y")

# Survived pie
ax = fig.add_subplot(gs[0,3]); ax.set_facecolor(AX_BG)
sv = df["Survived"].value_counts()
ax.pie(sv.values,labels=["Not Survived","Survived"],colors=[C6,C5],
       autopct="%1.1f%%",startangle=90,
       wedgeprops={"edgecolor":"#ffffff22","linewidth":1.5},
       textprops={"color":"white","fontsize":10})
ax.set_title("Survival Rate")

# FamilySize
ax = fig.add_subplot(gs[1,0]); ax.set_facecolor(AX_BG)
fs = df["FamilySize"].value_counts().sort_index()
bars = ax.bar(fs.index,fs.values,color=C3,edgecolor="#ffffff15")
for b,v in zip(bars,fs.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+3,str(v),
            ha="center",color="white",fontsize=8)
ax.set_title("Family Size"); ax.set_xlabel("Family Size")
ax.set_ylabel("Count"); spine_off(ax); ax.grid(axis="y")

# AgeBand
ax = fig.add_subplot(gs[1,1]); ax.set_facecolor(AX_BG)
ab = df["AgeBand"].value_counts().reindex(["Child","Teen","Adult","Middle-Age","Senior"])
bars = ax.bar(ab.index,ab.values,color=PALETTE,edgecolor="#ffffff15")
for b,v in zip(bars,ab.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+3,str(v),
            ha="center",color="white",fontsize=8)
ax.set_title("Age Band Distribution"); spine_off(ax); ax.grid(axis="y")
plt.setp(ax.get_xticklabels(),rotation=20)

# Title
ax = fig.add_subplot(gs[1,2]); ax.set_facecolor(AX_BG)
tc = df["Title"].value_counts()
bars = ax.barh(tc.index,tc.values,color=PALETTE[:len(tc)],edgecolor="#ffffff15")
for b,v in zip(bars,tc.values):
    ax.text(v+2,b.get_y()+b.get_height()/2,str(v),va="center",color="white",fontsize=9)
ax.set_title("Title Distribution"); spine_off(ax); ax.grid(axis="x")

# Embarked
ax = fig.add_subplot(gs[1,3]); ax.set_facecolor(AX_BG)
em = df["Embarked"].value_counts()
bars = ax.bar(em.index,em.values,color=[C1,C2,C3],edgecolor="#ffffff15")
for b,v in zip(bars,em.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+3,str(v),
            ha="center",color="white",fontweight="bold")
ax.set_title("Embarkation Port"); spine_off(ax); ax.grid(axis="y")

save(fig, "02_univariate_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Bivariate Analysis
# ══════════════════════════════════════════════════════════════════════════════
print("  📊  Chart 3 — Bivariate Analysis …")
fig, axes = plt.subplots(2,3,figsize=(20,11))
fig.patch.set_facecolor(BG)
fig.suptitle("Bivariate Analysis — Survival vs Key Features",
             fontsize=17, fontweight="bold", color="white", y=1.01)

def surv_bar(ax, col, title):
    ax.set_facecolor(AX_BG)
    data = df.groupby(col)["Survived"].value_counts(normalize=True).unstack()*100
    data.plot(kind="bar",ax=ax,color=[C6,C5],edgecolor="#ffffff15",width=0.7)
    ax.set_title(title); ax.set_xlabel(col); ax.set_ylabel("Percentage (%)")
    ax.legend(["Not Survived","Survived"],fontsize=8,framealpha=0.2)
    ax.tick_params(axis="x",rotation=0); spine_off(ax); ax.grid(axis="y")
    for container in ax.containers:
        ax.bar_label(container,fmt="%.1f%%",label_type="center",
                     color="white",fontsize=7.5)

surv_bar(axes[0,0],"Sex","Survival Rate by Gender")
surv_bar(axes[0,1],"Pclass","Survival Rate by Class")
surv_bar(axes[0,2],"Embarked","Survival Rate by Embarked")

# Age box
ax = axes[1,0]; ax.set_facecolor(AX_BG)
for i,(surv,color) in enumerate([(0,C6),(1,C5)]):
    ax.boxplot(df[df["Survived"]==surv]["Age"],positions=[i],widths=0.5,patch_artist=True,
               boxprops=dict(facecolor=color,alpha=0.7),
               medianprops=dict(color="white",linewidth=2),
               whiskerprops=dict(color="#aaaacc"),capprops=dict(color="#aaaacc"),
               flierprops=dict(marker="o",color=color,alpha=0.4,markersize=3))
ax.set_xticks([0,1]); ax.set_xticklabels(["Not Survived","Survived"])
ax.set_title("Age by Survival"); ax.set_ylabel("Age"); spine_off(ax); ax.grid(axis="y")

# Fare violin
ax = axes[1,1]; ax.set_facecolor(AX_BG)
parts = ax.violinplot([df[df["Survived"]==0]["Fare"].clip(0,300),
                        df[df["Survived"]==1]["Fare"].clip(0,300)],
                       positions=[0,1],showmedians=True)
for pc2,color in zip(parts["bodies"],[C6,C5]):
    pc2.set_facecolor(color); pc2.set_alpha(0.7)
parts["cmedians"].set_color("white")
ax.set_xticks([0,1]); ax.set_xticklabels(["Not Survived","Survived"])
ax.set_title("Fare by Survival (capped £300)")
ax.set_ylabel("Fare (£)"); spine_off(ax); ax.grid(axis="y")

# FamilySize survival
ax = axes[1,2]; ax.set_facecolor(AX_BG)
fs_surv = df.groupby("FamilySize")["Survived"].mean()*100
bars = ax.bar(fs_surv.index,fs_surv.values,
              color=[C5 if v>=50 else C6 for v in fs_surv.values],edgecolor="#ffffff15")
for b,v in zip(bars,fs_surv.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,
            f"{v:.0f}%",ha="center",va="bottom",color="white",fontsize=9)
ax.axhline(50,color=C4,linestyle="--",lw=1.5,label="50% line")
ax.set_title("Survival Rate by Family Size")
ax.set_xlabel("Family Size"); ax.set_ylabel("Survival %")
ax.legend(fontsize=8); spine_off(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save(fig,"03_bivariate_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Correlation Heatmap
# ══════════════════════════════════════════════════════════════════════════════
print("  📊  Chart 4 — Correlation Heatmap …")
fig, ax = plt.subplots(figsize=(12,9))
fig.patch.set_facecolor(BG); ax.set_facecolor(AX_BG)
fig.suptitle("Correlation Heatmap — Numerical Features",
             fontsize=16, fontweight="bold", color="white")
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr,dtype=bool))
sns.heatmap(corr,mask=mask,ax=ax,cmap="coolwarm",center=0,annot=True,fmt=".2f",
            linewidths=0.5,linecolor="#0d0d1a",annot_kws={"size":10,"color":"white"},
            cbar_kws={"shrink":0.8})
ax.set_xticklabels(ax.get_xticklabels(),color="white",rotation=35,ha="right")
ax.set_yticklabels(ax.get_yticklabels(),color="white",rotation=0)
ax.tick_params(colors="white")
plt.tight_layout()
save(fig,"04_correlation_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Multivariate Analysis
# ══════════════════════════════════════════════════════════════════════════════
print("  📊  Chart 5 — Multivariate Analysis …")
fig, axes = plt.subplots(1,3,figsize=(21,7))
fig.patch.set_facecolor(BG)
fig.suptitle("Multivariate Analysis — Combined Feature Interactions",
             fontsize=16, fontweight="bold", color="white", y=1.02)

# Pclass x Sex heatmap
ax = axes[0]; ax.set_facecolor(AX_BG)
pivot = df.pivot_table("Survived","Pclass","Sex",aggfunc="mean")*100
sns.heatmap(pivot,ax=ax,cmap="RdYlGn",annot=True,fmt=".1f",
            linewidths=1,linecolor=BG,
            annot_kws={"size":13,"weight":"bold","color":"black"},
            cbar_kws={"label":"Survival %"})
ax.set_title("Survival % — Pclass × Gender")
ax.tick_params(colors="white")

# Age vs Fare scatter
ax = axes[1]; ax.set_facecolor(AX_BG)
for surv,color,label in [(0,C6,"Not Survived"),(1,C5,"Survived")]:
    sub = df[df["Survived"]==surv]
    ax.scatter(sub["Age"],sub["Fare"].clip(0,300),alpha=0.45,s=18,color=color,label=label)
ax.set_title("Age vs Fare (by Survival)")
ax.set_xlabel("Age"); ax.set_ylabel("Fare (£, capped 300)")
ax.legend(fontsize=9); spine_off(ax); ax.grid(alpha=0.3)

# AgeBand x Pclass
ax = axes[2]; ax.set_facecolor(AX_BG)
ab_pc = df.groupby(["AgeBand","Pclass"])["Survived"].mean().unstack()*100
ab_pc.plot(kind="bar",ax=ax,color=PALETTE[:3],edgecolor="#ffffff15",width=0.75)
ax.set_title("Survival % by Age Band & Class")
ax.set_xlabel("Age Band"); ax.set_ylabel("Survival Rate (%)")
ax.legend(title="Pclass",labels=["1st","2nd","3rd"],fontsize=8)
ax.tick_params(axis="x",rotation=20); spine_off(ax); ax.grid(axis="y")

plt.tight_layout(pad=3)
save(fig,"05_multivariate_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — Outlier Detection
# ══════════════════════════════════════════════════════════════════════════════
print("  📊  Chart 6 — Outlier Detection …")
fig, axes = plt.subplots(1,3,figsize=(18,6))
fig.patch.set_facecolor(BG)
fig.suptitle("Outlier Detection — Numerical Features (Box Plots)",
             fontsize=16, fontweight="bold", color="white", y=1.02)
for ax,col,color in zip(axes,["Age","Fare","FamilySize"],[C1,C4,C3]):
    ax.set_facecolor(AX_BG)
    ax.boxplot(df[col].dropna(),patch_artist=True,
               boxprops=dict(facecolor=color,alpha=0.6),
               medianprops=dict(color="white",linewidth=2.5),
               whiskerprops=dict(color="#aaaacc",linewidth=1.5),
               capprops=dict(color="#aaaacc",linewidth=1.5),
               flierprops=dict(marker="o",color=color,alpha=0.5,markersize=4))
    Q1,Q3 = df[col].quantile(0.25),df[col].quantile(0.75)
    IQR   = Q3-Q1
    n_out = ((df[col]<Q1-1.5*IQR)|(df[col]>Q3+1.5*IQR)).sum()
    ax.set_title(f"{col}\n(Outliers detected: {n_out})")
    ax.set_ylabel(col); spine_off(ax); ax.grid(axis="y")
plt.tight_layout(pad=3)
save(fig,"06_outlier_detection.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 7 — EDA Summary Dashboard
# ══════════════════════════════════════════════════════════════════════════════
print("  📊  Chart 7 — EDA Summary Dashboard …")
fig = plt.figure(figsize=(22,13))
fig.patch.set_facecolor(BG)
fig.suptitle("EDA Summary Dashboard — Titanic  |  Prodigy InfoTech Task-02",
             fontsize=18, fontweight="bold", color="white", y=1.01)
gs = gridspec.GridSpec(2,4,figure=fig,hspace=0.5,wspace=0.38)

# Title survival
ax = fig.add_subplot(gs[0,0]); ax.set_facecolor(AX_BG)
ts = df.groupby("Title")["Survived"].mean()*100
ts = ts.sort_values()
ax.barh(ts.index,ts.values,color=[C5 if v>=50 else C6 for v in ts.values],edgecolor="#ffffff15")
ax.axvline(50,color=C4,linestyle="--",lw=1.2)
ax.set_title("Survival % by Title"); ax.set_xlabel("%")
spine_off(ax); ax.grid(axis="x")
for i,v in enumerate(ts.values):
    ax.text(v+0.5,i,f"{v:.0f}%",va="center",color="white",fontsize=8)

# IsAlone
ax = fig.add_subplot(gs[0,1]); ax.set_facecolor(AX_BG)
ia = df.groupby("IsAlone")["Survived"].mean()*100
bars = ax.bar(["With Family","Alone"],ia.values,color=[C5,C6],edgecolor="#ffffff15",width=0.5)
for b,v in zip(bars,ia.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,
            f"{v:.1f}%",ha="center",color="white",fontweight="bold")
ax.set_title("Survival % — Alone vs Family")
ax.set_ylabel("Survival (%)"); spine_off(ax); ax.grid(axis="y")
ax.set_ylim(0,max(ia.values)*1.2)

# Age KDE
ax = fig.add_subplot(gs[0,2]); ax.set_facecolor(AX_BG)
for surv,color,label in [(0,C6,"Not Survived"),(1,C5,"Survived")]:
    data = df[df["Survived"]==surv]["Age"]
    data.plot.kde(ax=ax,color=color,lw=2,label=label)
    x_range = np.linspace(data.min(),data.max(),200)
    ax.fill_between(x_range,stats.gaussian_kde(data)(x_range),alpha=0.15,color=color)
ax.set_title("Age KDE — Survived vs Not"); ax.set_xlabel("Age")
ax.legend(fontsize=8); spine_off(ax); ax.grid(axis="y"); ax.set_xlim(0,80)

# Parch survival
ax = fig.add_subplot(gs[0,3]); ax.set_facecolor(AX_BG)
par = df.groupby("Parch")["Survived"].mean()*100
bars = ax.bar(par.index,par.values,
              color=[C5 if v>=50 else C6 for v in par.values],edgecolor="#ffffff15")
for b,v in zip(bars,par.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,
            f"{v:.0f}%",ha="center",color="white",fontsize=8)
ax.set_title("Survival % by #Parents/Children")
ax.set_xlabel("Parch"); ax.set_ylabel("Survival %"); spine_off(ax); ax.grid(axis="y")

# Fare box by Pclass
ax = fig.add_subplot(gs[1,0:2]); ax.set_facecolor(AX_BG)
bp = ax.boxplot([df[df["Pclass"]==c]["Fare"].clip(0,300).values for c in [1,2,3]],
                patch_artist=True,labels=["1st Class","2nd Class","3rd Class"],
                medianprops=dict(color="white",linewidth=2.5))
for patch,color in zip(bp["boxes"],[C1,C3,C2]):
    patch.set_facecolor(color); patch.set_alpha(0.65)
ax.set_title("Fare by Passenger Class (capped £300)")
ax.set_ylabel("Fare (£)"); spine_off(ax); ax.grid(axis="y")

# Correlation bar
ax = fig.add_subplot(gs[1,2:]); ax.set_facecolor(AX_BG)
corr_surv = df[num_cols].corr()["Survived"].drop("Survived").sort_values()
bars = ax.barh(corr_surv.index,corr_surv.values,
               color=[C5 if v>0 else C6 for v in corr_surv.values],edgecolor="#ffffff15")
ax.axvline(0,color="#aaaacc",lw=1)
ax.set_title("Feature Correlation with Survival")
ax.set_xlabel("Pearson Correlation"); spine_off(ax); ax.grid(axis="x")
for b,v in zip(bars,corr_surv.values):
    ax.text(v+(0.005 if v>=0 else -0.005),b.get_y()+b.get_height()/2,
            f"{v:.3f}",va="center",ha="left" if v>=0 else "right",color="white",fontsize=8)

plt.tight_layout(pad=3)
save(fig,"07_eda_summary_dashboard.png")

# ══════════════════════════════════════════════════════════════════════════════
# 4.  KEY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  STEP 4 — KEY INSIGHTS")
print("═"*60)
print(f"""
  🔍 Overall Survival Rate       : {df['Survived'].mean()*100:.1f}%
  🔍 Female Survival Rate        : {df[df['Sex']=='female']['Survived'].mean()*100:.1f}%
  🔍 Male Survival Rate          : {df[df['Sex']=='male']['Survived'].mean()*100:.1f}%
  🔍 1st Class Survival Rate     : {df[df['Pclass']==1]['Survived'].mean()*100:.1f}%
  🔍 3rd Class Survival Rate     : {df[df['Pclass']==3]['Survived'].mean()*100:.1f}%
  🔍 Travelling Alone Survival   : {df[df['IsAlone']==1]['Survived'].mean()*100:.1f}%
  🔍 Travelling w/ Family Surv   : {df[df['IsAlone']==0]['Survived'].mean()*100:.1f}%
  🔍 Median Age                  : {df['Age'].median():.1f} yrs
  🔍 Median Fare                 : £{df['Fare'].median():.2f}
  🔍 Most Common Embarkation     : {df['Embarked'].mode()[0]}
""")
print("  📁  All charts saved to:", OUTPUT_DIR)
print("\n  ✅  Task 02 — EDA Complete!\n")
