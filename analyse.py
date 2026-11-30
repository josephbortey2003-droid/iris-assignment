"""Trains the models for both assignments. Saves every number to results.json, the figures, and the weights for the web apps."""
import json, os, shutil, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, classification_report)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, RepeatedStratifiedKFold, permutation_test_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

os.chdir(os.path.dirname(os.path.abspath(__file__)))
for k in ('heart', 'iris'):
    os.makedirs(f'{k}/fig', exist_ok=True); os.makedirs(f'{k}/site', exist_ok=True)
C = '../ai-es-course/'
shutil.copy(C + 'data/hospital_synthetic_dataset.xlsx', 'heart/'); shutil.copy(C + 'notebooks/03_heart_disease_classification.ipynb', 'heart/'); shutil.copy(C + 'notebooks/04_iris_multiclass_classification.ipynb', 'iris/')
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11}); CV = StratifiedKFold(5, shuffle=True, random_state=42)
def save(n): plt.tight_layout(); plt.savefig(n, dpi=190, bbox_inches='tight'); plt.close('all')
R = {}

# ---------- Assignment 2: heart disease ----------
df = pd.read_excel('heart/hospital_synthetic_dataset.xlsx')
num = ['age', 'blood_pressure', 'cholesterol', 'bmi', 'physical_activity', 'stress_level']; cat = ['sex', 'smoker', 'diabetes', 'family_history']
d = df.copy()
for c in cat[1:]: d[c] = d[c].map({'Yes': 1, 'No': 0})
d['sex'] = d['sex'].map({'Male': 1, 'Female': 0}); X = d.drop(columns='heart_disease'); y = d.heart_disease
a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
M = {'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42),
     'Gradient Boosting': GradientBoostingClassifier(random_state=42), 'SVM (RBF)': make_pipeline(StandardScaler(), SVC()), 'Baseline (always disease)': DummyClassifier(strategy='most_frequent')}
h = dict(shape=list(df.shape), missing=int(df.isna().sum().sum()), dup=int(df.duplicated().sum()), y=[int((y == 0).sum()), int((y == 1).sum())],
         desc=df[num].describe().T.round(2).to_dict('index'), models={}, rate={c: df.groupby(c).heart_disease.mean().mul(100).round(1).to_dict() for c in cat}); roc = {}
for n, m in M.items():
    m.fit(a, ya); p = m.predict(b); s = m.predict_proba(b)[:, 1] if hasattr(m, 'predict_proba') else m.decision_function(b); roc[n] = s
    cva = cross_val_score(m, X, y, cv=CV); cvu = cross_val_score(m, X, y, cv=CV, scoring='roc_auc')
    h['models'][n] = dict(acc=accuracy_score(yb, p), prec=precision_score(yb, p), rec=recall_score(yb, p), f1=f1_score(yb, p), auc=roc_auc_score(yb, s),
                          cv=cva.mean(), cvsd=cva.std(), cvauc=cvu.mean(), cvaucsd=cvu.std(), cm=confusion_matrix(yb, p).tolist())
lr = M['Logistic Regression']; s = lr.predict_proba(b)[:, 1]; h['thr'] = []
for t in (.3, .4, .5, .6, .7):
    tn, fp, fn, tp = confusion_matrix(yb, s >= t).ravel(); h['thr'].append([t, int(tp), int(fn), int(fp), int(tn), tp / (tp + fn), fp / (fp + tn)])
h['tests'] = [[c, 't-test', float(stats.ttest_ind(df[c][y == 1], df[c][y == 0], equal_var=False).pvalue)] for c in num] + [[c, 'chi-square', float(stats.chi2_contingency(pd.crosstab(df[c], y))[1])] for c in cat]
sc, ps, pv = permutation_test_score(lr, X, y, scoring='roc_auc', cv=CV, n_permutations=100, random_state=42)
h['perm'] = [sc, ps.mean(), ps.std(), pv]; cr = X.corrwith(y); h['maxr'] = [cr.abs().idxmax(), float(cr[cr.abs().idxmax()])]
h['imp'] = dict(zip(X.columns, M['Random Forest'].feature_importances_.round(3).tolist()))
json.dump(dict(cols=list(X.columns), mean=lr[0].mean_.tolist(), sd=lr[0].scale_.tolist(), w=lr[1].coef_[0].tolist(), b=float(lr[1].intercept_[0]), lo=X.min().tolist(), hi=X.max().tolist(), med=X.median().tolist(),
               check=[[X.iloc[i].tolist(), float(lr.predict_proba(X.iloc[[i]])[0, 1])] for i in (0, 7, 99, 250, 499)]), open('heart/site/model.json', 'w'))
R['heart'] = h
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); ax[0].bar(['No heart disease', 'Heart disease'], h['y'], color=['#4c8bb5', '#c8553d']); ax[0].set_title('Patients in each class')
k = [f'{c}: {v}' for c in cat for v in h['rate'][c]]; v = [h['rate'][c][q] for c in cat for q in h['rate'][c]]
ax[1].barh(k, v, color='#7aa874'); ax[1].axvline(53.2, ls='--', c='k'); ax[1].set_title('% with heart disease in each group'); ax[1].invert_yaxis(); save('heart/fig/f1.png')
fig, axs = plt.subplots(2, 3, figsize=(11, 5.6))
for ax, c in zip(axs.ravel(), num): sns.boxplot(x='heart_disease', y=c, data=df, ax=ax, color='#9cc5dd')
save('heart/fig/f2.png'); plt.figure(figsize=(8.4, 6)); sns.heatmap(d.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0); save('heart/fig/f3.png')
fig, axs = plt.subplots(2, 2, figsize=(8, 6.6))
for ax, n in zip(axs.ravel(), list(M)[:4]): ConfusionMatrixDisplay(np.array(h['models'][n]['cm'])).plot(ax=ax, colorbar=False); ax.set_title(n)
save('heart/fig/f4.png'); plt.figure(figsize=(6.4, 4.6))
for n in list(M)[:4]: f, t, _ = roc_curve(yb, roc[n]); plt.plot(f, t, label=f"{n} ({h['models'][n]['auc']:.3f})")
plt.plot([0, 1], [0, 1], 'k--', label='Guessing (0.500)'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(); save('heart/fig/f5.png')
plt.figure(figsize=(6.6, 3.4)); plt.hist(ps, 18, color='#b9c6d3'); plt.axvline(sc, c='#c8553d', lw=2, label=f'Real answers: {sc:.3f}'); plt.xlabel('5-fold AUC with shuffled answers (100 runs)'); plt.legend(); save('heart/fig/f6.png')

# ---------- Assignment 1: iris ----------
I = load_iris(as_frame=True); X, y = I.data.copy(), I.target; nm = list(map(str, I.target_names)); X.columns = ['sepal length', 'sepal width', 'petal length', 'petal width']
a, b, ya, yb = train_test_split(X, y, test_size=.3, stratify=y, random_state=42)
M = {'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 'KNN (k = 5)': make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
     'Decision Tree (depth 3)': DecisionTreeClassifier(max_depth=3, random_state=42), 'SVM (RBF)': make_pipeline(StandardScaler(), SVC())}
g = dict(missing=int(X.isna().sum().sum()), dup=int(X.duplicated().sum()), means=X.groupby(y).mean().round(3).values.tolist(), sds=X.groupby(y).std().round(3).values.tolist(), corr=X.corr().round(3).values.tolist(), models={}); P = {}
for n, m in M.items():
    m.fit(a, ya); p = m.predict(b); P[n] = p; cv = cross_val_score(m, X, y, cv=CV); rep = classification_report(yb, p, output_dict=True)
    au = roc_auc_score(yb, m.predict_proba(b), multi_class='ovr') if hasattr(m, 'predict_proba') else None
    g['models'][n] = dict(acc=accuracy_score(yb, p), prec=precision_score(yb, p, average='macro'), rec=recall_score(yb, p, average='macro'), f1=f1_score(yb, p, average='macro'), auc=au, cv=cv.mean(), cvsd=cv.std(),
                          cm=confusion_matrix(yb, p).tolist(), per=[[rep[str(i)][k] for k in ('precision', 'recall', 'f1-score')] for i in range(3)])
g['wrong'] = [(list(map(float, b.iloc[i])), nm[yb.iloc[i]], nm[P['Logistic Regression'][i]]) for i in range(len(b)) if yb.iloc[i] != P['Logistic Regression'][i]]
g['rules'] = export_text(M['Decision Tree (depth 3)'], feature_names=list(X))
lr = M['Logistic Regression']
g['samples'] = [[r, lr.predict_proba(pd.DataFrame([r], columns=X.columns))[0].tolist()] for r in ([5.0, 3.4, 1.5, .2], [5.9, 2.8, 4.3, 1.3], [6.6, 3.0, 5.6, 2.0], [6.0, 2.8, 4.9, 1.7])]
json.dump(dict(cols=list(X), names=nm, mean=lr[0].mean_.tolist(), sd=lr[0].scale_.tolist(), w=lr[1].coef_.tolist(), b=lr[1].intercept_.tolist(), lo=X.min().tolist(), hi=X.max().tolist(), check=g['samples']), open('iris/site/model.json', 'w'))
fig, axs = plt.subplots(2, 2, figsize=(8, 6.8))
for ax, n in zip(axs.ravel(), M): ConfusionMatrixDisplay(np.array(g['models'][n]['cm']), display_labels=nm).plot(ax=ax, colorbar=False); ax.set_title(n)
save('iris/fig/f4.png')
plt.figure(figsize=(11, 5)); plot_tree(M['Decision Tree (depth 3)'], feature_names=list(X), class_names=nm, filled=True); save('iris/fig/f6.png')
acc = {n: [] for n in M}
for sd in range(50):
    u, v, yu, yv = train_test_split(X, y, test_size=.3, stratify=y, random_state=sd)
    for n, m in M.items(): acc[n].append(float(m.fit(u, yu).score(v, yv)))
g['splits'] = {n: [min(q), float(np.mean(q)), max(q)] for n, q in acc.items()}
RS = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42); two = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
g['abl'] = {k: float(cross_val_score(two, X[c], y, cv=RS).mean()) for k, c in {'Petals only': ['petal length', 'petal width'], 'Sepals only': ['sepal length', 'sepal width'], 'All four': list(X)}.items()}
R['iris'] = g
D = X.copy(); D['species'] = y.map(dict(enumerate(nm))); pal = ['#3a7ca5', '#e09f3e', '#7b2d8b']
fig, axs = plt.subplots(2, 2, figsize=(9, 6))
for ax, c in zip(axs.ravel(), X): sns.boxplot(x='species', y=c, hue='species', data=D, ax=ax, palette=pal, legend=False); ax.set_xlabel('')
save('iris/fig/f1.png'); fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); sns.scatterplot(x='petal length', y='petal width', hue='species', style='species', s=45, data=D, ax=axs[0], palette=pal); sns.scatterplot(x='sepal length', y='sepal width', hue='species', style='species', s=45, data=D, ax=axs[1], palette=pal); save('iris/fig/f2.png')
plt.figure(figsize=(5.6, 4.2)); sns.heatmap(X.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0); save('iris/fig/f3.png')
plt.figure(figsize=(8, 3.6)); plt.boxplot(list(acc.values()), tick_labels=list(acc)); plt.ylabel('Test accuracy over 50 splits'); save('iris/fig/f5.png')
json.dump(R, open('results.json', 'w'), indent=1, default=float); print('done')
