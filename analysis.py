from pathlib import Path
import pandas as pd
BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(BASE / "data/sample.csv")
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
X = df.drop(columns='placed'); y = df.placed
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
model = make_pipeline(StandardScaler(),LogisticRegression()).fit(Xtr,ytr)
print(classification_report(yte,model.predict(Xte)))
ConfusionMatrixDisplay.from_estimator(model,Xte,yte)
plt.tight_layout(); plt.savefig(OUT/'confusion_matrix.png'); plt.close()
