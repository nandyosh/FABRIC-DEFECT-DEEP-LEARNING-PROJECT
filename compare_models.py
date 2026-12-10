"""Compare saved results only when they share the current dataset split."""
import json, hashlib, csv
from pathlib import Path
from load_data import MANIFEST, ARCHIVE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"/"classification"
MODELS={"mlp":"MLP Classifier","cnn":"Custom CNN","resnet50":"ResNet50","efficientnet":"EfficientNetB0","convnext":"ConvNeXt-Tiny"}
METRICS=("accuracy","precision","recall","macro_f1")
def collect():
    current=hashlib.sha256(MANIFEST.read_bytes()).hexdigest() if MANIFEST.exists() and ARCHIVE.exists() else None
    rows=[]; status=[]
    for key,name in MODELS.items():
        path=OUT/f"{key}_results.json"
        state="Not trained"
        if path.exists():
            try:
                data=json.loads(path.read_text())
                if current is None or data.get("split_id")!=current: state="Different or unavailable split"
                else:
                    values={m:float(data[m]) for m in METRICS}
                    if not all(0<=x<=100 for x in values.values()): raise ValueError("Invalid metric")
                    rows.append(dict(model=name,**values));state="Ready"
            except (ValueError,KeyError,TypeError,OSError):state="Invalid result file"
        status.append(dict(model=name,status=state))
    return rows,status

def compare():
    rows,status=collect()
    for row in status: print(row["model"],row["status"])
    if not rows: print("No comparable results. Train models first.");return rows
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"model_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["model",*METRICS]);writer.writeheader();writer.writerows(rows)
    for row in rows: print(row)
    fig,ax=plt.subplots(figsize=(11,5)); x=list(range(len(rows)))
    for i,m in enumerate(METRICS): ax.bar([j+(i-1.5)*.2 for j in x],[r[m] for r in rows],.2,label=m)
    ax.set_xticks(x,[r["model"] for r in rows],rotation=15);ax.set_ylim(0,100);ax.set_ylabel("Percent");ax.legend();fig.tight_layout();fig.savefig(OUT/"model_comparison.png",dpi=140);plt.close(fig)
    print("Saved comparison CSV and plot to",OUT)
    return rows
if __name__=="__main__":compare()
