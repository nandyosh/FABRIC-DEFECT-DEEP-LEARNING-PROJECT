import argparse, copy, json, hashlib
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_score, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_data import ARCHIVE, load_data
from model import build_model, MODELS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"/"classification"
SEED=42

def prepare():
    from load_data import prepare as make_split, MANIFEST
    m=json.loads(MANIFEST.read_text()) if MANIFEST.exists() else make_split()
    if not ARCHIVE.exists(): raise ValueError("Upload the dataset first")
    classes=m["classes"]; records=[]; groups=[]
    for key in ("train","validation","test"):
        start=len(records); records.extend(m[key]);groups.append(np.arange(start,len(records)))
    if len({r["digest"] for r in records})!=len(records): raise ValueError("Duplicate images across split")
    y=np.array([classes.index(r["group"]) for r in records])
    return records,y,classes,groups

class Images(Dataset):
    def __init__(self,records,y,ids,kind):
        self.records=records;self.y=y;self.ids=ids
        self.transfer=kind not in ("mlp","cnn")
        self.archive=None
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        j=self.ids[i]
        if self.archive is None: self.archive=ZipFile(ARCHIVE)
        with Image.open(BytesIO(self.archive.read(self.records[j]["path"]))) as im:
            size=224 if self.transfer else 64
            x=torch.from_numpy(np.array(im.convert("RGB").resize((size,size)),dtype=np.float32)).permute(2,0,1)/255
        if self.transfer:
            x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return x,int(self.y[j])

def train(kind,epochs=10,batch=16,pretrained=True,lr=.001):
    if kind not in MODELS or not 1<=epochs<=100 or not 1<=batch<=64 or not 0<lr<=.1: raise ValueError("Invalid training settings")
    torch.manual_seed(SEED)
    records,y,classes,groups=prepare()
    loaders=[DataLoader(Images(records,y,g,kind),batch_size=batch,shuffle=i==0,num_workers=0,
                        generator=torch.Generator().manual_seed(SEED)) for i,g in enumerate(groups)]
    print("Classes:",classes,"Split sizes:",[len(g) for g in groups],flush=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_model(kind,len(classes),pretrained).to(device)
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr)
    criterion=nn.CrossEntropyLoss()
    def step(dl,training=False):
        model.train(training)
        if training and pretrained and kind not in ("mlp","cnn"):
            # Keep frozen feature extractor in eval mode, including batchnorm.
            model.eval()
            (model.fc if kind=="resnet50" else model.classifier).train()
        total=0.;actual=[];pred=[]
        with torch.set_grad_enabled(training):
            for x,y in dl:
                x,y=x.to(device),y.to(device)
                if training:opt.zero_grad()
                o=model(x);loss=criterion(o,y)
                if training:loss.backward();opt.step()
                total+=loss.item()*len(y);actual.extend(y.cpu().tolist());pred.extend(o.argmax(1).cpu().tolist())
        return total/len(actual),100*float(np.mean(np.array(actual)==pred)),actual,pred
    h={k:[] for k in ("train_loss","val_loss","train_accuracy","val_accuracy")}
    best=float("inf")
    for ep in range(epochs):
        l,a,_,_=step(loaders[0],True);vl,va,_,_=step(loaders[1])
        for k,val in zip(h,(l,vl,a,va)):h[k].append(val)
        if vl<best:best=vl;weights=copy.deepcopy(model.state_dict());best_epoch=ep+1
        print(f"Epoch {ep+1}/{epochs} | loss {l:.4f} | accuracy {a:.2f}% | val loss {vl:.4f} | val accuracy {va:.2f}%",flush=True)
    model.load_state_dict(weights)
    loss,acc,truth,pred=step(loaders[2])
    OUT.mkdir(parents=True,exist_ok=True)
    for metric in ("loss","accuracy"):
        fig,ax=plt.subplots(figsize=(8,4))
        for s in ("train","val"):ax.plot(range(1,epochs+1),h[f"{s}_{metric}"],marker="o",label=s,color="#245ca6" if s=="train" else "#8eb8e1")
        ax.set(title=f"{MODELS[kind]} • {metric}",xlabel="Epoch",ylabel=metric);ax.legend();fig.tight_layout()
        fig.savefig(OUT/f"{kind}_{metric}.png",dpi=140);plt.close(fig)
    cm=confusion_matrix(truth,pred,labels=range(len(classes)))
    fig,ax=plt.subplots(figsize=(9,7))
    ConfusionMatrixDisplay(cm,display_labels=classes).plot(ax=ax,xticks_rotation=45,values_format="d",cmap="Blues")
    fig.tight_layout();fig.savefig(OUT/f"{kind}_confusion_matrix.png",dpi=140);plt.close(fig)
    report=classification_report(truth,pred,labels=range(len(classes)),target_names=classes,zero_division=0)
    details=classification_report(truth,pred,labels=range(len(classes)),target_names=classes,zero_division=0,output_dict=True)
    fig,ax=plt.subplots(figsize=(9,4))
    x=np.arange(len(classes))
    for j,k in enumerate(("precision","recall","f1-score")): ax.bar(x+(j-1)*.25,[details[c][k]*100 for c in classes],.25,label=k)
    ax.set_xticks(x,classes,rotation=25);ax.set_ylim(0,100);ax.legend();fig.tight_layout();fig.savefig(OUT/f"{kind}_class_performance.png",dpi=140);plt.close(fig)
    samples=[]
    folder=OUT/f"{kind}_predictions";folder.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        for i,j in enumerate(groups[2][:15]):
            with Image.open(BytesIO(z.read(records[j]["path"]))) as im:
                im=im.convert("RGB");im.thumbnail((320,320));im.save(folder/f"{i}.jpg")
            samples.append(dict(filename=f"charts/{kind}_predictions/{i}.jpg",actual=classes[truth[i]],predicted=classes[pred[i]]))
    from load_data import MANIFEST
    result={"accuracy":acc,"precision":100*precision_score(truth,pred,labels=range(len(classes)),average="macro",zero_division=0),"recall":100*recall_score(truth,pred,labels=range(len(classes)),average="macro",zero_division=0),"best_epoch":best_epoch,"epochs":epochs,"batch_size":batch,"learning_rate":lr,"device":str(device),"parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"classification_report":details,"predictions":samples,"split_id":hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),"macro_f1":100*f1_score(truth,pred,labels=range(len(classes)),average="macro",zero_division=0),
            "test_images":len(truth),"loss":loss,"report":report,"history":h,"classes":classes,
            "split_sizes":[len(g) for g in groups],"pretrained":pretrained and kind not in ("mlp","cnn")}
    (OUT/f"{kind}_results.json").write_text(json.dumps(result,indent=2))
    (ROOT/"models").mkdir(exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"classes":classes,"kind":kind},ROOT/"models"/f"{kind}.pth")
    print(report,flush=True);print("Test accuracy:",acc,flush=True)
    print("Macro precision:",result["precision"],"Macro recall:",result["recall"],"Macro F1:",result["macro_f1"],flush=True)
    for loader in loaders:
        if loader.dataset.archive: loader.dataset.archive.close()
    return result

def cli(kind=None):
    p=argparse.ArgumentParser()
    if kind is None:p.add_argument("kind",choices=MODELS)
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--batch",type=int,default=16)
    p.add_argument("--scratch",action="store_true");p.add_argument("--lr",type=float,default=.001)
    a=p.parse_args()
    if a.epochs<1 or a.batch<1:p.error("positive epochs and batch required")
    train(kind or a.kind,a.epochs,a.batch,not a.scratch,a.lr)

if __name__=="__main__":cli()
