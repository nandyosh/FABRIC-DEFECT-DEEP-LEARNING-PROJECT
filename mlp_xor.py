from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

def run():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x=torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
    y=torch.tensor([[0.],[1.],[1.],[0.]])
    m=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,4),nn.Tanh(),nn.Linear(4,1))
    opt=torch.optim.Adam(m.parameters(),lr=.03)
    criterion=nn.BCEWithLogitsLoss()
    history=[]; accuracy_history=[]
    for _ in range(1000):
        opt.zero_grad(); loss=criterion(m(x),y);loss.backward();opt.step()
        history.append(loss.item())
        with torch.no_grad(): accuracy_history.append(100*((m(x)>=0)==y).float().mean().item())
    with torch.no_grad(): pred=(m(x)>=0).int()
    out=Path(__file__).resolve().parent/"outputs"/"xor_gate";out.mkdir(parents=True,exist_ok=True)
    for name,values in [("loss",history),("accuracy",accuracy_history)]:
        fig,ax=plt.subplots();ax.plot(values,color="#2563a6");ax.set(title="XOR "+name,xlabel="Epoch",ylabel=name);fig.tight_layout();fig.savefig(out/f"xor_{name}.png");plt.close(fig)
    cm=np.zeros((2,2),dtype=int)
    for t,p in zip(y,pred):cm[int(t),int(p)]+=1
    fig,ax=plt.subplots();ax.imshow(cm,cmap="Blues")
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="Actual");fig.savefig(out/"xor_confusion_matrix.png");plt.close(fig)
    a,b=np.meshgrid(np.linspace(-.2,1.2,100),np.linspace(-.2,1.2,100))
    with torch.no_grad():z=m(torch.tensor(np.column_stack([a.ravel(),b.ravel()]),dtype=torch.float32)).sigmoid().numpy().reshape(a.shape)
    fig,ax=plt.subplots();ax.contourf(a,b,z,cmap="coolwarm");ax.scatter(x[:,0],x[:,1],c=y[:,0],cmap="coolwarm",edgecolors="black");ax.set(xlabel="X1",ylabel="X2",title="XOR decision boundary");fig.savefig(out/"xor_decision_boundary.png");plt.close(fig)
    model_dir=out.parents[1]/"models";model_dir.mkdir(exist_ok=True);torch.save(m.state_dict(),model_dir/"xor.pth")
    return {"rows":[[int(a[0]),int(a[1]),int(t),int(p)] for a,t,p in zip(x,y,pred)],
            "history":history,"accuracy":100*(pred==y).float().mean().item()}

if __name__=="__main__":
    r=run();print(r["rows"]);print("Accuracy:",r["accuracy"])
