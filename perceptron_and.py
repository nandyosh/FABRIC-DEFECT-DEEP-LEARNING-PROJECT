"""Standalone AND perceptron: Version 3.0."""
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
GATE = "AND"

def run(epochs=20, lr=0.1, graphs=False, show=False, verbose=False):
    if epochs < 1 or not np.isfinite(lr) or lr <= 0: raise ValueError("Positive epochs and learning rate required")
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([0, 0, 0, 1])
    # Integer update units avoid roundoff at the step threshold.
    units = np.zeros(2,dtype=int); bias_units = 0
    history = {k:[] for k in ("loss","accuracy","w1","w2","bias")}
    if verbose:
        print(GATE, "GATE | z=w1*x1+w2*x2+b; prediction=1 if z>=0 else 0")
        print("e=y-prediction; w'=w+lr*e*x; b'=b+lr*e")
    for ep in range(epochs):
        for x,t in zip(X,y):
            e = int(t) - int(x@units+bias_units >= 0)
            units += e*x; bias_units += e
        pred = (X@units+bias_units >= 0).astype(int)
        w=units*lr; b=bias_units*lr
        for k,v in zip(history,(np.mean(abs(y-pred)),100*np.mean(y==pred),*w,b)): history[k].append(float(v))
        if verbose: print(f"Epoch {ep+1:02d} | loss {history['loss'][-1]:.4f} | accuracy {history['accuracy'][-1]:.2f}% | weights {w} | bias {b:.4f}")
    cm=np.zeros((2,2),dtype=int); np.add.at(cm,(y,pred),1)
    result=dict(rows=[[int(a),int(c),int(t),int(v)] for (a,c),t,v in zip(X,y,pred)], weights=w.tolist(),bias=float(b),units=units.tolist(),bias_units=int(bias_units),history=history,accuracy=history['accuracy'][-1],cm=cm.tolist())
    if verbose:
        print("X1 X2 Expected Predicted")
        for row in result['rows']: print(*row)
        for x,t in zip(X,pred): print(f"z = {w[0]:.4g}*{x[0]} + {w[1]:.4g}*{x[1]} + ({b:.4g}); output={t}")
        print(f"Boundary: {w[0]:.4g}x1 + {w[1]:.4g}x2 + ({b:.4g}) = 0")
        print("Confusion matrix:",cm,sep="\n")
    if graphs:
        import matplotlib.pyplot as plt
        folder=ROOT/'outputs'/f'{GATE.lower()}_gate';folder.mkdir(parents=True,exist_ok=True)
        def save(name):
            plt.tight_layout();plt.savefig(folder/f'{name}.png',dpi=150)
            if not show: plt.close()
        for key,title in [('loss','Classification error rate'),('accuracy','Accuracy (%)'),('bias','Bias')]:
            plt.figure();plt.plot(range(1,epochs+1),history[key],marker='o',color='#2563eb');plt.title(f'{GATE} Gate - {title}');plt.xlabel('Epoch');plt.ylabel(title);plt.grid(alpha=.25);save(key)
        plt.figure()
        for k in ('w1','w2'):plt.plot(range(1,epochs+1),history[k],marker='o',label=k)
        plt.legend();plt.xlabel('Epoch');plt.title(f'{GATE} Gate - Weight convergence');save('weights')
        for boundary in (True,False):
            plt.figure();xx,yy=np.meshgrid(np.linspace(-.25,1.25,200),np.linspace(-.25,1.25,200));score=units[0]*xx+units[1]*yy+bias_units
            if boundary:
                plt.contourf(xx,yy,(score>=0).astype(int),levels=[-.5,.5,1.5],colors=['#fee2e2','#dbeafe'])
                if score.min()<0<score.max():plt.contour(xx,yy,score,levels=[0],colors='#17365d')
            for c in (0,1):plt.scatter(*X[y==c].T,s=100,label=f'Class {c}',color=['#dc2626','#2563eb'][c])
            plt.xlim(-.25,1.25);plt.ylim(-.25,1.25);plt.xlabel('X1');plt.ylabel('X2');plt.legend();plt.title(f'{GATE} Gate - '+('Decision boundary' if boundary else 'Input classification'));save('decision_boundary' if boundary else 'input_classification')
        plt.figure();plt.imshow(cm,cmap='Blues');plt.colorbar()
        for i in range(2):
            for j in range(2):plt.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        plt.xticks([0,1]);plt.yticks([0,1]);plt.xlabel('Predicted');plt.ylabel('Actual');plt.title(f'{GATE} Gate - Confusion matrix');save('confusion_matrix')
        plt.figure();idx=np.arange(4);plt.bar(idx-.18,y,.36,label='Actual');plt.bar(idx+.18,pred,.36,label='Predicted');plt.xticks(idx,['00','01','10','11']);plt.legend();plt.title(f'{GATE} Gate - Actual vs predicted');save('predictions')
        fig,ax=plt.subplots(figsize=(9,6));ax.axis('off');ax.set_title(f'{GATE} Gate - Mathematical formulas')
        for i,f in enumerate([r'$z=w_1x_1+w_2x_2+b$',r'$\hat y=1\; (z\geq 0),\;0\; (z<0)$',r'$e=y-\hat y$',r'$w_i\prime=w_i+\eta ex_i$',r'$b\prime=b+\eta e$',r'$L=\frac{1}{N}\sum |y_i-\hat y_i|$',r'$w_1x_1+w_2x_2+b=0$']):ax.text(.08,.9-i*.12,f,fontsize=16,transform=ax.transAxes)
        save('formulas');print('Graphs saved:',folder)
        if show:plt.show();plt.close('all')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--lr',type=float,default=.1);parser.add_argument('--no-show',action='store_true');a=parser.parse_args();run(a.epochs,a.lr,True,not a.no_show,True)
