"""Official architecture adapters plus explicitly custom residual MLP."""
import copy
import time
import numpy as np

class TorchBinary:
    def __init__(self, architecture, seed=17, loss="bce"):
        self.architecture,self.seed,self.loss=architecture,seed,loss

    def build(self,d):
        import torch
        if self.architecture=="TabM":
            from tabm import TabM
            return TabM.make(n_num_features=d,cat_cardinalities=[],d_out=1,n_blocks=2,d_block=64,dropout=.2,k=8)
        if self.architecture=="FTTransformer":
            from rtdl_revisiting_models import FTTransformer
            return FTTransformer(n_cont_features=d,cat_cardinalities=[],d_out=1,n_blocks=2,d_block=32,
                attention_n_heads=4,attention_dropout=.2,ffn_d_hidden=None,ffn_d_hidden_multiplier=1.5,ffn_dropout=.2,residual_dropout=.1)
        class Residual(torch.nn.Module):
            def __init__(self):
                super().__init__();self.input=torch.nn.Linear(d,64)
                self.block=torch.nn.Sequential(torch.nn.LayerNorm(64),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(64,64))
                self.output=torch.nn.Linear(64,1)
            def forward(self,x):
                h=self.input(x);return self.output(h+self.block(h))
        return Residual()

    def forward(self,x):
        out=self.model(x,None) if self.architecture in ["TabM","FTTransformer"] else self.model(x)
        return out.squeeze(-1)

    def fit(self,x,y,xv,yv):
        import torch
        torch.set_num_threads(2);torch.manual_seed(self.seed); torch.use_deterministic_algorithms(True)
        self.input_dim=x.shape[1];self.model=self.build(self.input_dim)
        a=torch.tensor(np.clip(x,-20,20),dtype=torch.float32);b=torch.tensor(y,dtype=torch.float32)
        av=torch.tensor(np.clip(xv,-20,20),dtype=torch.float32);bv=torch.tensor(yv,dtype=torch.float32)
        opt=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.01)
        best=float("inf");state=None; stale=0;start=time.perf_counter();self.history=[]
        for epoch in range(60):
            self.model.train()
            if self.loss=="balanced_sampling":
                weights=torch.where(b>0,.5/max(float(b.mean()),1e-5),.5/max(1-float(b.mean()),1e-5))
                order=torch.multinomial(weights,len(b),replacement=True)
            else:order=torch.randperm(len(a))
            for idx in order.split(128):
                logits=self.forward(a[idx]);truth=b[idx]
                if logits.ndim==2:truth=truth[:,None].expand_as(logits)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,reduction="none")
                if self.loss=="weighted":loss=loss*torch.where(truth>0,(1-b.mean())/b.mean(),1.)
                if self.loss=="focal":
                    pt=torch.where(truth>0,torch.sigmoid(logits),1-torch.sigmoid(logits));loss=loss*(1-pt).square()
                loss=loss.mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),1);opt.step()
            self.model.eval()
            with torch.no_grad():
                logits=self.forward(av)
                if logits.ndim==2: logits=logits.mean(1)
                val=float(torch.nn.functional.binary_cross_entropy_with_logits(logits,bv))
            self.history.append(val)
            if val<best-1e-5: best=val;state=copy.deepcopy(self.model.state_dict());stale=0
            else:stale+=1
            if stale>=8 or time.perf_counter()-start>120:break
        self.model.load_state_dict(state);self.model.eval();self.epochs=len(self.history);self.validation_loss=best
        return self

    def predict_proba(self,x):
        import torch
        self.model.eval()
        with torch.no_grad():
            z=self.forward(torch.tensor(np.clip(x,-20,20),dtype=torch.float32))
            p=torch.sigmoid(z)
            if p.ndim==2:p=p.mean(1)
            p=p.numpy()
        return np.column_stack([1-p,p])
