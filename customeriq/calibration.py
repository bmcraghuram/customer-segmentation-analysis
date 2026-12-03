import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

class Calibrator:
    def __init__(self,method="none"):self.method=method
    def design(self,p):
        p=np.clip(np.asarray(p),1e-7,1-1e-7)
        return np.column_stack([np.log(p),-np.log1p(-p)]) if self.method=="beta" else logit(p).reshape(-1,1)
    def fit(self,p,y):
        if self.method=="isotonic":
            m=IsotonicRegression(out_of_bounds="clip").fit(p,y);self.x=m.X_thresholds_;self.y=m.y_thresholds_
        elif self.method!="none":
            m=LogisticRegression(C=100,max_iter=1000).fit(self.design(p),y);self.coef=m.coef_[0];self.intercept=float(m.intercept_[0])
        return self
    def predict(self,p):
        if self.method=="none":return np.asarray(p)
        if self.method=="isotonic":return np.interp(p,self.x,self.y)
        return expit(self.design(p)@self.coef+self.intercept)
    def state(self):return self.__dict__
    @classmethod
    def restore(cls,s):
        c=cls(s["method"])
        for k,v in s.items():setattr(c,k,np.asarray(v) if k in ["x","y","coef"] else v)
        return c
