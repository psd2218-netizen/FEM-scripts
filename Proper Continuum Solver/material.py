import numpy as np

class material():
    def __init__(self, moc):
        self.moc = moc
    
    def Young_mod_val(self):
        E_moc = {"Random": 8273708750, "Steel": 2.1*pow(10,11) , "Aluminium": 7.8*pow(10, 10) , "Wood": 7*pow(10, 9)}
        Ee = E_moc[self.moc]
        return Ee
    
    def yield_stress(self):
        ys_moc = {"Steel": 250*pow(10,6) , "Aluminium": 25*pow(10, 6) , "Wood": 20*pow(10, 6)}
        Ys = ys_moc[self.moc]
        return Ys
    
    def poissons_ratio(self):
        mu_moc = {"Steel": 0.3 , "Aluminium": 0.3 , "Wood": 0.1}
        mu = mu_moc[self.moc]
        return mu
    
    def D_matrix(self):
        self.mu = self.poissons_ratio()
        self.E = self.Young_mod_val()
        D = (self.E/(1-self.mu**2))*(np.array([(1, self.mu, 0), (self.mu, 1, 0), (0, 0, (1-self.mu)*0.5)]))
        return D
