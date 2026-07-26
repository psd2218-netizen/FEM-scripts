import numpy as np

#Material_DB = {"Material name", Young's modulus (N/mm2), Yield stress (N/mm2), Poisson's ratio}

Material_DB = {"Steel": [210000, 250, 0.3],
               "Aluminium": [69000, 279, 0.3]
                }

class material():
    def __init__(self, moc):
        self.moc = moc
    
    def Young_mod_val(self):
        Ee = Material_DB[self.moc][0]
        return Ee
    
    def yield_stress(self):
        Ys = Material_DB[self.moc][1]
        return Ys
    
    def poissons_ratio(self):
        mu = Material_DB[self.moc][2]
        return mu
    
    def D_matrix(self):
        self.mu = self.poissons_ratio()
        self.E = self.Young_mod_val()
        D = (self.E/(1-self.mu**2))*(np.array([(1, self.mu, 0), (self.mu, 1, 0), (0, 0, (1-self.mu)*0.5)]))
        return D
