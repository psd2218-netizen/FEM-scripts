import numpy as np
import math
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from material import material

class node_class():
    dof = 2
    def __init__(self, node_id, x, y):
        self.x = x
        self.y = y
        self.id = node_id
        self.fixed = True
        self.force = [0, 0]
        self.dofs = [(self.id - 1)*self.dof, (self.id - 1)*self.dof + 1]

class quad4_element():
    members = 4
    
    def __init__(self, node_coordinates, moc, t):
        self.node_coordinates = node_coordinates
        self.moc = moc
        self.t = t
        x_pl = []
        y_pl = []
        
        for node in node_coordinates:
            x_pl.append(node.x)
            y_pl.append(node.y)
        self.x, self.y = x_pl, y_pl

        [self.l, self.m, self.n, self.o] = node_coordinates

        #The gaussian points with weights
        p = 1/math.sqrt(3)
        w1, w2, w3, w4 = 1, 1, 1, 1
        self.gp = [(-p, -p, w1), (p, -p, w2), (p, p, w3), (-p, p, w4)]
    
    def shape_functions(self, eta, phi):
        N = 0.25*np.array([(1-eta)*(1-phi), (1+eta)*(1-phi), (1+eta)*(1+phi), (1-eta)*(1+phi)])
        return N

    def der_of_shape_func(self, eta, phi):
        dn_deta = 0.25*np.array([-1*(1-phi), (1-phi), (1+phi), -1*(1+phi)])
        dn_dphi = 0.25*np.array([-1*(1-eta), -1*(1+eta), (1+eta), (1-eta)])
        return dn_deta, dn_dphi

    def jacobian_invJ_detJ(self, eta, phi):
        dn_deta, dn_dphi = self.der_of_shape_func(eta, phi)
        J = np.array([(np.dot(dn_deta, self.x), np.dot(dn_dphi, self.x)), (np.dot(dn_deta, self.y), np.dot(dn_dphi, self.y))]).T
        inv_J = np.linalg.inv(J)
        det_J = np.linalg.det(J)
        return J, inv_J, det_J
    
    def B_matrix(self, eta, phi):
        
        _, inv_J, _ = self.jacobian_invJ_detJ(eta, phi)
        dn_deta, dn_dphi = self.der_of_shape_func(eta, phi)
        
        dN_dx_dN_dy = inv_J @ np.vstack((dn_deta, dn_dphi))
        dNx = dN_dx_dN_dy[0]
        dNy = dN_dx_dN_dy[1]

        B = np.array([(dNx[0], 0, dNx[1], 0, dNx[2], 0, dNx[3], 0), (0, dNy[0], 0, dNy[1], 0, dNy[2], 0, dNy[3]), (dNy[0], dNx[0], dNy[1], dNx[1], dNy[2], dNx[2], dNy[3], dNx[3])])
        return B
    
    def stiffness_matrix(self):

        self.D = material(self.moc).D_matrix()

        self.k = np.zeros((8,8))
        for (eta, phi, w) in self.gp:
            _, _, det_J = self.jacobian_invJ_detJ(eta, phi)
            if det_J <= 0:
                raise ValueError("Negative Jacobian")
            B = self.B_matrix(eta, phi)
            k_in = B.T @ self.D @ B * det_J * self.t
            self.k += w*k_in
        
        return self.k

    def von_mises_calc_principle_stress_shear_stress_recovery(self, U_global):
        self.U_global = U_global        
        u_e = np.zeros(node_class.dof*quad4_element.members)
        u_e[0], u_e[1], u_e[2], u_e[3], u_e[4], u_e[5], u_e[6], u_e[7] = self.U_global[self.l.dofs[0]], self.U_global[self.l.dofs[1]], self.U_global[self.m.dofs[0]], self.U_global[self.m.dofs[1]], self.U_global[self.n.dofs[0]], self.U_global[self.n.dofs[1]], self.U_global[self.o.dofs[0]], self.U_global[self.o.dofs[1]]
        von_mises = []
        sigma_1 = []
        sigma_2 = []
        tau = []
        
        for (eta, phi, w) in self.gp:
            B = self.B_matrix(eta, phi)
            stress_vector = self.D @ B @ u_e
            n1, n2, t = stress_vector
            vms = math.sqrt(n1**2 + n2**2 - n1*n2 + 3*t**2)
            s1 = 0.5*(n1+n2) + math.sqrt(0.25*(n1-n2)**2 + t**2)
            s2 = 0.5*(n1+n2) - math.sqrt(0.25*(n1-n2)**2 + t**2)
            st = 0.5*(n1-n2)
            von_mises.append(vms)
            sigma_1.append(s1)
            sigma_2.append(s2)
            tau.append(st)
        
        return [np.mean(von_mises), abs(np.mean(sigma_1)), abs(np.mean(sigma_2)), abs(np.mean(tau))]

class cst_element():
    def __init__(self, node_coordinates, moc, t):
        self.node_coordinates = node_coordinates
        self.t = t
        self.moc = moc
        self.E = material(self.moc).Young_mod_val()
        self.mu = material(self.moc).poissons_ratio()

        x_pl = []
        y_pl = []
        
        for node in node_coordinates:
            x_pl.append(node.x)
            y_pl.append(node.y)
        self.x, self.y = x_pl, y_pl
        self.xl, self.yl, self.xn, self.yn, self.xm, self.ym = self.x[0], self.y[0], self.x[1], self.y[1], self.x[2], self.y[2]
        [self.l, self.m, self.n] = node_coordinates

    def stiffness_matrix(self):
        node_array = np.array([(1, self.xl, self.yl), (1, self.xn, self.yn), (1, self.xm, self.ym)])
        A = abs((np.linalg.det(node_array))/2)

        #B matrix calcs
        b1 = self.yn - self.ym
        b2 = self.ym - self.yl
        b3 = self.yl - self.yn
        g1 = self.xm - self.xn
        g2 = self.xl - self.xm
        g3 = self.xn - self.xl
        self.B = (1/(2*A))*np.array([(b1, 0, b2, 0, b3, 0), (0, g1, 0, g2, 0, g3), (g1, b1, g2, b2, g3, b3)])

        #D matrix calcs
        self.D = (self.E/(1-self.mu**2))*(np.array([(1, self.mu, 0), (self.mu, 1, 0), (0, 0, (1-self.mu)*0.5)]))

        self.k = self.t * A * self.B.T @ self.D @ self.B
        return self.k
    
    def von_mises_calc_principle_stress_shear_stress_recovery(self, U_global):
        self.U_global = U_global        
        u_e = np.zeros(6)
        u_e[0], u_e[1], u_e[2], u_e[3], u_e[4], u_e[5] = self.U_global[self.l.dofs[0]], self.U_global[self.l.dofs[1]], self.U_global[self.m.dofs[0]], self.U_global[self.m.dofs[1]], self.U_global[self.n.dofs[0]], self.U_global[self.n.dofs[1]]
        stress_vector = self.D @ self.B @ u_e

        [n1, n2, t] = stress_vector

        vms = math.sqrt(n1**2 + n2**2 - n1*n2 + 3*t**2)
        sigma_1 = 0.5*(n1+n2) + math.sqrt(0.25*(n1-n2)**2 + t**2)
        sigma_2 = 0.5*(n1+n2) - math.sqrt(0.25*(n1-n2)**2 + t**2)
        tau = 0.5*(n1-n2)
        
        return [vms, abs(sigma_1), abs(sigma_2), abs(tau)]

class Solver():
    def __init__(self):
        self.all_elements = []
        self.all_nodes = []
        self.fixed_dofs = []
        self.plot_data_backpack = []
        self.von_mises_backpack = []
        self.reaction_x = []
        self.reaction_y = []
    
    def add_node(self, nodes):
        self.all_nodes.append(nodes)
        self.num_nodes = len(self.all_nodes)
        self.all_loads = np.zeros((self.num_nodes*node_class.dof))
        self.U_global = np.zeros((self.num_nodes*node_class.dof))

    def add_elements(self, node_conn):
        for node_coordinates, moc, t in node_conn:
            if len(node_coordinates) == 3:
                el = cst_element(node_coordinates, moc, t)
            elif len(node_coordinates) == 4:
                el = quad4_element(node_coordinates, moc, t)
            else:
                pass
            self.all_elements.append(el)
        return self.all_elements
    
    def add_support(self, node_placeholder, support_type):
        BC_node = node_placeholder
        type = support_type
        support_types = {"Fixed": (1, 1), 
                 "Roller": (0, 1), 
                 "Random": (0, 1, 1, 0, 0, 0)
                 }
        applicable_BC_node_dofs = BC_node.dofs
        for i in range (node_class.dof):
            if support_types[type][i] != 0:
                restrain_dof = applicable_BC_node_dofs[i]
                self.fixed_dofs.append(restrain_dof)
        self.all_dofs = []
        for node_i in self.all_nodes:
            node_dof = node_i.dofs
            self.all_dofs.extend(node_dof)
        
        self.free_dofs = [dof for dof in self.all_dofs if dof not in self.fixed_dofs]
    
    def apply_ptload_ptmoment(self, node, load_type, applied_load):
        node_app = node
        type = load_type
        load = applied_load
        load_dict = {"x": 0, "y": 1}
        applied_dof = (node_app.id - 1)*2 + load_dict[type]
        self.all_loads[applied_dof] += load

    def system_stiffness_calc(self):
        num_nodes = self.num_nodes
        self.K_system = lil_matrix(((num_nodes*2), (num_nodes*2)))  #Now K_system is a lil_matrix
        for element in self.all_elements:
            total_dofs = []
            for node in element.node_coordinates:
                dof = node.dofs
                total_dofs += dof
            element_stiffness = element.stiffness_matrix()
            members = len(element.node_coordinates)
            for i in range(node_class.dof*members):
                for j in range(node_class.dof*members):
                    self.K_system[total_dofs[i], total_dofs[j]] += element_stiffness[i, j]
        return self.K_system
    
    def displ_calc(self):
        K_system = self.system_stiffness_calc().tocsr() #Compressing this for effective computing
        K_free = K_system[self.free_dofs, :][: , self.free_dofs] #Modifying this from np.ix to be inline with sparse matrix calcs
        F_Free = self.all_loads[np.ix_(self.free_dofs)]
        u_free = spsolve(K_free, F_Free)
        self.U_global[self.free_dofs] = u_free
        self.K_system = K_system
    
    def calc_reac(self):
        F_element = self.K_system @ self.U_global
        self.F_reactions = F_element - self.all_loads
        
        print("\n--- SUPPORT REACTIONS ---")
        print(f"{'Node':<6} {'Fx (N)':<12}, {'Fy (N)':<12}")
        print("-" * 20)

        for n in self.all_nodes:
            node_is_supported = any(dof in self.fixed_dofs for dof in n.dofs)
            
            if node_is_supported:
                fx = self.F_reactions[n.dofs[0]]
                fy = self.F_reactions[n.dofs[1]]
                print(f"{n.id:<6} {fx:<12.3f} {fy:<12.3f}")
                self.reaction_x.append(fx)
                self.reaction_y.append(fy)
        
        print(f"\n Reaction total in x: {np.sum(self.reaction_x)} \n Reaction total in y: {np.sum(self.reaction_y)}")
    
    def strain_energy_calc(self):
        strain_energy = 0.5 * self.U_global.T @ self.K_system @ self.U_global
        return strain_energy 
    
    def max_displacement_calc(self):
        ux = self.U_global[0::2]
        uy = self.U_global[1::2]

        u_all = np.sqrt(ux**2 + uy**2)
        um = np.max(u_all)
        return um

def apply_uniform_edge_load(plate_model, nodes_dict, loaded_node_tags, total_load, direction):

    edge_nodes = [nodes_dict[tag] for tag in loaded_node_tags]

    edge_nodes.sort(key=lambda n: n.x + n.y)
    
    total_length = math.dist((edge_nodes[0].x, edge_nodes[0].y), 
                             (edge_nodes[-1].x, edge_nodes[-1].y))

    pressure = total_load / total_length

    for i, node in enumerate(edge_nodes):
        tributary_length = 0.0
        
        if i > 0:
            prev_node = edge_nodes[i-1]
            dist_prev = math.dist((node.x, node.y), (prev_node.x, prev_node.y))
            tributary_length += 0.5 * dist_prev
       
        if i < len(edge_nodes) - 1:
            next_node = edge_nodes[i+1]
            dist_next = math.dist((node.x, node.y), (next_node.x, next_node.y))
            tributary_length += 0.5 * dist_next
            
        nodal_force = pressure * tributary_length
        plate_model.apply_ptload_ptmoment(node, direction, nodal_force)
         
def solver_run(model):
    model.displ_calc()
    model.calc_reac()
