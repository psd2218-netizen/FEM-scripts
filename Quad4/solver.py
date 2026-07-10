import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

class node_class():
    dof = 2
    def __init__(self, node_id, x, y):
        self.x = x
        self.y = y
        self.id = node_id
        self.fixed = True
        self.force = [0, 0]
        self.dofs = [(self.id - 1)*self.dof, (self.id - 1)*self.dof + 1]
    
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


class quad4_element():
    members = 4
    def __init__(self, node_l, node_n, node_m, node_o, moc, t):
        self.l = node_l
        self.n = node_n
        self.m = node_m
        self.o = node_o
        self.t = t
        self.x = [self.l.x, self.n.x, self.m.x, self.o.x]
        self.y = [self.l.y, self.n.y, self.m.y, self.o.y]
        self.moc = moc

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
        u_e[0], u_e[1], u_e[2], u_e[3], u_e[4], u_e[5], u_e[6], u_e[7] = self.U_global[self.l.dofs[0]], self.U_global[self.l.dofs[1]], self.U_global[self.n.dofs[0]], self.U_global[self.n.dofs[1]], self.U_global[self.m.dofs[0]], self.U_global[self.m.dofs[1]], self.U_global[self.o.dofs[0]], self.U_global[self.o.dofs[1]]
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
        for node_l, node_n, node_m, node_o, moc, t in node_conn:
            el = quad4_element(node_l, node_n, node_m, node_o, moc, t)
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
            node_l_dofs = element.l.dofs
            node_n_dofs = element.n.dofs
            node_m_dofs = element.m.dofs
            node_o_dofs = element.o.dofs
            total_dofs = node_l_dofs + node_n_dofs + node_m_dofs + node_o_dofs
            element_stiffness = element.stiffness_matrix()
            for i in range(node_class.dof*quad4_element.members):
                for j in range(node_class.dof*quad4_element.members):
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
        
def solver_run(model):
    model.displ_calc()
    model.calc_reac()

class postprocessor():
    def __init__(self, solved_model, scale, mesh_size):
        self.model = solved_model
        self.scale = scale
        self.mesh_size = mesh_size

    def plot_displ_convergance(self):
        fig, ax_iden = plt.subplots(2, 2, figsize = (10, 8))
        ax = ax_iden[0, 0]
        axp1 = ax_iden[0, 1]
        axp2 = ax_iden[1, 0]
        axt = ax_iden[1, 1]
        scale = self.scale

        def plotter(plot_axis, stress_dict_ref):

            for el in self.model.all_elements:

                recovered_stress = el.von_mises_calc_principle_stress_shear_stress_recovery(self.model.U_global) #{0:"von_mises_stress", 1: "principle_1", 2: "principle_2", 3: "shear"}
                Ys = material(el.moc).yield_stress()
                
                x_orig = el.x + [el.x[0]]
                y_orig = el.y + [el.y[0]]
                
                plot_axis.plot(x_orig, y_orig, color='gray', linestyle='--', linewidth=0.01)

                ux_l, uy_l = self.model.U_global[el.l.dofs[0]], self.model.U_global[el.l.dofs[1]]
                ux_n, uy_n = self.model.U_global[el.n.dofs[0]], self.model.U_global[el.n.dofs[1]]
                ux_m, uy_m = self.model.U_global[el.m.dofs[0]], self.model.U_global[el.m.dofs[1]]
                ux_o, uy_o = self.model.U_global[el.o.dofs[0]], self.model.U_global[el.o.dofs[1]]
                
                x_def = [
                    el.l.x + ux_l * scale, 
                    el.n.x + ux_n * scale, 
                    el.m.x + ux_m * scale, 
                    el.o.x + ux_o * scale,
                    el.l.x + ux_l * scale
                ]
                y_def = [
                    el.l.y + uy_l * scale, 
                    el.n.y + uy_n * scale, 
                    el.m.y + uy_m * scale, 
                    el.o.y + uy_o * scale,
                    el.l.y + uy_l * scale
                ]
                
                color_ratio = min(1, recovered_stress[stress_dict_ref]/Ys)

                if recovered_stress[stress_dict_ref] >= Ys:
                    clr = (0, 1, 0)
                else: 
                    clr = (color_ratio, 0, 1-color_ratio)
                
                plot_axis.fill(x_def, y_def, color = clr, alpha=0.85, edgecolor="black", linewidth=0.001)

        plotter(ax, 0)
        plotter(axp1, 1)
        plotter(axp2, 2)
        plotter(axt, 3)

        ax.set_aspect('equal')
        ax.set_xlabel('Global X')
        ax.set_ylabel('Global Y')
        ax.set_title(f'Von mises contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        ax.grid(True, linestyle=':')

        axp1.set_aspect('equal')
        axp1.set_xlabel('Global X')
        axp1.set_ylabel('Global Y')
        axp1.set_title(f'Principle stress 1 contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        axp1.grid(True, linestyle=':')

        axp2.set_aspect('equal')
        axp2.set_xlabel('Global X')
        axp2.set_ylabel('Global Y')
        axp2.set_title(f'Principle stress 2 contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        axp2.grid(True, linestyle=':')

        axt.set_aspect('equal')
        axt.set_xlabel('Global X')
        axt.set_ylabel('Global Y')
        axt.set_title(f'Shear stress contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        axt.grid(True, linestyle=':')

        plt.show()

def mesh_convergance_plot(mesh_list, strain_energy, max_displ_list):
        
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize = (10, 8))

    ax1.invert_xaxis()
    ax1.plot(mesh_list, max_displ_list)

    ax2.invert_xaxis()
    ax2.plot(mesh_list, strain_energy)

    i = 1
    percent_change_list = []
    while not i > len(strain_energy)-1:
        percent_change = 100*(strain_energy[i] - strain_energy[i-1])/strain_energy[i-1]
        percent_change_list.append(percent_change)
        i += 1
    
    iteration_count = [i for i in range(len(strain_energy)-1)]

    ax3.plot(iteration_count, percent_change_list)

    ax1.ticklabel_format(useOffset=False, style='plain')
    ax2.ticklabel_format(useOffset=False, style='plain')
    ax3.ticklabel_format(useOffset=False, style='plain')
    
    ax1.set_xlabel('Mesh Size')
    ax1.set_ylabel('Max displacement')
    ax1.set_title(f'Convergance plot (Max Displacement)')
    ax1.grid(True, linestyle=':')
    ax2.set_xlabel('Mesh Size')
    ax2.set_ylabel('Strain Energy')
    ax2.set_title(f'Convergance plot (Strain energy)')
    ax2.grid(True, linestyle=':')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel("change in strain energy (%)")
    ax3.set_title(f'Convergance plot (% Strain energy change)')
    ax3.grid(True, linestyle=':')

    plt.show()
            
