import numpy as np
import math
import matplotlib.pyplot as plt

class cst_element_node():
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

class cst_element():
    def __init__(self, node_l, node_n, node_m, moc, t):
        self.l = node_l
        self.n = node_n
        self.m = node_m
        self.t = t
        self.xl, self.yl, self.xn, self.yn, self.xm, self.ym = self.l.x, self.l.y, self.n.x, self.n.y, self.m.x, self.m.y
        self.moc = moc
        self.E = material(self.moc).Young_mod_val()
        self.mu = material(self.moc).poissons_ratio()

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
        B = (1/(2*A))*np.array([(b1, 0, b2, 0, b3, 0), (0, g1, 0, g2, 0, g3), (g1, b1, g2, b2, g3, b3)])

        #D matrix calcs
        D = (self.E/(1-self.mu**2))*(np.array([(1, self.mu, 0), (self.mu, 1, 0), (0, 0, (1-self.mu)*0.5)]))

        self.k = self.t * A * B.T @ D @ B
        return self.k
    
    def von_mises_calc(self, U_global):
        self.U_global = U_global        
        u_e = np.zeros(6)

        node_array = np.array([(1, self.xl, self.yl), (1, self.xn, self.yn), (1, self.xm, self.ym)])
        A = abs((np.linalg.det(node_array))/2)

        b1, b2, b3 = self.yn - self.ym, self.ym - self.yl, self.yl - self.yn
        g1, g2, g3 = self.xm - self.xn, self.xl - self.xm, self.xn - self.xl
        
        B = (1/(2*A)) * np.array([(b1, 0, b2, 0, b3, 0), 
                                  (0, g1, 0, g2, 0, g3), 
                                  (g1, b1, g2, b2, g3, b3)])
        
        D = (self.E/(1-self.mu**2)) * np.array([(1, self.mu, 0), 
                                                (self.mu, 1, 0), 
                                                (0, 0, (1-self.mu)*0.5)])

        u_e[0], u_e[1], u_e[2], u_e[3], u_e[4], u_e[5] = self.U_global[self.l.dofs[0]], self.U_global[self.l.dofs[1]], self.U_global[self.n.dofs[0]], self.U_global[self.n.dofs[1]], self.U_global[self.m.dofs[0]], self.U_global[self.m.dofs[1]]
        stress_vector = D @ B @ u_e

        n1, n2, t = stress_vector

        von_mises = math.sqrt(n1**2 + n2**2 - n1*n2 + 3*t**2)
        return von_mises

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
        self.all_loads = np.zeros((self.num_nodes*cst_element_node.dof))
        self.U_global = np.zeros((self.num_nodes*cst_element_node.dof))

    def add_elements(self, node_conn):
        for node_l, node_n, node_m, moc, t in node_conn:
            el = cst_element(node_l, node_n, node_m, moc, t)
            self.all_elements.append(el)
        return self.all_elements
    
    def add_support(self, node, support_type):
        BC_node = node
        type = support_type
        support_types = {"Fixed": (1, 1,), 
                 "Roller": (0, 1), 
                 "Random": (0, 1, 1, 0, 0, 0)
                 }
        applicable_BC_node_dofs = BC_node.dofs
        for i in range (2):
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

    '''
    def apply_udl_vdl(self, s_node, e_node, load_start, load_end, load_direction):
        s_n = s_node
        e_n = e_node
        load_dir = load_direction
        sn_load = load_start
        en_load = load_end

        for el in self.all_elements:
            if el.s_node == s_n and el.e_node == e_n:
                F_applied_udl = np.zeros((12))
                T = el.transformation_matrix()
                _,_,_, L = el.dircos_length_calc()
                load_dic = {"Global X": 0, "Global Y": 1, "Global Z": 2}
                F_applied_udl[load_dic[load_dir]] += sn_load
                F_applied_udl[load_dic[load_dir] + 6] += en_load
                F_applied_local = T @ F_applied_udl

                M_ENF = np.zeros((12, 12))
                M_ENF[0, 0] = L/3
                M_ENF[0, 6] = L/6
                M_ENF[6, 0] = L/6
                M_ENF[6, 6] = L/3

                M_ENF[1, 1] = 7*L/20
                M_ENF[1, 7] = 3*L/20
                M_ENF[5, 1] = 3*(L**2)/60
                M_ENF[5, 7] = 2*(L**2)/60
                M_ENF[7, 1] = 3*L/20
                M_ENF[7, 7] = 7*L/20
                M_ENF[11, 1] = -2*(L**2)/60
                M_ENF[11, 7] = -3*(L**2)/60

                M_ENF[2, 2] = 7*L/20
                M_ENF[2, 8] = 3*L/20
                M_ENF[4, 2] = -3*(L**2)/60
                M_ENF[4, 8] = -2*(L**2)/60
                M_ENF[8, 2] = 3*L/20
                M_ENF[8, 8] = 7*L/20
                M_ENF[10, 2] = 2*(L**2)/60
                M_ENF[10, 8] = 3*(L**2)/60

                F_with_ENF_global = T.T @ M_ENF @ F_applied_local

                dofs = s_n.dofs + e_n.dofs

                for i, dof in enumerate(dofs):
                    self.all_loads[dof] += F_with_ENF_global[i]
    '''

    def system_stiffness_calc(self):
        num_nodes = self.num_nodes
        self.K_system = np.zeros(((num_nodes*2), (num_nodes*2)))
        for element in self.all_elements:
            node_l_dofs = element.l.dofs
            node_n_dofs = element.n.dofs
            node_m_dofs = element.m.dofs
            total_dofs = node_l_dofs + node_n_dofs + node_m_dofs
            element_stiffness = element.stiffness_matrix()
            for i in range(6):
                for j in range(6):
                    self.K_system[total_dofs[i]][total_dofs[j]] += element_stiffness[i][j]
        return self.K_system
    
    def displ_calc(self):
        K_system = self.system_stiffness_calc()
        K_free = K_system[np.ix_(self.free_dofs, self.free_dofs)]
        F_Free = self.all_loads[np.ix_(self.free_dofs)]
        u_free = np.linalg.solve(K_free, F_Free)
        self.U_global[self.free_dofs] = u_free
    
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
        
        fig, ax = plt.subplots(figsize = (10, 8))

        scale = self.scale

        for el in self.model.all_elements:
            x_orig = [el.l.x, el.n.x, el.m.x, el.l.x]
            y_orig = [el.l.y, el.n.y, el.m.y, el.l.y]
            
            ax.plot(x_orig, y_orig, color='gray', linestyle='--', linewidth=0.01)

            ux_l, uy_l = self.model.U_global[el.l.dofs[0]], self.model.U_global[el.l.dofs[1]]
            ux_n, uy_n = self.model.U_global[el.n.dofs[0]], self.model.U_global[el.n.dofs[1]]
            ux_m, uy_m = self.model.U_global[el.m.dofs[0]], self.model.U_global[el.m.dofs[1]]
            
            x_def = [
                el.l.x + ux_l * scale, 
                el.n.x + ux_n * scale, 
                el.m.x + ux_m * scale, 
                el.l.x + ux_l * scale
            ]
            y_def = [
                el.l.y + uy_l * scale, 
                el.n.y + uy_n * scale, 
                el.m.y + uy_m * scale, 
                el.l.y + uy_l * scale
            ]
            
            von_mises_stress = el.von_mises_calc(self.model.U_global)
            Ys = material(el.moc).yield_stress()

            color_ratio = min(1, von_mises_stress/Ys)

            if von_mises_stress >= Ys:
                clr = (0, 1, 0)
            else: 
                clr = (color_ratio, 0, 1-color_ratio)
            
            ax.fill(x_def, y_def, color = clr, alpha=0.85, edgecolor="black", linewidth=0.001)
            

        ax.set_aspect('equal')
        ax.set_xlabel('Global X')
        ax.set_ylabel('Global Y')
        ax.set_title(f'CST Deformed Shape (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        ax.grid(True, linestyle=':')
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
            
