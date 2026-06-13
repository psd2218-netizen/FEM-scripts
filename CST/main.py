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

class Solver():
    def __init__(self):
        self.all_elements = []
        self.all_nodes = []
        self.fixed_dofs = []
        self.plot_data_backpack = []
        self.von_mises_backpack = []
        self.graph_scaling = 1
    
    def add_node(self, nodes):
        self.all_nodes.append(nodes)
        self.num_nodes = len(self.all_nodes)
        self.all_loads = np.zeros((self.num_nodes*cst_element_node.dof))
        self.U_global = np.zeros((self.num_nodes*cst_element_node.dof))

    def add_elements(self):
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
    
    '''
    def calc_axial_stress(self):
        print("\n--- ELEMENT AXIAL STRESSES ---")
        print(f"{'Element':<10} {'Start Node':<12} {'End Node':<10} {'Stress (Pa)':<15}")
        print("-" * 50)

        for idx, el in enumerate(self.all_elements):
            l, m, n, L = el.dircos_length_calc()
            E = el.E
            C_matrix = np.array([-l, -m, -n, l, m, n])
            s_u = self.U_global[el.s_node.dofs[0:3]]
            e_u = self.U_global[el.e_node.dofs[0:3]]
            u_element = np.concatenate((s_u, e_u))
            stress = (E / L) * np.dot(C_matrix, u_element)
            print(f"El {idx+1:<7} Node {el.s_node.id:<7} Node {el.e_node.id:<7} {stress:<15.2f}")
    
    def von_mises(self):
        self.von_mises_backpack = []
        self.von_mises_backpack_with_el_ref = {}
        self.calc_axial_stress()
        for el in self.all_elements:
            r = math.sqrt(el.A/math.pi) # As commented below in inputs, just assuming the section is circle and taking radius from specified area as I am lazy to add more sections now.
            s_n = el.s_node
            e_n = el.e_node
            dofs = s_n.dofs + e_n.dofs
            U_global_el = self.U_global[dofs]
            T = el.transformation_matrix()
            u_local = T @ U_global_el
            k = el.local_stiffness_matrix()
            f_el = k @ u_local
            fax_sn = f_el[0]/(el.A)
            fbm_sn = (abs(f_el[4]) + abs(f_el[5]))*r/(el.Iy) #Iy = Iz for a circular rod, so doesnot matter which MOI. Also I know i have to sum x and y bm stress separately, but works for now
            ftor_sn = f_el[3]*r/el.J
            fax_en = f_el[6]/(el.A)
            fbm_en = (abs(f_el[10]) + abs(f_el[11]))*r/(el.Iy) #Iy = Iz for a circular rod, so doesnot matter which MOI. Also I know i have to sum x and y bm stress separately, but works for now
            ftor_en = f_el[9]*r/el.J
            f_von_mises_sn = math.sqrt((fax_sn + fbm_sn)**2 + 3*(ftor_sn**2))
            f_von_mises_en = math.sqrt((fax_en + fbm_en)**2 + 3*(ftor_en**2))
            f_von_mises = max(f_von_mises_en, f_von_mises_sn)
            self.von_mises_backpack.append((s_n, e_n, f_von_mises))
            self.von_mises_backpack_with_el_ref[el] = (s_n, e_n, f_von_mises)
    '''

class postprocessor():
    def __init__(self, solved_model):
        self.model = solved_model
        self.scale = self.model.graph_scaling 

    def plot_2d(self):
        self.model.displ_calc()
        self.model.calc_reac()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        scale = self.scale

        for el in self.model.all_elements:
            x_orig = [el.l.x, el.n.x, el.m.x, el.l.x]
            y_orig = [el.l.y, el.n.y, el.m.y, el.l.y]

            ax.plot(x_orig, y_orig, color='gray', linestyle='--', linewidth=1)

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
            
            ax.fill(x_def, y_def, color='blue', alpha=0.15, edgecolor='blue', linewidth=1.5)

        ax.set_aspect('equal')
        ax.set_xlabel('Global X')
        ax.set_ylabel('Global Y')
        ax.set_title(f'CST Deformed Shape (Scale: {scale}x)')
        ax.grid(True, linestyle=':')
        
        plt.show()

frame = Solver()

moc = "Steel"

# 1. Algorithmic Node Generation
nodes = {}
node_id = 1
nx = 20 # Number of elements in the X direction

# We loop to nx + 1 to cap off the right side of the elements
for i in range(nx + 1):
    for y_coord in [0.0, 0.5, 1.0]:
        # i is the index (0, 1, 2...). 
        # x_coord is the physical location (0.0, 0.5, 1.0...)
        x_coord = i * 0.5 
        
        n = cst_element_node(node_id, x_coord, y_coord)
        # Store in dictionary using the INTEGER index 'i', not the physical x_coord
        nodes[(i, y_coord)] = n 
        frame.add_node(n)
        node_id += 1

# 2. Algorithmic Element Connectivity (Mirrored about y=0.5)
node_conn = []
for i in range(nx): # Loop over the 20 empty cells
    # BOTTOM ROW (y=0.0 to 0.5) -> Diagonal /
    n_bl = nodes[(i, 0.0)]
    n_br = nodes[(i+1, 0.0)] # i+1 correctly grabs the next integer column
    n_tl = nodes[(i, 0.5)]
    n_tr = nodes[(i+1, 0.5)]
    node_conn.append((n_bl, n_br, n_tr, moc, 0.01))
    node_conn.append((n_bl, n_tr, n_tl, moc, 0.01))

    # TOP ROW (y=0.5 to 1.0) -> Diagonal \
    n_bl_t = nodes[(i, 0.5)]
    n_br_t = nodes[(i+1, 0.5)]
    n_tl_t = nodes[(i, 1.0)]
    n_tr_t = nodes[(i+1, 1.0)]
    node_conn.append((n_bl_t, n_br_t, n_tl_t, moc, 0.01))
    node_conn.append((n_tl_t, n_br_t, n_tr_t, moc, 0.01))

frame.add_elements()

frame.add_support(nodes[(0, 0.0)], "Fixed")
frame.add_support(nodes[(0, 0.5)], "Fixed")
frame.add_support(nodes[(0, 1.0)], "Fixed")

frame.apply_ptload_ptmoment(nodes[(19, 1.0)], "x", 50000000)
frame.apply_ptload_ptmoment(nodes[(19, 0.0)], "x", 50000000)
frame.apply_ptload_ptmoment(nodes[(19, 0.5)], "x", 100000000)

post_proc = postprocessor(frame)
post_proc.plot_2d()