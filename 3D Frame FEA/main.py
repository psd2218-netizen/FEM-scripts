import numpy as np
import math
import matplotlib.pyplot as plt

class node():
    dof = 6
    def __init__(self, node_id, x, y, z):
        self.x = x
        self.y = y
        self.z = z
        self.id = node_id
        self.fixed = True
        self.force = [0, 0, 0, 0, 0, 0]
        self.dofs = [(self.id - 1)*self.dof, (self.id - 1)*self.dof+1, (self.id - 1)*self.dof+2, (self.id - 1)*self.dof+3, (self.id - 1)*self.dof+4, (self.id - 1)*self.dof+5 ]
    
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

class element():
    def __init__(self, s_node, e_node, moc, area, Iy, Iz, G, J):
        self.s_node = s_node
        self.e_node = e_node
        self.moc = moc
        self.A = area
        self.Iy = Iy # MOI along y
        self.Iz = Iz # MOI along z
        self.J = J # Polar MOI
        self.G = G # Shear modulus
        self.E = material(self.moc).Young_mod_val()
    
    def dircos_length_calc(self):
        dx = self.e_node.x - self.s_node.x
        dy = self.e_node.y - self.s_node.y
        dz = self.e_node.z - self.s_node.z
        self.L = math.sqrt(dx**2 + dy**2 + dz**2)
        self.l, self.m, self.n = dx/self.L, dy/self.L, dz/self.L
        return self.l, self.m, self.n, self.L

    def local_stiffness_matrix(self):
        E = self.E
        A = self.A
        Iy = self.Iy
        Iz = self.Iz
        J = self.J
        G = self.G
        _, _, _, L = self.dircos_length_calc()
        La = E*A/L
        Lsy = 12*E*Iz/L**3
        Lsz = 12*E*Iy/L**3
        Lt = G*J/L
        MIz = 6*E*Iy/L**2
        MIy = 6*E*Iz/L**2
        Mty = 4*E*Iy/L
        Mtz = 4*E*Iz/L
        Mty_half = Mty/2
        Mtz_half = Mtz/2

        stiffness_matrix_Lt = np.array([(La, 0, 0, 0, 0, 0), (0, Lsy, 0, 0, 0, MIy), (0, 0, Lsz, 0, -MIz, 0), (0, 0, 0, Lt, 0, 0), (0, 0, -MIz, 0, Mty, 0), (0, MIy, 0, 0, 0, Mtz)])
        stiffness_matrix_Rt = np.array([(-La, 0, 0, 0, 0, 0), (0, -Lsy, 0, 0, 0, MIy), (0, 0, -Lsz, 0, -MIz, 0), (0, 0, 0, -Lt, 0, 0), (0, 0, MIz, 0, Mty_half, 0), (0, -MIy, 0, 0, 0, Mtz_half)])
        stiffness_matrix_Lb = np.array([(-La, 0, 0, 0, 0, 0), (0, -Lsy, 0, 0, 0, -MIy), (0, 0, -Lsz, 0, MIz, 0), (0, 0, 0, -Lt, 0, 0), (0, 0, -MIz, 0, Mty_half, 0), (0, MIy, 0, 0, 0, Mtz_half)])
        stiffness_matrix_Rb = np.array([(La, 0, 0, 0, 0, 0), (0, Lsy, 0, 0, 0, -MIy), (0, 0, Lsz, 0, MIz, 0), (0, 0, 0, Lt, 0, 0), (0, 0, MIz, 0, Mty, 0), (0, -MIy, 0, 0, 0, Mtz)])
        self.stiffness_matrix = np.block([[stiffness_matrix_Lt, stiffness_matrix_Rt],[stiffness_matrix_Lb, stiffness_matrix_Rb]])
        return self.stiffness_matrix

    def transformation_matrix(self):
        l, m, n, L = self.dircos_length_calc()
        D = math.sqrt(l**2 + n**2) #We are considering Y axis to be vertical axis
        if D == 0:
            if m > 0:
                lamda = np.array([(0, 1, 0), (-1, 0, 0), (0, 0, 1)])
            elif m < 0:
                lamda = np.array([(0, -1, 0), (1, 0, 0), (0, 0, 1)])
        else:
            lamda = np.array([(l, m, n), (-l*m/D, D, -m*n/D), (-n/D, 0, l/D)])
        t_matrix_filler = np.zeros((3, 3))
        self.T = np.block([[lamda, t_matrix_filler, t_matrix_filler, t_matrix_filler], 
                           [t_matrix_filler, lamda, t_matrix_filler, t_matrix_filler],
                           [t_matrix_filler, t_matrix_filler, lamda, t_matrix_filler],
                           [t_matrix_filler, t_matrix_filler, t_matrix_filler, lamda]])
        return self.T
    
    def global_stiffness_calc(self):
        T = self.transformation_matrix()
        k_local = self.local_stiffness_matrix()
        self.k_global = T.T @ k_local @ T
        return self.k_global

class Solver():
    def __init__(self):
        self.all_elements = []
        self.all_nodes = []
        self.fixed_dofs = []
        self.plot_data_backpack = []
        self.von_mises_backpack = []
        self.graph_scaling = 20
    
    def add_node(self, nodes):
        self.all_nodes.append(nodes)
        self.num_nodes = len(self.all_nodes)
        self.all_loads = np.zeros((self.num_nodes*node.dof))
        self.U_global = np.zeros((self.num_nodes*node.dof))

    def add_elements(self):
        for s_node, e_node, moc, area, MOI, I, J, G in node_conn:
            el = element(s_node, e_node, moc, area, MOI, I, J, G)
            self.all_elements.append(el)
        return self.all_elements
    
    def add_support(self, node, support_type):
        BC_node = node
        type = support_type
        support_types = {"Fixed": (1, 1, 1, 1, 1, 1), 
                 "Roller": (0, 1, 0, 0, 0, 0), 
                 "Pin": (1, 1, 1, 0, 0, 0),
                 "Random": (0, 1, 1, 0, 0, 0)
                 }
        applicable_BC_node_dofs = BC_node.dofs
        for i in range (6):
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
        load_dict = {"x": 0, "y": 1, "z": 2, "t": 3, "ry": 4, "rz": 5}
        applied_dof = (node_app.id - 1)*6 + load_dict[type]
        self.all_loads[applied_dof] += load
    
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
 
    def system_stiffness_calc(self):
        num_nodes = self.num_nodes
        self.K_system = np.zeros(((num_nodes*6), (num_nodes*6)))
        for element in self.all_elements:
            s_node_dofs = element.s_node.dofs
            e_node_dofs = element.e_node.dofs
            total_dofs = s_node_dofs + e_node_dofs
            element_global_stiffness = element.global_stiffness_calc()
            for i in range(12):
                for j in range(12):
                    self.K_system[total_dofs[i]][total_dofs[j]] += element_global_stiffness[i][j]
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
        print(f"{'Node':<6} {'Fx (N)':<12} {'Fy (N)':<12} {'Fz (N)':<12} {'Mx (Nm)':<12} {'My (Nm)':<12} {'Mz (Nm)':<12}")
        print("-" * 80)

        for n in self.all_nodes:
            node_is_supported = any(dof in self.fixed_dofs for dof in n.dofs)
            
            if node_is_supported:
                fx = self.F_reactions[n.dofs[0]]
                fy = self.F_reactions[n.dofs[1]]
                fz = self.F_reactions[n.dofs[2]]
                mx = self.F_reactions[n.dofs[3]]
                my = self.F_reactions[n.dofs[4]]
                mz = self.F_reactions[n.dofs[5]]
                
                print(f"{n.id:<6} {fx:<12.3f} {fy:<12.3f} {fz:<12.3f} {mx:<12.3f} {my:<12.3f} {mz:<12.3f}")
    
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

class postprocessor():
    def __init__(self, solved_model):
        self.model = solved_model
        self.scale = self.model.graph_scaling
        self.von_mises_list = []
    
    def plot_3d(self):
        self.model.displ_calc()
        self.model.calc_reac()
        self.model.von_mises()

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        scale = self.scale
        
        all_x, all_y, all_z = [], [], []
        all_von_mises = self.model.von_mises_backpack
        for s in all_von_mises:
            eq_s = s[2]
            self.von_mises_list.append(eq_s)
        von_mises_backpack_with_el_ref = self.model.von_mises_backpack_with_el_ref

        for el in self.model.all_elements:
            x_orig = [el.s_node.x, el.e_node.x]
            y_orig = [el.s_node.y, el.e_node.y]
            z_orig = [el.s_node.z, el.e_node.z]
        
            ax.plot(x_orig, z_orig, y_orig, color='gray', linestyle='--')

            s_dofs = el.s_node.dofs
            e_dofs = el.e_node.dofs
            ux1, uy1, uz1 = self.model.U_global[s_dofs[0:3]] * scale
            ux2, uy2, uz2 = self.model.U_global[e_dofs[0:3]] * scale

            x_def = [el.s_node.x + ux1, el.e_node.x + ux2]
            y_def = [el.s_node.y + uy1, el.e_node.y + uy2]
            z_def = [el.s_node.z + uz1, el.e_node.z + uz2]
            
            vms_el = von_mises_backpack_with_el_ref[el][2]

            yield_stress = 250e6  #I know this is a bad way to do it, but hey, works for the time being for steel.

            color_val = vms_el / yield_stress

            color_val = max(0.0, min(1.0, color_val))

            color = (color_val, 0, 1 - color_val)

            ax.plot(x_def, z_def, y_def, color= color, linewidth=2)
            
            all_x.extend(x_def)
            all_y.extend(y_def) 
            all_z.extend(z_def) 

        max_range = np.array([
            max(all_x) - min(all_x), 
            max(all_y) - min(all_y), 
            max(all_z) - min(all_z)]).max() / 2.0

        mid_x = (max(all_x) + min(all_x)) * 0.5
        mid_y = (max(all_y) + min(all_y)) * 0.5
        mid_z = (max(all_z) + min(all_z)) * 0.5

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_z - max_range, mid_z + max_range) 
        ax.set_zlim(mid_y - max_range, mid_y + max_range)

        ax.set_xlabel('Global X')
        ax.set_ylabel('Global Z', labelpad=15) 
        ax.set_zlabel('Global Y (Vertical)', labelpad=15) 
        
        ax.set_title(f'3D Frame Deformed Shape (Scale: {scale}x)')
        ax.set_box_aspect([1,1,1]) 
        
        plt.show()

frame = Solver()
  
Iy = 8e-6         # MOI Y (m^4)
Iz = 8e-6         # MOI Z (m^4)
G = 77e9          # Shear Modulus (Pa)
J = 1.6e-5       # Polar MOI (m^4)
moc = "Steel"

n1 = node(1, 0, 0, 0)
n2 = node(2, 1, 0, 0)
n3 = node(3, 1, 0, 1)
n4 = node(4, 0, 0, 1)

n5 = node(5, 0, 1, 0)
n6 = node(6, 1, 1, 0)
n7 = node(7, 1, 1, 1)
n8 = node(8, 0, 1, 1)

n9 = node(9, 0, 2, 0)
n10 = node(10, 1, 2, 0)
n11 = node(11, 1, 2, 1)
n12 = node(12, 0, 2, 1)

n13 = node(13, 0.5, 3, 0.5)

frame.add_node(n1)
frame.add_node(n2)
frame.add_node(n3)
frame.add_node(n4)

frame.add_node(n5)
frame.add_node(n6)
frame.add_node(n7)
frame.add_node(n8)

frame.add_node(n9)
frame.add_node(n10)
frame.add_node(n11)
frame.add_node(n12)

frame.add_node(n13)

#node_conn((s_node, e_node, moc, area, MOI, I, J, G))

node_conn = [(n5, n6, moc, 0.01, Iy, Iz, J, G),
             (n6, n7, moc, 0.01, Iy, Iz, J, G),
             (n7, n8, moc, 0.01, Iy, Iz, J, G),
             (n8, n5, moc, 0.01, Iy, Iz, J, G),
             (n1, n5, moc, 0.01, Iy, Iz, J, G),
             (n2, n6, moc, 0.01, Iy, Iz, J, G),
             (n3, n7, moc, 0.01, Iy, Iz, J, G),
             (n4, n8, moc, 0.01, Iy, Iz, J, G),
             (n5, n9, moc, 0.01, Iy, Iz, J, G),
             (n6, n10, moc, 0.01, Iy, Iz, J, G),
             (n7, n11, moc, 0.01, Iy, Iz, J, G),
             (n8, n12, moc, 0.01, Iy, Iz, J, G),
             (n9, n10, moc, 0.01, Iy, Iz, J, G),
             (n10, n11, moc, 0.01, Iy, Iz, J, G),
             (n11, n12, moc, 0.01, Iy, Iz, J, G),
             (n12, n9, moc, 0.01, Iy, Iz, J, G),
             (n9, n13, moc, 0.01, Iy, Iz, J, G),
             (n10, n13, moc, 0.01, Iy, Iz, J, G),
             (n11, n13, moc, 0.01, Iy, Iz, J, G),
             (n12, n13, moc, 0.01, Iy, Iz, J, G)]

frame.add_elements()

'''
support_types = {"Fixed": (1, 1, 1, 1, 1, 1), 
                 "Roller": (0, 1, 0, 0, 0, 0), 
                 "Pin": (1, 1, 1, 0, 0, 0),
                 "Random": (0, 1, 1, 1, 1, 1)}

UDL/VDL Load dict
load_dic = {"Global X": 0, "Global Y": 1, "Global Z": 2}
'''
frame.add_support(n1, "Fixed")
frame.add_support(n2, "Fixed")
frame.add_support(n3, "Fixed")
frame.add_support(n4, "Fixed")

frame.apply_ptload_ptmoment(n13, "ry", 110000)

post_proc = postprocessor(frame)
post_proc.plot_3d()