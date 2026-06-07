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
        E_moc = {"Steel": 2*pow(10,11) , "Aluminium": 7.8*pow(10, 10) , "Wood": 7*pow(10, 9)}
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
        self.graph_scaling = 100
    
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
                 "Pin": (1, 1, 1, 0, 0, 0)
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
    
    def von_mises(self):
        self.von_mises_backpack = []
        self.von_mises_backpack_with_el_ref = {}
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
        vms_range = max(self.von_mises_list) - min(self.von_mises_list)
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

#Initialise the solver
frame = Solver()

A = 0.01         # Area (m^2) #For Von mises, we will need radius. For this version, as all the code is written and I dont want to spend too much time, I'll just use this A, assume it as a circle rod and calculate radius in the backend.
                 # Remaining shapes shall be taken care of in the next version.   
Iy = 8e-6        # MOI Y (m^4)
Iz = 8e-6        # MOI Z (m^4)
G = 77e9         # Shear Modulus (Pa)
J = 1.6e-5       # Polar MOI (m^4)
moc = "Steel"

grid_size = 8

# --- 1. Declare the nodes dynamically ---
node_id = 1
for z in range(grid_size):
    for x in range(grid_size):
        n = node(node_id, x, 0, z)
        frame.add_node(n)
        node_id += 1

# Helper function to easily grab any node
def get_node(r, c):
    return frame.all_nodes[r * grid_size + c]

# --- 2. Build the connectivity ---
node_conn_list = []
for r in range(grid_size):
    for c in range(grid_size):
        current_node = get_node(r, c)

        # Look Right
        if c < grid_size - 1:
            right_node = get_node(r, c + 1)
            node_conn_list.append((current_node, right_node, moc, A, Iy, Iz, J, G))

        # Look Down
        if r < grid_size - 1:
            bottom_node = get_node(r + 1, c)
            node_conn_list.append((current_node, bottom_node, moc, A, Iy, Iz, J, G))
            
        # Look Diagonal
        if c < grid_size - 1 and r < grid_size - 1:
            diag_node = get_node(r + 1, c + 1)
            node_conn_list.append((current_node, diag_node, moc, A, Iy, Iz, J, G))

node_conn = tuple(node_conn_list)
frame.add_elements()

# --- 3. Add Supports (Just the 4 extreme corners) ---
frame.add_support(get_node(0, 0), "Fixed")
frame.add_support(get_node(0, grid_size - 1), "Fixed")
frame.add_support(get_node(grid_size - 1, 0), "Fixed")
frame.add_support(get_node(grid_size - 1, grid_size - 1), "Fixed")

# --- 4. Add Loads (The Counter-Rotating Pure Torque) ---
center = grid_size // 2

# Push UP on the Top-Left and Bottom-Right of the center cluster
frame.apply_ptload_ptmoment(get_node(center - 1, center - 1), "y", 500000)
frame.apply_ptload_ptmoment(get_node(center, center), "y", 500000)

# Pull DOWN on the Top-Right and Bottom-Left of the center cluster
frame.apply_ptload_ptmoment(get_node(center - 1, center), "y", -500000)
frame.apply_ptload_ptmoment(get_node(center, center - 1), "y", -500000)

# --- 5. Post Process ---
post_proc = postprocessor(frame)
post_proc.plot_3d()