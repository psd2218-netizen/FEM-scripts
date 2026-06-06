import numpy as np
import math
import matplotlib.pyplot as plt

class node():
    dof = 3
    def __init__(self, node_id, x, y):
        self.x = x
        self.y = y
        self.id = node_id
        self.fixed = True
        self.force = [0, 0, 0]
        self.dofs = [(self.id - 1)*self.dof, (self.id - 1)*self.dof+1, (self.id - 1)*self.dof+2]
    
class material():
    def __init__(self, moc):
        self.moc = moc
    
    def Young_mod_val(self):
        E_moc = {"Steel": 2*pow(10,11) , "Aluminium": 7.8*pow(10, 10) , "Wood": 7*pow(10, 9)}
        Ee = E_moc[self.moc]
        return Ee

class element():
    def __init__(self, s_node, e_node, moc, area, I):
        self.s_node = s_node
        self.e_node = e_node
        self.moc = moc
        self.A = area
        self.I = I
        self.E = material(self.moc).Young_mod_val()
    
    def angle_length_calc(self):
        dx = self.e_node.x - self.s_node.x
        dy = self.e_node.y - self.s_node.y
        self.thetha = math.atan2(dy, dx)
        self.L = math.dist((self.e_node.x, self.e_node.y), (self.s_node.x, self.s_node.y))
        return self.thetha, self.L

    def local_stiffness_matrix(self):
        E = self.E
        A = self.A
        Ia = self.I
        thetha, L = self.angle_length_calc()
        Axial_term = E*A/L
        L3_term = 12*E*Ia/pow(L, 3)
        L2_term = 6*E*Ia/pow(L,2)
        L_term = 4*E*Ia/L
        L_term_half = L_term/2
        stiffness_matrix_Lt = np.array([(Axial_term, 0, 0), (0, L3_term, L2_term), (0, L2_term, L_term)])
        stiffness_matrix_Rt = np.array([(-Axial_term, 0, 0), (0, -L3_term, L2_term), (0, -L2_term, L_term_half)])
        stiffness_matrix_Lb = np.array([(-Axial_term, 0, 0), (0, -L3_term, -L2_term), (0, L2_term, L_term_half)])
        stiffness_matrix_Rb = np.array([(Axial_term, 0, 0), (0, L3_term, -L2_term), (0, -L2_term, L_term)])
        self.stiffness_matrix = np.block([[stiffness_matrix_Lt, stiffness_matrix_Rt],[stiffness_matrix_Lb, stiffness_matrix_Rb]])
        return self.stiffness_matrix

    def transformation_matrix(self):
        thetha, L = self.angle_length_calc()
        c = math.cos(thetha)
        s = math.sin(thetha)
        dir_cosine_elem = np.array([(c,s,0), (-s, c, 0), (0, 0, 1)])
        dir_cosine_zero = np.array([(0,0,0), (0,0,0), (0,0,0)])
        self.T = np.block([[dir_cosine_elem, dir_cosine_zero], [dir_cosine_zero, dir_cosine_elem]])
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
        self.graph_scaling = 1
    
    def add_node(self, nodes):
        self.all_nodes.append(nodes)
        self.num_nodes = len(self.all_nodes)
        self.all_loads = np.zeros((self.num_nodes*node.dof))
        self.U_global = np.zeros((self.num_nodes*node.dof))

    def add_elements(self):
        for s_node, e_node, moc, area, MOI in node_conn:
            el = element(s_node, e_node, moc, area, MOI)
            self.all_elements.append(el)
        return self.all_elements
    
    def add_support(self, node, support_type):
        BC_node = node
        type = support_type
        support_types = {"Fixed": (1, 1, 1), 
                 "Roller": (0, 1, 0), 
                 "Pin": (1, 1, 0), 
                 "Guided in X": (0, 1, 1), 
                 "Guided in Y": (1, 0, 1)}
        applicable_BC_node_dofs = BC_node.dofs
        for i in range (3):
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
        load_dict = {"x": 0, "y": 1, "r": 2}
        applied_dof = (node_app.id - 1)*3 + load_dict[type]
        self.all_loads[applied_dof] += load
        self.applied_loads = self.all_loads

    def apply_udl_vdl(self, s_node, e_node, load_start, load_end, load_dir):
        s_n = s_node
        e_n = e_node
        for el in self.all_elements:
            if el.s_node == s_n and el.e_node == e_n:
                angle, L = el.angle_length_calc()
                el.w1 = load_start
                el.w2 = load_end
                el.load_dir = load_dir
                
        if load_dir == "Global_Y":
            load_sn_ax, load_en_ax = load_start*math.sin(angle), load_end*math.sin(angle)
            load_sn = load_start*math.cos(angle)
            load_en = load_end*math.cos(angle) 
        else:
            load_sn_ax, load_en_ax, load_sn, load_en = 0, 0, load_start, load_end
        Fx_sn_global = load_sn_ax * math.cos(angle) - load_sn * math.sin(angle)
        Fy_sn_global = load_sn_ax * math.sin(angle) + load_sn * math.cos(angle)
        Fx_en_global = load_en_ax * math.cos(angle) - load_en * math.sin(angle)
        Fy_en_global = load_en_ax * math.sin(angle) + load_en * math.cos(angle)

        A_sn = L*(2*Fx_sn_global + Fx_en_global)/6
        A_en = L*(Fx_sn_global + 2*Fx_en_global)/6
        V_sn = L*(7*Fy_sn_global + 3*Fy_en_global)/20
        M_sn = L*L*(3*load_sn + 2*load_en)/60
        V_en = L*(3*Fy_sn_global + 7*Fy_en_global)/20
        M_en = -L*L*(2*load_sn + 3*load_en)/60

        self.apply_ptload_ptmoment(s_n, "x", A_sn)
        self.apply_ptload_ptmoment(e_n, "x", A_en)
        self.apply_ptload_ptmoment(s_n, "r", M_sn)
        self.apply_ptload_ptmoment(e_n, "r", M_en)
        self.apply_ptload_ptmoment(s_n, "y", V_sn)
        self.apply_ptload_ptmoment(e_n, "y", V_en)
       
    def system_stiffness_calc(self):
        num_nodes = self.num_nodes
        self.K_system = np.zeros(((num_nodes*3), (num_nodes*3)))
        for element in self.all_elements:
            s_node_dofs = element.s_node.dofs
            e_node_dofs = element.e_node.dofs
            total_dofs = s_node_dofs + e_node_dofs
            element_global_stiffness = element.global_stiffness_calc()
            for i in range(6):
                for j in range(6):
                    self.K_system[total_dofs[i]][total_dofs[j]] += element_global_stiffness[i][j]
        return self.K_system
    
    def displ_calc(self):
        K_system = self.system_stiffness_calc()
        K_free = K_system[np.ix_(self.free_dofs, self.free_dofs)]
        F_Free = self.applied_loads[np.ix_(self.free_dofs)]
        u_free = np.linalg.solve(K_free, F_Free)
        self.U_global[self.free_dofs] = u_free

    def calc_reac(self):
        F_element = self.K_system @ self.U_global
        self.F_reactions = F_element - self.applied_loads

    def get_plot_values(self):
        scale = self.graph_scaling

        for el in self.all_elements:
            s_node, e_node = el.s_node, el.e_node
            elem_dofs = s_node.dofs + e_node.dofs
            u_global_elem = self.U_global[elem_dofs]
            T = el.transformation_matrix()
            thetha, L = el.angle_length_calc()
            u_local_elem = T @ u_global_elem

            u1, v1, th1, u2, v2, th2 = u_local_elem
            no_disc = 20
            disc_len = np.linspace(0, L, no_disc)
            xi = disc_len/L

            N1 = 1 - 3*(xi**2) + 2*(xi**3)
            N2 = L * (xi - 2*(xi**2) + xi**3)
            N3 = 3*(xi**2) - 2*(xi**3)
            N4 = L * (-(xi**2) + xi**3)
            Nu1 = 1 - xi
            Nu2 = xi
            v_curve_loc = (N1*v1 + N2*th1 + N3*v2 + N4*th2) * scale
            u_curve_loc = (Nu1*u1 + Nu2*u2) * scale

            disc_pt_s_x = s_node.x + disc_len*math.cos(thetha)
            disc_pt_s_y = s_node.y + disc_len*math.sin(thetha)

            disc_pt_s_x_def = disc_pt_s_x + u_curve_loc*math.cos(thetha) - v_curve_loc*math.sin(thetha)
            disc_pt_s_y_def = disc_pt_s_y + u_curve_loc*math.sin(thetha) + v_curve_loc*math.cos(thetha)

            k_local = el.local_stiffness_matrix()
            f_local = k_local @ u_local_elem
            
            A_sn, V_sn, M_sn, A_en, V_en, M_en = f_local
            V_curve = (Nu1 * V_sn) + (Nu2 * V_en)
            M_curve = (N1 * M_sn) + (N2 * V_sn) + (N3 * M_en) + (N4 * V_en)

            w1_in = getattr(el, 'w1', 0)
            w2_in = getattr(el, 'w2', 0)
            direction = getattr(el, 'load_dir', "Global_Y")

            if direction == "Global_Y":
                w1_y = w1_in * math.cos(thetha)
                w2_y = w2_in * math.cos(thetha)
            else:
                w1_y = w1_in
                w2_y = w2_in

            if w1_y != 0 or w2_y != 0:
                Fy_sn = L * (7 * w1_y + 3 * w2_y) / 20
                M_sn  = (L**2) * (3 * w1_y + 2 * w2_y) / 60
                Fy_en = L * (3 * w1_y + 7 * w2_y) / 20
                M_en  = -(L**2) * (2 * w1_y + 3 * w2_y) / 60
                f_enf = np.array([0, Fy_sn, M_sn, 0, Fy_en, M_en])
            else:
                f_enf = np.zeros(6)

            k_local = el.local_stiffness_matrix()
            f_local_true = (k_local @ u_local_elem) - f_enf

            v1_start = f_local_true[1]
            m1_start = f_local_true[2] 

            V_curve = np.zeros(no_disc)
            M_curve = np.zeros(no_disc)

            for i, x in enumerate(disc_len):
                V_curve[i] = v1_start + (w1_y * x) + ((w2_y - w1_y) / (2 * L)) * (x**2)
                M_curve[i] = -m1_start + (v1_start * x) + (w1_y / 2) * (x**2) + ((w2_y - w1_y) / (6 * L)) * (x**3)
            
            value_backpack = {
                "orig_x": (s_node.x, e_node.x),
                "orig_y": (s_node.y, e_node.y),
                "def_x": disc_pt_s_x_def,
                "def_y": disc_pt_s_y_def,
                "V_curve": V_curve, 
                "M_curve": M_curve, 
                "L": L
            }
            
            self.plot_data_backpack.append(value_backpack)

class postprocessor():
    def __init__(self, solved_model):
        self.model = solved_model
        self.scale = self.model.graph_scaling
    
    def plot_graphs(self):
        current_x_flat = 0.0 
        prev_shear = None
        self.model.displ_calc()
        self.model.calc_reac()
        self.model.get_plot_values()
        fig, axs = plt.subplots(3, 1, figsize = (10, 20))

        axs[0].set_title(f"Deformed Shape (Scale: {self.scale}x)")
        axs[0].axis('equal')
        axs[0].grid(True)
        axs[1].set_title("Shear force diagram")
        axs[1].grid(True)
        axs[2].set_title("Bending moment diagram")
        axs[2].grid(True)

        for value in self.model.plot_data_backpack:
            axs[0].plot(value["orig_x"], value["orig_y"], color="darkgrey", linestyle="--")
            axs[0].plot(value["def_x"], value["def_y"], color="blue", linewidth=2)
            
            if prev_shear is not None:
                axs[1].plot([current_x_flat, current_x_flat], [prev_shear, value["V_curve"][0]], color="red", linewidth=2)
            
            no_disc = len(value["V_curve"])
            x_flat = np.linspace(0, value["L"], no_disc) + current_x_flat

            axs[1].plot(x_flat, value["V_curve"], color="red", linewidth=2)
            axs[2].plot(x_flat, value["M_curve"], color="blue", linewidth=2)
            current_x_flat += value["L"]
            prev_shear = value["V_curve"][-1]

        plt.show()

#Initialise the solver
frame = Solver()

#Declare the nodes
node1 = node(1, 0, 0)
node2 = node(2, 0, 10)


#Add the nodes into the solver system
frame.add_node(node1)
frame.add_node(node2)

#Add the node connections into the solver system
node_conn = [(node1, node2, "Steel", 0.01, 8*pow(10,-6))]

frame.add_elements()

#Add supports
"""
support_types = {"Fixed": (1, 1, 1), 
                 "Roller": (0, 1, 0), 
                 "Pin": (1, 1, 0), 
                 "Guided in X": (0, 1, 1), 
                 "Guided in Y": (1, 0, 1)}

"""
frame.add_support(node1, "Fixed")

#Add Loads
"""
load_dict = {"x": 0, "y": 1, "r": 2}
load_type = {"Local_Y", "Global_Y"}
"""
frame.apply_ptload_ptmoment(node2, "y", -10)

#Initiialise the post processor
post_proc = postprocessor(frame)

#Plot the graphs
post_proc.plot_graphs()
