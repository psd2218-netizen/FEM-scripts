import math
import numpy as np
import matplotlib.pyplot as plt

Es = 2*pow(10, 11) #N/m2
Aa = 0.01 #m2
Ia = 8.3 * pow(10, -6)  # Moment of Inertia (m^4)

Ea = 7*pow(10, 9)
Eg = 7.8*pow(10, 9)
Ew = 9*pow(10, 9)

num_dofs = 3

#PLOT SCALE FACTOR
scale = 1

#Initialising all placeholder dicts and lists

all_elem_details = []
fixed_dofs_index = []
element_loads = []
all_reactions = []

support_types = {"Fixed": (1, 1, 1), 
                 "Roller": (0, 1, 0), 
                 "Pin": (1, 1, 0), 
                 "Guided in X": (0, 1, 1), 
                 "Guided in Y": (1, 0, 1)}

nodes = {
1: (0, 0),  
2: (10, 0),   
3: (20, 0), 
4: (30, 0),
5: (40, 0),
6: (50, 0)
}

node_conn = [(1,2), (2,3), (3, 4), (4, 5), (5, 6)]
len_nodes = len(nodes)

all_dofs = list(range(len_nodes*num_dofs))
fixed_nodes = [(1, "Fixed")]

Al_conn = []
Gd_conn = []
Wd_conn = []

F_applied = np.zeros(len_nodes*num_dofs)
F_applied[3] = 0
F_applied[4] = -100
F_applied[10] = -30
F_applied[13] = -30
F_applied[15] = 50
F_applied[16] = 50
F_applied[17] = 25


for node in fixed_nodes:
    node_num = node[0]
    node_type = node[1]
    node_dofs = support_types[node_type]
    n_dof_index = [(node_num - 1)*3, (node_num - 1)*3+1, (node_num - 1)*3+2]
    for i in range(3):
        if node_dofs[i] == 1:
            fdm = n_dof_index[i]
            fixed_dofs_index.append(fdm)

print(fixed_dofs_index)
free_dofs = [dof for dof in all_dofs if dof not in fixed_dofs_index]

def angle_length_calc(start_node, end_node):
    n1 = nodes[start_node]
    n2 = nodes[end_node]
    thetha = math.atan2((n2[1] - n1[1]), (n2[0] - n1[0]))
    L = math.dist(n2, n1)
    return thetha, L

for start_node, end_node in node_conn:
    thetha, L = angle_length_calc(start_node, end_node)
    elem = (start_node, end_node, thetha, L)
    all_elem_details.append(elem)

def stiffness_matrix_calc(start_node, end_node):
    thetha, L = angle_length_calc(start_node, end_node)

    if (start_node, end_node) in Al_conn:
        E = Ea
    elif (start_node, end_node) in Gd_conn:
        E = Eg
    elif (start_node, end_node) in Wd_conn:
        E = Ew
    else:
        E = Es

    Axial_term = E*Aa/L
    L3_term = 12*E*Ia/pow(L, 3)
    L2_term = 6*E*Ia/pow(L,2)
    L_term = 4*E*Ia/L
    L_term_half = L_term/2
    stiffness_matrix_Lt = np.array([(Axial_term, 0, 0), (0, L3_term, L2_term), (0, L2_term, L_term)])
    stiffness_matrix_Rt = np.array([(-Axial_term, 0, 0), (0, -L3_term, L2_term), (0, -L2_term, L_term_half)])
    stiffness_matrix_Lb = np.array([(-Axial_term, 0, 0), (0, -L3_term, -L2_term), (0, L2_term, L_term_half)])
    stiffness_matrix_Rb = np.array([(Axial_term, 0, 0), (0, L3_term, -L2_term), (0, -L2_term, L_term)])
    stiffness_matrix = np.block([[stiffness_matrix_Lt, stiffness_matrix_Rt],[stiffness_matrix_Lb, stiffness_matrix_Rb]])
    return(stiffness_matrix)

def dir_cosine_calc(start_node, end_node):
    thetha, L = angle_length_calc(start_node, end_node)
    c = math.cos(thetha)
    s = math.sin(thetha)
    dir_cosine_elem = np.array([(c,s,0), (-s, c, 0), (0, 0, 1)])
    dir_cosine_zero = np.array([(0,0,0), (0,0,0), (0,0,0)])
    dir_cosine = np.block([[dir_cosine_elem, dir_cosine_zero], [dir_cosine_zero, dir_cosine_elem]])
    return dir_cosine

def global_elem_matrix_calc(start_node, end_node):
    T = dir_cosine_calc(start_node, end_node)
    local_stiffness_matrix = stiffness_matrix_calc(start_node, end_node)
    global_stiff_matrix = T.T@local_stiffness_matrix@T
    return global_stiff_matrix

global_system_matrix = np.zeros((num_dofs*len_nodes, num_dofs*len_nodes))

for start_node, end_node in node_conn:
    k_elem = global_elem_matrix_calc(start_node, end_node)
    s_ds = (start_node-1)*3
    e_ds = (end_node-1)*3
    dofs = [s_ds, s_ds+1, s_ds+2, e_ds, e_ds+1, e_ds+2]
    for i in range(num_dofs*2):
        for j in range(num_dofs*2):
            global_system_matrix[dofs[i], dofs[j]] += k_elem[i, j]

K_free = global_system_matrix[np.ix_(free_dofs, free_dofs)]
F_Free = F_applied[np.ix_(free_dofs)]

u_free = np.linalg.solve(K_free, F_Free)

U_global = np.zeros((len_nodes*num_dofs))

U_global[free_dofs] = u_free

for (n_start, n_end, thetha, L) in all_elem_details:
    s_ds = (n_start-1)*3
    e_ds = (n_end-1)*3
    dofs = [s_ds, s_ds+1, s_ds+2, e_ds, e_ds+1, e_ds+2]

    u_element = np.array([U_global[i] for i in dofs])
    transformation_vector = dir_cosine_calc(n_start, n_end)
    k_local = stiffness_matrix_calc(n_start, n_end)
    u_local = transformation_vector @ u_element
    f_local = k_local @ u_local
    element_loads.append(f_local)

#REACTION FORCE CALCS

F_internal = global_system_matrix @ U_global
reactions = F_internal - F_applied

for node in fixed_nodes:
    id_x = (node[0] - 1)*3
    id_y = id_x + 1
    id_m = id_x + 2
    rx = reactions[id_x]
    ry = reactions[id_y]
    rm = reactions[id_m]
    all_reactions.append((rx, ry, rm))
print(all_reactions)

#PLOTTING

fig, axs = plt.subplots(3, 1, figsize = (10, 12))

axs[0].set_title(f"Deformed Shape (Scale: {scale}x)")
axs[0].axis('equal')
axs[0].grid(True)

# --- PLOT 2: SHEAR FORCE DIAGRAM (axs[1]) ---
axs[1].set_title("Shear Force Diagram (SFD)")
axs[1].grid(True)
axs[1].axhline(0, color='black', linewidth=1) 

# --- PLOT 3: BENDING MOMENT DIAGRAM (axs[2]) ---
axs[2].set_title("Bending Moment Diagram (BMD)")
axs[2].grid(True)
axs[2].axhline(0, color='black', linewidth=1)

for idx, (start_node, end_node) in enumerate(node_conn):
    sn_ip_x, sn_ip_y = nodes[start_node]
    en_ip_x, en_ip_y = nodes[end_node]

    sn_sds = (start_node-1)*3
    en_sds = (end_node-1)*3

    sn_udx = U_global[sn_sds]
    sn_udy = U_global[sn_sds+1]
    sn_udr = U_global[sn_sds+2]
    en_udx = U_global[en_sds]
    en_udy = U_global[en_sds+1]
    en_udr = U_global[en_sds+2]

    U_global_elem = np.array([sn_udx, sn_udy, sn_udr, en_udx, en_udy, en_udr], dtype=float).flatten()

    T = dir_cosine_calc(start_node, end_node)
    u_local_elem = (T @ U_global_elem).flatten()
    thetha, L = angle_length_calc(start_node, end_node)
    u1, v1, th1, u2, v2, th2 = u_local_elem

    no_disc = 20
    disc_len = np.linspace(0, L, no_disc)
    xi = disc_len/L

    disc_pt_s_x = sn_ip_x + disc_len*math.cos(thetha)
    disc_pt_s_y = sn_ip_y + disc_len*math.sin(thetha)

    N1 = 1 - 3*(xi**2) + 2*(xi**3)
    N2 = L * (xi - 2*(xi**2) + xi**3)
    N3 = 3*(xi**2) - 2*(xi**3)
    N4 = L * (-(xi**2) + xi**3)
    Nu1 = 1 - xi
    Nu2 = xi
    v_curve_loc = (N1*v1 + N2*th1 + N3*v2 + N4*th2) * scale
    u_curve_loc = (Nu1*u1 + Nu2*u2) * scale

    disc_pt_s_x_def = disc_pt_s_x + u_curve_loc*math.cos(thetha) - v_curve_loc*math.sin(thetha)
    disc_pt_s_y_def = disc_pt_s_y + u_curve_loc*math.sin(thetha) + v_curve_loc*math.cos(thetha)

    frame_force = element_loads[idx]
    f_axial = frame_force[0]

    if f_axial > 1:
        color = "blue"
    elif f_axial < -1:
        color = "red"
    else:
        color = "black"

    axs[0].plot([sn_ip_x, en_ip_x], [sn_ip_y, en_ip_y], color = "darkgrey")

    axs[0].plot(disc_pt_s_x_def, disc_pt_s_y_def, color = f"{color}")

    # 1. Extract the values
    v1 = frame_force[1]  
    v2 = frame_force[4]
    m1 = frame_force[2]  
    m2 = frame_force[5]  

    axs[1].plot([sn_ip_x, en_ip_x], [v1, -v2], color="red", linewidth=2)
    if idx == 0:
        axs[1].plot([0, 0], [0, v1], color="red", linewidth=2)
    if idx == len(node_conn) - 1:
        axs[1].plot([en_ip_x, en_ip_x], [v1, 0], color="red", linewidth=2)
    if idx>0:
        prev_v = element_loads[idx-1][1]
        axs[1].plot([sn_ip_x, sn_ip_x], [prev_v, v1], color="red", linewidth=2)


    axs[2].plot([sn_ip_x, en_ip_x], [-m1, m2], color="blue", linewidth=2)
    if idx == 0:
        axs[2].plot([0, 0], [0, -m1], color="blue", linewidth=2)
    if idx == len(node_conn) - 1:
        axs[2].plot([en_ip_x, en_ip_x], [m2, 0], color="blue", linewidth=2)
    if idx > 0 and m2 != -m1:
        prev_m = element_loads[idx-1][5]
        axs[2].plot([sn_ip_x, sn_ip_x], [prev_m, -m1], color="blue", linewidth=2)


plt.legend()
axs[0].set_aspect('equal', adjustable='datalim')
plt.grid(True)

plt.show()
