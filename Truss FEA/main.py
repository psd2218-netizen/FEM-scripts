import numpy as np
import matplotlib.pyplot as plt
import math

Ea = 2*pow(10, 11) #N/m2
Aa = 0.01 #m^2
node_dofs = {}
elements = []
element_loads = []

elem_dofs = 2

nodes = {
1: (0, 0),  
2: (10, 0),   
3: (20, 0),  
4: (0, 10),  
5: (10, 10),  
6: (20, 10),
7: (30, 10),
8: (30, 0),
9: (40, 0)
}

num_nodes = len(nodes)
node_conn = [(1,2), (2,3), (3,7), (5,6), (6,7), (1,5), (5,3), (3, 6), (3, 8), (8, 9), (9, 7), (2,5), (8, 7)]

for i in range(1, 1+num_nodes):
    node_dofs[i] = [(i - 1)*2, 2*i - 1]

free_dofs = (2, 3, 4, 5, 8, 9, 10, 11, 12, 13,14,15, 16)
Force_F = np.array([0, 0,0 ,0, 0, 0, 0, -10000, 0, 0, 0,0, 0])

def node_calc(node1, node2):
    thetha = math.degrees(math.atan2((node2[1] - node1[1]), (node2[0] - node1[0])))
    Length = math.dist(node1,node2)
    return thetha, Length

for start_node, end_node in node_conn:
    n1 = nodes[start_node]
    n2 = nodes[end_node]
    thetha, L = node_calc(n1, n2)
    elements.append((start_node, end_node, thetha, L))

def global_stiff_matrix(thetha, L, E, A):
    c2 = math.cos(math.radians(thetha))**2
    cs = math.cos(math.radians(thetha))*math.sin(math.radians(thetha))
    s2 = math.sin(math.radians(thetha))**2
    dir_cos_matrix = np.array([[c2, cs, -c2, -cs], [cs, s2, -cs, -s2], [-c2, -cs, c2, cs], [-cs, -s2, cs, s2]])
    k_matrix = (E*A/L)*dir_cos_matrix
    return(k_matrix)

K_global = np.zeros((num_nodes*2, num_nodes*2))

for (n_start, n_end, thetha, L) in elements:
    dofs = node_dofs[n_start] + node_dofs[n_end]
    Ke = global_stiff_matrix(thetha, L, Ea, Aa)
    print(dofs)
    for i in range(elem_dofs*2):
        for j in range(elem_dofs*2):
            K_global[dofs[i], dofs[j]] += Ke[i,j]

K_free = K_global[np.ix_(free_dofs, free_dofs)]

u = np.linalg.solve(K_free, Force_F)
print(u)

U_global = np.zeros(num_nodes * 2)

for i, dof in enumerate(free_dofs):
    U_global[dof] = u[i]

for (n_start, n_end, thetha, L) in elements:
    c = math.cos(math.radians(thetha))
    s = math.sin(math.radians(thetha))
    dofs = node_dofs[n_start] + node_dofs[n_end]

    u_element = np.array([U_global[i] for i in dofs])

    transformation_vector = np.array([-c, -s, c, s])

    force = (Ea*Aa/L)*np.dot(transformation_vector, u_element)
    element_loads.append(force)

print(element_loads)

#PLOTTING

scale = 5000

deformed_nodes = {}
for i in range(1, num_nodes + 1):
    dof_x = (i - 1) * 2
    dof_y = (i - 1) * 2 + 1
    
    origx, origy = nodes[i]
   
    deformed_x = origx + (U_global[dof_x] * scale)
    deformed_y = origy + (U_global[dof_y] * scale)
    
    deformed_nodes[i] = (deformed_x, deformed_y)

plt.figure(figsize=(10, 6))

for idx, (n_start, n_end) in enumerate(node_conn):
    plt.plot([nodes[n_start][0], nodes[n_end][0]], 
             [nodes[n_start][1], nodes[n_end][1]], color = "darkgrey", 
             label="Original" if idx == 0 else "")
    
    f = element_loads[idx]
    if f > 0.001:
        elem_color = "red"
    elif f < -0.001:
        elem_color = "blue"
    else:
        elem_color = "black"

    plt.plot([deformed_nodes[n_start][0], deformed_nodes[n_end][0]], 
             [deformed_nodes[n_start][1], deformed_nodes[n_end][1]], color = f"{elem_color}", 
             label="Deformed" if idx == 0 else "")

plt.axis('equal')
plt.legend()
plt.title(f"Truss: Original vs Deformed Shape (Scale: {scale}x)")
plt.grid(True)
plt.show()