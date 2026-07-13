from preprocessor import *
from solver import *
from postprocessor import *

mesher_init()

mesh_size_list = [20, 10, 5, 2.5]

part_tag, left_tags, right_tags, top_tags, bottom_tags = model_to_mesh("plate with hole", "2D") 

fixed_group_tags_1 = gmsh.model.add_physical_group(1, left_tags, -1, "Fixed_group")
fixed_group_tags_2 = gmsh.model.add_physical_group(1, right_tags, -1, "Fixed_group")
fixed_group_tags = fixed_group_tags_1

loaded_side_tags = gmsh.model.addPhysicalGroup(1, right_tags, -1, "Loaded_group")
surface_tags = gmsh.model.add_physical_group(2, part_tag , -1, "mesh_surf")

#Grouping ends
strain_en_list = []
displ_list = []

def build_and_solve_model(mesh_size):

    plate = Solver() #Add a wee name just to use as the analysis object throughout the code

    gmsh.model.mesh.clear()
    all_points = gmsh.model.getEntities(0)
    gmsh.model.mesh.set_size(all_points, mesh_size) #Add the necessary mesh size here
    
    gmsh.model.mesh.generate(2)
    nodes = gmsh.model.mesh.get_nodes()
    all_elements = gmsh.model.mesh.get_elements(2)

    print("----Mesh Information-----")
    elementType, elementTags, nodeTags = all_elements
    print(elementType)
    
    #MESHING ENDS

    #Some necessary backpack initialisations
    nodes_collection = {}
    node_conn = []
    strain_en_lisy = []

    #Enter material details and plate thk
    moc = "Steel" 
    t = 0.01

    nodes_index, nodes_loc_flat, _ = nodes
    nodes_loc = np.reshape(nodes_loc_flat, (-1, 3))

    for i in range(len(nodes_loc)):
        node_of_interest = nodes_loc[i]
        n = node_class(nodes_index[i], node_of_interest[0], node_of_interest[1])
        plate.add_node(n)
        nodes_collection[nodes_index[i]] = n

    _, _, elements_conn_flat = all_elements
    elements_conn = np.reshape(elements_conn_flat, (-1, 4))

    for i in range(len(elements_conn)):
        nid1, nid2, nid3, nid4 = elements_conn[i][0], elements_conn[i][1], elements_conn[i][2], elements_conn[i][3]
        nl, nm, nn, no = nodes_collection[nid1], nodes_collection[nid2], nodes_collection[nid3], nodes_collection[nid4]
        n = (nl, nm, nn, no, moc, t)
        node_conn.append(n)

    plate.add_elements(node_conn)

    fixed_nodes_1, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, fixed_group_tags_1)
    fixed_nodes_2, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, loaded_side_tags)
    loaded_nodes, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, loaded_side_tags)

    #ADD LOADS AND BCs HERE

    load = 50000
    load_per_node = load / len(loaded_nodes)
    '''
    for node in loaded_nodes:
        plate.apply_ptload_ptmoment(nodes_collection[node], "x", load_per_node)
    '''
    for node in fixed_nodes_1:
        plate.add_support(nodes_collection[node], "Fixed")
    
    '''
    for node in fixed_nodes_2:
        plate.add_support(nodes_collection[node], "Roller")
    '''

    apply_uniform_edge_load(plate, nodes_collection, loaded_nodes, -15000, "x")
    solver_run(plate)

    strain_en = plate.strain_energy_calc()
    strain_en_list.append(strain_en)

    max_disp = plate.max_displacement_calc()
    displ_list.append(max_disp)

def build_and_show(mesh_size):

    plate = Solver() #Add a wee name just to use as the analysis object throughout the code

    gmsh.model.mesh.clear()
    all_points = gmsh.model.getEntities(0)
    gmsh.model.mesh.set_size(all_points, mesh_size) #Add the necessary mesh size here
    
    gmsh.model.mesh.generate(2)
    nodes = gmsh.model.mesh.get_nodes()
    all_elements = gmsh.model.mesh.get_elements(2)

    print("----Mesh Information-----")
    elementType, elementTags, nodeTags = all_elements
    print(elementType)
    
    #MESHING ENDS

    #Some necessary backpack initialisations
    nodes_collection = {}
    node_conn = []
    strain_en_lisy = []

    #Enter material details and plate thk
    moc = "Steel" 
    t = 0.01

    nodes_index, nodes_loc_flat, _ = nodes
    nodes_loc = np.reshape(nodes_loc_flat, (-1, 3))

    for i in range(len(nodes_loc)):
        node_of_interest = nodes_loc[i]
        n = node_class(nodes_index[i], node_of_interest[0], node_of_interest[1])
        plate.add_node(n)
        nodes_collection[nodes_index[i]] = n

    _, _, elements_conn_flat = all_elements
    elements_conn = np.reshape(elements_conn_flat, (-1, 4))

    for i in range(len(elements_conn)):
        nid1, nid2, nid3, nid4 = elements_conn[i][0], elements_conn[i][1], elements_conn[i][2], elements_conn[i][3]
        nl, nm, nn, no = nodes_collection[nid1], nodes_collection[nid2], nodes_collection[nid3], nodes_collection[nid4]
        n = (nl, nm, nn, no, moc, t)
        node_conn.append(n)

    plate.add_elements(node_conn)

    fixed_nodes_1, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, fixed_group_tags_1)
    fixed_nodes_2, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, loaded_side_tags)
    loaded_nodes, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, loaded_side_tags)

    #ADD LOADS AND BCs HERE

    load = 50000
    load_per_node = load / len(loaded_nodes)
    '''
    for node in loaded_nodes:
        plate.apply_ptload_ptmoment(nodes_collection[node], "x", load_per_node)
    '''
    for node in fixed_nodes_1:
        plate.add_support(nodes_collection[node], "Fixed")
    '''
    for node in fixed_nodes_2:
        plate.add_support(nodes_collection[node], "Roller")
    '''
    apply_uniform_edge_load(plate, nodes_collection, loaded_nodes, -15000, "x")
    solver_run(plate)

    post_proc = postprocessor(plate, scale = 50, mesh_size = mesh_size) #Add the deformation scale here under "Scale"
    post_proc.plot_displ_convergance()

    strain_en = plate.strain_energy_calc()
    strain_en_list.append(strain_en)

    max_disp = plate.max_displacement_calc()
    displ_list.append(max_disp)

for mesh_size in mesh_size_list:
    build_and_solve_model(mesh_size)

print(strain_en_list)
mesh_convergance_plot(mesh_size_list, strain_en_list, displ_list)

build_and_show(5)

gmsh.finalize()
