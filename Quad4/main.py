from solver import *
import gmsh

gmsh.initialize()
gmsh.clear()
draw = gmsh.model.occ()

#Add the geometric details in this section. More or less the CAD part of things
L = 2
W = 1
mesh_size_list = [0.32, 0.3, 0.2, 0.1, 0.08, 0.06, 0.03, 0.02, 0.01] 

resol = min(L, W)/100

rect = draw.add_rectangle(0, 0, 0, L, W, -1, 0)
#circ1 = draw.add_disk(L/3, W/2, 0, 0.25, 0.25)
#circ2 = draw.add_disk(2*L/3, W/2, 0, 0.25, 0.25)
#circ3 = draw.add_disk(L/2, W/3, 0, 0.25, 0.25)
#circ4 = draw.add_disk(L/2, 2*W/3, 0, 0.25, 0.25)

#Items_to_cut = [(2, circ1), (2, circ2), (2, circ3), (2, circ4)]
part = [(2,rect)]


#part, _ = draw.cut(Base_metal, Items_to_cut)
part_tag = [tag for dim, tag in part]

#The geometry section ends here

draw.synchronize()
print(part_tag)

#Defining tags, grouping and adding them onto relevant physical groups

left_edge = gmsh.model.getEntitiesInBoundingBox(-resol, -resol, -resol, resol, W+resol, resol, 1)
left_tags = [tag for dim, tag in left_edge]

right_edge = gmsh.model.getEntitiesInBoundingBox(L-resol,-resol, -resol, L+resol, W+resol, resol, 1)
right_tags = [tag for dim, tag in right_edge]

top_edge = gmsh.model.getEntitiesInBoundingBox(-resol, W-resol, -resol, L+resol, W+resol, resol)
top_tags = [tag for dim, tag in top_edge]

bottom_edge = gmsh.model.getEntitiesInBoundingBox(-resol, -resol, -resol, L+resol, W+resol, resol)
bottom_tags = [tag for dim, tag in bottom_edge]

fixed_group_tags_1 = gmsh.model.add_physical_group(1, left_tags, -1, "Fixed_group")
fixed_group_tags_2 = gmsh.model.add_physical_group(1, right_tags, -1, "Fixed_group")
fixed_group_tags = fixed_group_tags_1

loaded_side_tags = gmsh.model.addPhysicalGroup(1, right_tags, -1, "Loaded_group")
surface_tags = gmsh.model.add_physical_group(2, part_tag , -1, "mesh_surf")

all_points = gmsh.model.getEntities(0)

#EXPLICIT COMMANDS TO GIVE ME QUAD4 INSTEAD OF CST
gmsh.model.mesh.setRecombine(2, rect)
gmsh.option.setNumber("Mesh.RecombineAll", 1)
gmsh.option.setNumber("Mesh.Algorithm", 8)
gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

#Grouping ends
strain_en_list = []
displ_list = []

def apply_uniform_edge_load(plate_model, nodes_dict, loaded_node_tags, total_load, direction):
    """
    Distributes a total load accurately across a straight mesh edge,
    automatically accounting for corners and uneven mesh spacing.
    """
    # 1. Grab the actual node objects from your dictionary
    edge_nodes = [nodes_dict[tag] for tag in loaded_node_tags]
    
    # 2. Sort the nodes geometrically along the edge.
    # Sorting by (x + y) safely handles both perfectly vertical and perfectly horizontal edges.
    edge_nodes.sort(key=lambda n: n.x + n.y)
    
    # 3. Calculate the total geometric length of the edge
    total_length = math.dist((edge_nodes[0].x, edge_nodes[0].y), 
                             (edge_nodes[-1].x, edge_nodes[-1].y))
    
    # Pressure is Force / Length
    pressure = total_load / total_length
    
    # 4. Calculate tributary length for each node
    for i, node in enumerate(edge_nodes):
        tributary_length = 0.0
        
        # Look backwards: Add half the distance to the previous node (if one exists)
        if i > 0:
            prev_node = edge_nodes[i-1]
            dist_prev = math.dist((node.x, node.y), (prev_node.x, prev_node.y))
            tributary_length += 0.5 * dist_prev
            
        # Look forwards: Add half the distance to the next node (if one exists)
        if i < len(edge_nodes) - 1:
            next_node = edge_nodes[i+1]
            dist_next = math.dist((node.x, node.y), (next_node.x, next_node.y))
            tributary_length += 0.5 * dist_next
            
        # 5. Calculate final nodal force and apply it to the solver
        nodal_force = pressure * tributary_length
        plate_model.apply_ptload_ptmoment(node, direction, nodal_force)

def build_and_solve_model(mesh_size):

    plate = Solver() #Add a wee name just to use as the analysis object throughout the code

    gmsh.model.mesh.clear()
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
    #fixed_nodes_2, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, fixed_group_tags_2)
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
        plate.add_support(nodes_collection[node], "Fixed")
    '''  
    #TEMPORARILY COMMENTING OUT THE CODE

    apply_uniform_edge_load(plate, nodes_collection, loaded_nodes, -150000, "y")
    solver_run(plate)

    #post_proc = postprocessor(plate, scale = 100, mesh_size = mesh_size) #Add the deformation scale here under "Scale"
    #post_proc.plot_displ_convergance()

    strain_en = plate.strain_energy_calc()
    strain_en_list.append(strain_en)

    max_disp = plate.max_displacement_calc()
    displ_list.append(max_disp)

def build_and_show(mesh_size):

    plate = Solver() #Add a wee name just to use as the analysis object throughout the code

    gmsh.model.mesh.clear()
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
    #fixed_nodes_2, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, fixed_group_tags_2)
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
        plate.add_support(nodes_collection[node], "Fixed")
    '''  
    #TEMPORARILY COMMENTING OUT THE CODE

    apply_uniform_edge_load(plate, nodes_collection, loaded_nodes, -150000, "y")
    solver_run(plate)

    post_proc = postprocessor(plate, scale = 100, mesh_size = mesh_size) #Add the deformation scale here under "Scale"
    post_proc.plot_displ_convergance()

    strain_en = plate.strain_energy_calc()
    strain_en_list.append(strain_en)

    max_disp = plate.max_displacement_calc()
    displ_list.append(max_disp)

for mesh_size in mesh_size_list:
    build_and_solve_model(mesh_size)

print(strain_en_list)
mesh_convergance_plot(mesh_size_list, strain_en_list, displ_list)

build_and_show(0.03)

gmsh.finalize()
