from solver import *
import gmsh

plate = Solver() #Add a wee name just to use as the analysis object throughout the code

gmsh.initialize()
gmsh.clear()
draw = gmsh.model.occ()

#Add the geometric details in this section. More or less the CAD part of things
L = 5
W = 2

resol = min(L, W)/100

rect = draw.add_rectangle(0, 0, 0, L, W, -1, 0)
circ1 = draw.add_disk(L/2, W/4, 0, 0.4, 0.4)
circ2 = draw.add_disk(L/2, 3*W/4, 0, 0.4, 0.4)
circ3 = draw.add_disk(L/3, W/2, 0, 0.4, 0.4)
circ4 = draw.add_disk(2*L/3, W/2, 0, 0.4, 0.4)

Items_to_cut = [(2, circ1), (2, circ2), (2, circ3), (2, circ4)]
Base_metal = [(2,rect)]

part, _ = draw.cut(Base_metal, Items_to_cut)
part_tag = [tag for dim, tag in part]

#The geometry section ends here

draw.synchronize()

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

loaded_side_tags = gmsh.model.addPhysicalGroup(1, top_tags, -1, "Loaded_group")
surface_tags = gmsh.model.add_physical_group(2, part_tag , -1, "mesh_surf")

all_points = gmsh.model.getEntities(0)

#Grouping ends

#MESHING START

gmsh.model.mesh.set_size(all_points, 0.04) #Add the necessary mesh size here
gmsh.model.mesh.generate(2)
nodes = gmsh.model.mesh.get_nodes()
all_elements = gmsh.model.mesh.get_elements(2)

#MESHING ENDS

#Some necessary backpack initialisations
nodes_collection = {}
node_conn = []

#Enter material details and plate thk
moc = "Steel" 
t = 0.01


nodes_index, nodes_loc_flat, _ = nodes
nodes_loc = np.reshape(nodes_loc_flat, (-1, 3))

for i in range(len(nodes_loc)):
    node_of_interest = nodes_loc[i]
    n = cst_element_node(nodes_index[i], node_of_interest[0], node_of_interest[1])
    plate.add_node(n)
    nodes_collection[nodes_index[i]] = n

_, _, elements_conn_flat = all_elements
elements_conn = np.reshape(elements_conn_flat, (-1, 3))

for i in range(len(elements_conn)):
    nid1, nid2, nid3 = elements_conn[i][0], elements_conn[i][1], elements_conn[i][2]
    nl, nm, nn = nodes_collection[nid1], nodes_collection[nid2], nodes_collection[nid3]
    n = (nl, nm, nn, moc, t)
    node_conn.append(n)

plate.add_elements(node_conn)

fixed_nodes_1, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, fixed_group_tags_1)
fixed_nodes_2, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, fixed_group_tags_2)
loaded_nodes, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, loaded_side_tags)

#ADD LOADS AND BCs HERE

load = -3000000
load_per_node = load / len(loaded_nodes)

for node in loaded_nodes:
    plate.apply_ptload_ptmoment(nodes_collection[node], "y", load_per_node)

for node in fixed_nodes_1:
    plate.add_support(nodes_collection[node], "Fixed")

for node in fixed_nodes_2:
    plate.add_support(nodes_collection[node], "Fixed")

gmsh.fltk.run()
gmsh.finalize()

post_proc = postprocessor(plate, scale=2) #Add the deformation scale here under "Scale"
post_proc.plot_2d()