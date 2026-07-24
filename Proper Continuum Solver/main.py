from preprocessor import *
from solver import *
from postprocessor import *

mesher_init()
strain_en_list = []
displ_list = []

part_tag, left_tags, right_tags, top_tags, bottom_tags = model_to_mesh("near infinite plate with hole", "2D", "CST", 1) 

fixed_group_tags_1 = gmsh.model.add_physical_group(1, left_tags, -1, "Fixed_group")
loaded_side_tags_1 = gmsh.model.addPhysicalGroup(1, right_tags, -1, "Loaded_group")
surface_tags = gmsh.model.add_physical_group(2, part_tag , -1, "mesh_surf")

fixed_group_tags = fixed_group_tags_1
loaded_side_tags = loaded_side_tags_1
moc = "Aluminium"
load = 20000000
load_dir = "x"
BC_type = "Fixed"
plot_scale = 300
mesh_size_list = [15, 12, 10, 8, 5]
mesh_size_to_plot = mesh_size_list[-1]
thk = 0.01

for mesh_size in mesh_size_list:
    displ, strain_en = build_solve_plot_model(mesh_size, moc, thk, fixed_group_tags_1, loaded_side_tags, load, load_dir, BC_type, False, plot_scale)
    displ_list.append(displ)
    strain_en_list.append(strain_en)
mesh_convergance_plot(mesh_size_list, strain_en_list, displ_list)
_, _ = build_solve_plot_model(mesh_size_to_plot, moc, thk, fixed_group_tags_1, loaded_side_tags, load, load_dir, BC_type, True, plot_scale)
gmsh.finalize()
