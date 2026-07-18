import gmsh

step_stored_folder_name = "01. Models to analyse"
shape_mesh_val = {"2D": 2, "3D": 3}
resol = 1e-6

algo_dir = {"CST": [0, 6, 0, 0],
            "Quad4": [1, 8, 1, 1]}

high_qual = {"CST": 6, "Quad4": 11}

def mesher_init():
    gmsh.initialize()
    gmsh.clear()
    gmsh.option.setNumber("General.Terminal", 1)

def model_to_mesh(model_name, shape_type, element_type, elem_quality):
    gmsh.model.add("model")
    imported_shapes = gmsh.model.occ.importShapes(f"{step_stored_folder_name}/{model_name}.step")
    gmsh.model.occ.synchronize()
    
    part_tags = [tag for dim, tag in imported_shapes]
    surface_tag = part_tags[0]
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.occ.getBoundingBox(2, surface_tag)
    print(xmin, ymin, zmin, xmax, ymax, zmax)

    left_edge = gmsh.model.getEntitiesInBoundingBox(xmin-resol, ymin-resol, zmin-resol, xmin+resol, ymax+resol, zmax+resol, 1)
    left_tags = [tag for dim, tag in left_edge]

    right_edge = gmsh.model.getEntitiesInBoundingBox(xmax-resol,ymin-resol, zmin-resol, xmax+resol, ymax+resol, zmax+resol, 1)
    right_tags = [tag for dim, tag in right_edge]

    top_edge = gmsh.model.getEntitiesInBoundingBox(xmin-resol, ymax-resol, zmin-resol, xmax+resol, ymax+resol, zmax+resol, 1)
    top_tags = [tag for dim, tag in top_edge]

    bottom_edge = gmsh.model.getEntitiesInBoundingBox(xmin-resol, ymin-resol, zmin-resol, xmax+resol, ymin+resol, zmax+resol, 1)
    bottom_tags = [tag for dim, tag in bottom_edge]

    if elem_quality == True:
        algo_dir[element_type][1] = high_qual[element_type]
    else:
        pass

    gmsh.option.setNumber("Mesh.RecombineAll", algo_dir[element_type][0])
    gmsh.option.setNumber("Mesh.Algorithm", algo_dir[element_type][1])
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", algo_dir[element_type][2])
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", algo_dir[element_type][3])

    gmsh.model.mesh.generate(shape_mesh_val[shape_type])
    gmsh.fltk.run()

    return part_tags, left_tags, right_tags, top_tags, bottom_tags
