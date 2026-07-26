import matplotlib.pyplot as plt
from material import material
from solver import *
import gmsh

class postprocessor():
    def __init__(self, solved_model, scale, mesh_size):
        self.model = solved_model
        self.scale = scale
        self.mesh_size = mesh_size

    def plot_displ_convergance(self):
        fig, ax_iden = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(f"2D plane stress contours || Mesh size: {self.mesh_size} | Deformation scale: {self.scale}")
        fig.canvas.manager.set_window_title("Post processor")
        ax = ax_iden[0, 0]
        axp1 = ax_iden[0, 1]
        axp2 = ax_iden[1, 0]
        axt = ax_iden[1, 1]
        scale = self.scale

        def plotter(plot_axis, stress_dict_ref):
            # Trackers for annotations
            max_stress = -float('inf')
            min_stress = float('inf')
            max_disp = -float('inf')
            max_stress_coord = (0, 0)
            min_stress_coord = (0, 0)
            max_disp_coord = (0, 0)

            for el in self.model.all_elements:
                recovered_stress = el.von_mises_calc_principle_stress_shear_stress_recovery(self.model.U_global)
                current_stress = recovered_stress[stress_dict_ref]
                Yield_stress = material(el.moc).yield_stress()

                if stress_dict_ref == 3:
                    Ys = Yield_stress/2
                else:
                    Ys = Yield_stress
                
                first_node = el.node_coordinates[0]
                ux_first = self.model.U_global[first_node.dofs[0]]
                uy_first = self.model.U_global[first_node.dofs[1]]
                
                if current_stress > max_stress:
                    max_stress = current_stress
                    max_stress_coord = (el.x[0] + ux_first * scale, el.y[0] + uy_first * scale)
                if current_stress < min_stress:
                    min_stress = current_stress
                    min_stress_coord = (el.x[0] + ux_first * scale, el.y[0] + uy_first * scale)

                x_orig = el.x + [el.x[0]]
                y_orig = el.y + [el.y[0]]
                plot_axis.plot(x_orig, y_orig, color='gray', linestyle='--', linewidth=0.01)
                
                x_def = []
                y_def = []
                for node in el.node_coordinates:
                    ux = self.model.U_global[node.dofs[0]]
                    uy = self.model.U_global[node.dofs[1]]
                    
                    disp_mag = (ux**2 + uy**2)**0.5
                    if disp_mag > max_disp:
                        max_disp = disp_mag
                        max_disp_coord = (node.x + ux * scale, node.y + uy * scale)

                    x_def.append(node.x + ux * scale)
                    y_def.append(node.y + uy * scale)
                
                x_def.append(x_def[0])
                y_def.append(y_def[0])
                
                color_ratio = min(1, math.sqrt(current_stress**2) / Ys)
                if current_stress >= Ys:
                    clr = (0, 1, 0)
                else:
                    clr = (color_ratio, 0, 1 - color_ratio)
                plot_axis.fill(x_def, y_def, color=clr, alpha=0.85, edgecolor="black", linewidth=0.001)

            bbox_props = dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=0.5, alpha=0.9)

            plot_axis.annotate(f'Max Stress: {max_stress:.2e}', 
                               xy=max_stress_coord, xycoords='data',
                               xytext=(0.05, 0.05), textcoords='axes fraction', 
                               horizontalalignment='right', verticalalignment='top',
                               bbox=bbox_props, arrowprops=dict(arrowstyle="->", color='black'))

            plot_axis.annotate(f'Min Stress: {min_stress:.2e}', 
                               xy=min_stress_coord, xycoords='data',
                               xytext=(0.05, 0.95), textcoords='axes fraction', 
                               horizontalalignment='right', verticalalignment='bottom',
                               bbox=bbox_props, arrowprops=dict(arrowstyle="->", color='black'))

            plot_axis.annotate(f'Max Disp: {max_disp:.2e}', 
                               xy=max_disp_coord, xycoords='data',
                               xytext=(0.95, 0.45), textcoords='axes fraction', 
                               horizontalalignment='left', verticalalignment='top',
                               bbox=bbox_props, arrowprops=dict(arrowstyle="->", color='black'))

        plotter(ax, 0)
        plotter(axp1, 1)
        plotter(axp2, 2)
        plotter(axt, 3)

        ax.set_aspect('equal')
        ax.set_xlabel('Global X')
        ax.set_ylabel('Global Y')
        ax.set_title(f'Von mises against Yield strength')
        ax.grid(True, linestyle=':')

        axp1.set_aspect('equal')
        axp1.set_xlabel('Global X')
        axp1.set_ylabel('Global Y')
        axp1.set_title(f'Principle stress σ1 against Yield strength (Rankine failure theory)')
        axp1.grid(True, linestyle=':')

        axp2.set_aspect('equal')
        axp2.set_xlabel('Global X')
        axp2.set_ylabel('Global Y')
        axp2.set_title(f'Principle stress σ2 against Yield strength (Rankine failure theory)')
        axp2.grid(True, linestyle=':')

        axt.set_aspect('equal')
        axt.set_xlabel('Global X')
        axt.set_ylabel('Global Y')
        axt.set_title(f'Max Shear stress against Yield strength/2 (Tresca failure theory)')
        axt.grid(True, linestyle=':')

        plt.show()

def mesh_convergance_plot(mesh_list, strain_energy, max_displ_list):
        
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize = (10, 8))
    fig.canvas.manager.set_window_title("Mesh convergance study")
    fig.suptitle(f"Mesh convergance plots || Mesh sizes - {mesh_list}")
    ax1.invert_xaxis()
    ax1.plot(mesh_list, max_displ_list)

    ax2.invert_xaxis()
    ax2.plot(mesh_list, strain_energy)

    i = 1
    percent_change_list = []
    while not i > len(strain_energy)-1:
        percent_change = 100*(strain_energy[i] - strain_energy[i-1])/strain_energy[i-1]
        percent_change_list.append(percent_change)
        i += 1
    
    iteration_count = [i for i in range(len(strain_energy)-1)]

    ax3.plot(iteration_count, percent_change_list)

    ax1.ticklabel_format(useOffset=False, style='plain')
    ax2.ticklabel_format(useOffset=False, style='plain')
    ax3.ticklabel_format(useOffset=False, style='plain')


    
    ax1.set_xlabel('Mesh Size')
    ax1.set_ylabel('Displacement (mm)')
    ax1.set_title(f'Displacement')
    ax1.grid(True, linestyle=':')
    ax2.set_xlabel('Mesh Size')
    ax2.set_ylabel('Strain Energy (Nmm (10^-3 J))')
    ax2.set_title(f'Strain energy')
    ax2.grid(True, linestyle=':')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel("change in strain energy (%)")
    ax3.set_title(f'Rate of change of Strain energy)')
    ax3.grid(True, linestyle=':')

    plt.show()
            
def build_solve_plot_model(mesh_size, moc, thk, constrained_group_tags, loaded_side_tags, applied_load, load_dir, BC_constrained, plot_needed, plot_scale):

    model = Solver() 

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

    t = thk

    nodes_index, nodes_loc_flat, _ = nodes
    nodes_loc = np.reshape(nodes_loc_flat, (-1, 3))

    for i in range(len(nodes_loc)):
        node_of_interest = nodes_loc[i]
        n = node_class(nodes_index[i], node_of_interest[0], node_of_interest[1])
        model.add_node(n)
        nodes_collection[nodes_index[i]] = n

    elementType, _, elements_conn_flat = all_elements

    elements_conn = np.reshape(elements_conn_flat, (-1, elementType[0]+1))

    for i in range(len(elements_conn)):
        elem_nodes = [nodes_collection[nid] for nid in elements_conn[i]]
        n = (elem_nodes, moc, t)
        node_conn.append(n)

    model.add_elements(node_conn)

    fixed_nodes_1, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, constrained_group_tags)
    loaded_nodes, _ = gmsh.model.mesh.get_nodes_for_physical_group(1, loaded_side_tags)

    for node in fixed_nodes_1:
        model.add_support(nodes_collection[node], BC_constrained)

    apply_uniform_edge_load(model, nodes_collection, loaded_nodes, applied_load, load_dir)
    solver_run(model)

    strain_en = model.strain_energy_calc()
    max_disp = model.max_displacement_calc()
    
    if plot_needed == True:
        post_proc = postprocessor(model, scale = plot_scale, mesh_size = mesh_size) #Add the deformation scale here under "Scale"
        post_proc.plot_displ_convergance()
    
    else:
        pass

    return max_disp, strain_en
