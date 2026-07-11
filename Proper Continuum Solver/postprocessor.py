import matplotlib.pyplot as plt
from material import material

class postprocessor():
    def __init__(self, solved_model, scale, mesh_size):
        self.model = solved_model
        self.scale = scale
        self.mesh_size = mesh_size

    def plot_displ_convergance(self):
        fig, ax_iden = plt.subplots(2, 2, figsize = (10, 8))
        ax = ax_iden[0, 0]
        axp1 = ax_iden[0, 1]
        axp2 = ax_iden[1, 0]
        axt = ax_iden[1, 1]
        scale = self.scale

        def plotter(plot_axis, stress_dict_ref):

            for el in self.model.all_elements:

                recovered_stress = el.von_mises_calc_principle_stress_shear_stress_recovery(self.model.U_global) #{0:"von_mises_stress", 1: "principle_1", 2: "principle_2", 3: "shear"}
                Ys = material(el.moc).yield_stress()
                
                x_orig = el.x + [el.x[0]]
                y_orig = el.y + [el.y[0]]
                
                plot_axis.plot(x_orig, y_orig, color='gray', linestyle='--', linewidth=0.01)

                ux_l, uy_l = self.model.U_global[el.l.dofs[0]], self.model.U_global[el.l.dofs[1]]
                ux_n, uy_n = self.model.U_global[el.n.dofs[0]], self.model.U_global[el.n.dofs[1]]
                ux_m, uy_m = self.model.U_global[el.m.dofs[0]], self.model.U_global[el.m.dofs[1]]
                ux_o, uy_o = self.model.U_global[el.o.dofs[0]], self.model.U_global[el.o.dofs[1]]
                
                x_def = [
                    el.l.x + ux_l * scale, 
                    el.n.x + ux_n * scale, 
                    el.m.x + ux_m * scale, 
                    el.o.x + ux_o * scale,
                    el.l.x + ux_l * scale
                ]
                y_def = [
                    el.l.y + uy_l * scale, 
                    el.n.y + uy_n * scale, 
                    el.m.y + uy_m * scale, 
                    el.o.y + uy_o * scale,
                    el.l.y + uy_l * scale
                ]
                
                color_ratio = min(1, recovered_stress[stress_dict_ref]/Ys)

                if recovered_stress[stress_dict_ref] >= Ys:
                    clr = (0, 1, 0)
                else: 
                    clr = (color_ratio, 0, 1-color_ratio)
                
                plot_axis.fill(x_def, y_def, color = clr, alpha=0.85, edgecolor="black", linewidth=0.001)

        plotter(ax, 0)
        plotter(axp1, 1)
        plotter(axp2, 2)
        plotter(axt, 3)

        ax.set_aspect('equal')
        ax.set_xlabel('Global X')
        ax.set_ylabel('Global Y')
        ax.set_title(f'Von mises contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        ax.grid(True, linestyle=':')

        axp1.set_aspect('equal')
        axp1.set_xlabel('Global X')
        axp1.set_ylabel('Global Y')
        axp1.set_title(f'Principle stress 1 contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        axp1.grid(True, linestyle=':')

        axp2.set_aspect('equal')
        axp2.set_xlabel('Global X')
        axp2.set_ylabel('Global Y')
        axp2.set_title(f'Principle stress 2 contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        axp2.grid(True, linestyle=':')

        axt.set_aspect('equal')
        axt.set_xlabel('Global X')
        axt.set_ylabel('Global Y')
        axt.set_title(f'Shear stress contour (Mesh size: {self.mesh_size}) (Scale: {scale}x)')
        axt.grid(True, linestyle=':')

        plt.show()

def mesh_convergance_plot(mesh_list, strain_energy, max_displ_list):
        
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize = (10, 8))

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
    ax1.set_ylabel('Max displacement')
    ax1.set_title(f'Convergance plot (Max Displacement)')
    ax1.grid(True, linestyle=':')
    ax2.set_xlabel('Mesh Size')
    ax2.set_ylabel('Strain Energy')
    ax2.set_title(f'Convergance plot (Strain energy)')
    ax2.grid(True, linestyle=':')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel("change in strain energy (%)")
    ax3.set_title(f'Convergance plot (% Strain energy change)')
    ax3.grid(True, linestyle=':')

    plt.show()
            
