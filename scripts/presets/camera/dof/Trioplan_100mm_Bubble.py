import bpy
cam = bpy.context.camera
dof = cam.dof

dof.use_dof = True
dof.aperture_fstop = 2.8
dof.aperture_blades = 15
dof.aperture_rotation = 0.0
dof.aperture_ratio = 1.0
dof.bokeh_bubble = 0.92
dof.bokeh_cats_eye = 0.15
dof.bokeh_swirl = 0.0
dof.bokeh_field_curvature = 0.0
dof.bokeh_outline_strength = 1.1
dof.bokeh_cats_eye_rim_mode = 'BOTH'
dof.bokeh_dirt_strength = 0.15
dof.bokeh_dirt_shape = 'DUST'
dof.bokeh_dirt_seed = 7
dof.bokeh_dirt_rotation = 0.0
dof.bokeh_dirt_diffraction = 0.45
dof.bokeh_dispersion_mode = 'YELLOW_BLUE'
dof.bokeh_dispersion_strength = 0.18
dof.bokeh_dispersion_invert_fg = True
dof.bokeh_preserve_energy = True
dof.bokeh_bloom = 0.4
dof.bokeh_bloom_radius = 1.3
dof.bokeh_gamma = 1.25
