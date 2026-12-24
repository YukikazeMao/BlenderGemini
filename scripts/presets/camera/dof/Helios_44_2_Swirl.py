import bpy
cam = bpy.context.camera
dof = cam.dof

dof.use_dof = True
dof.aperture_fstop = 2.0
dof.aperture_blades = 8
dof.aperture_rotation = 0.0
dof.aperture_ratio = 1.0
dof.bokeh_bubble = 0.2
dof.bokeh_cats_eye = 0.72
dof.bokeh_swirl = 0.85
dof.bokeh_field_curvature = 0.35
dof.bokeh_outline_strength = 0.45
dof.bokeh_cats_eye_rim_mode = 'SINGLE_OUTER'
dof.bokeh_dirt_strength = 0.18
dof.bokeh_dirt_shape = 'ONION'
dof.bokeh_dirt_seed = 42
dof.bokeh_dirt_rotation = 0.0
dof.bokeh_dirt_diffraction = 0.25
dof.bokeh_dispersion_mode = 'RED_BLUE'
dof.bokeh_dispersion_strength = 0.25
dof.bokeh_dispersion_invert_fg = True
dof.bokeh_preserve_energy = True
dof.bokeh_bloom = 0.35
dof.bokeh_bloom_radius = 1.2
dof.bokeh_gamma = 1.15
