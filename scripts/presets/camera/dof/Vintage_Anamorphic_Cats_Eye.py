import bpy
cam = bpy.context.camera
dof = cam.dof

dof.use_dof = True
dof.aperture_fstop = 2.0
dof.aperture_blades = 0
dof.aperture_rotation = 0.0
dof.aperture_ratio = 2.0
dof.bokeh_bubble = 0.35
dof.bokeh_cats_eye = 0.85
dof.bokeh_swirl = 0.25
dof.bokeh_field_curvature = 0.15
dof.bokeh_outline_strength = 0.85
dof.bokeh_cats_eye_rim_mode = 'SINGLE_OUTER'
dof.bokeh_dirt_strength = 0.3
dof.bokeh_dirt_shape = 'STREAK'
dof.bokeh_dirt_seed = 19
dof.bokeh_dirt_rotation = 0.0
dof.bokeh_dirt_diffraction = 0.25
dof.bokeh_dispersion_mode = 'RGB'
dof.bokeh_dispersion_strength = 0.35
dof.bokeh_dispersion_invert_fg = True
dof.bokeh_preserve_energy = True
dof.bokeh_bloom = 0.55
dof.bokeh_bloom_radius = 1.5
dof.bokeh_gamma = 1.2
