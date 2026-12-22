import bpy,sys,math,mathutils,os
a=sys.argv[sys.argv.index('--')+1:]
for glb,out in zip(a[::2],a[1::2]):
    if os.path.exists(out): continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try: bpy.ops.import_scene.gltf(filepath=glb)
    except Exception as e: print('FAIL',glb,e); continue
    ms=[o for o in bpy.context.scene.objects if o.type=='MESH']
    pts=[o.matrix_world@mathutils.Vector(c) for o in ms for c in o.bound_box]
    if not pts: continue
    lo=mathutils.Vector([min(p[i] for p in pts) for i in range(3)]); hi=mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    c=(lo+hi)/2; r=(hi-lo).length/2
    print('INFO',glb.split('/')[-2],'dims',[round(x,2) for x in (hi-lo)],'objs',len(ms),'tris',sum(len(o.data.loop_triangles) or sum(len(p.vertices)-2 for p in o.data.polygons) for o in ms),'mats',len(bpy.data.materials),'arm',sum(o.type=='ARMATURE' for o in bpy.context.scene.objects))
    s=bpy.context.scene; s.render.engine='BLENDER_EEVEE'; s.render.resolution_x=900; s.render.resolution_y=560
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.55,.65,.8,1); w.node_tree.nodes['Background'].inputs[1].default_value=.7
    L=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); L.data.energy=4; L.rotation_euler=(.8,.2,.7); s.collection.objects.link(L)
    cam=bpy.data.objects.new('c',bpy.data.cameras.new('c')); s.collection.objects.link(cam); s.camera=cam; cam.data.lens=50; cam.data.clip_end=r*50; cam.data.clip_start=r/500
    d=mathutils.Vector((1,-1.25,.55)).normalized(); cam.location=c+d*r*2.9; cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler()
    s.view_settings.view_transform='AgX'; s.render.filepath=out; s.render.image_settings.file_format='JPEG'; bpy.ops.render.render(write_still=True)
