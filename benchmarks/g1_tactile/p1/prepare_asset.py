"""Build a run-local pad asset from the archived layout and original G1 asset."""
import json
from pathlib import Path
import numpy as np

ASSET_REL='source/isaaclab_assets/data/unitree/g1_29dof_rev_1_0_box_foot_improved_collision/g1_29dof_rev_1_0_box_foot_improved_collision.usda'

def prepare(repo,output,layout_path):
    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    asset=repo/ASSET_REL
    stage=Usd.Stage.Open(str(asset));assert stage,asset
    assert UsdGeom.GetStageMetersPerUnit(stage)==1
    assert UsdGeom.GetStageUpAxis(stage)=='Z'
    stage.Load()
    destination=output/'foot-array.usda'
    assert stage.Flatten().Export(str(destination))
    stage=Usd.Stage.Open(str(destination));cache=UsdGeom.XformCache()
    layout=json.loads(layout_path.read_text())
    for side in ('left','right'):
        entry=layout['feet'][side]
        box=stage.GetPrimAtPath(entry['removed_box'])
        assert box and box.IsA(UsdGeom.Cube),entry['removed_box']
        parent=box.GetParent()
        matrix=cache.GetLocalToWorldTransform(box)*cache.GetLocalToWorldTransform(parent).GetInverse()
        pts=np.vstack([np.zeros(3),np.eye(3)])
        points=np.array([tuple(matrix.Transform(Gf.Vec3d(*map(float,p)))) for p in pts])
        center=points[0];axes=(points[1:]-center).T
        scale=np.linalg.norm(axes,axis=0);assert np.allclose(axes/scale,np.eye(3),atol=1e-6)
        old_half=float(UsdGeom.Cube(box).GetSizeAttr().Get())*scale/2
        centers=np.asarray(entry['centers_ankle_m']);half=np.asarray(entry['half_extents_m'])
        assert centers.shape==(102,3) and np.allclose(half,[.00495,.00495,.0025])
        assert np.isclose(centers[:,2].min()-half[2],center[2]-old_half[2],atol=1e-6)
        # Outermost pad edges sit half a 0.1 mm gap inside the original footprint.
        assert np.allclose(centers[:,:2].min(0)-half[:2],center[:2]-old_half[:2]+.00005,atol=1e-6)
        assert np.allclose(centers[:,:2].max(0)+half[:2],center[:2]+old_half[:2]-.00005,atol=1e-6)
        for index,p in enumerate(centers):
            cube=UsdGeom.Cube.Define(stage,parent.GetPath().AppendChild(f'tactile_pad_{index:03d}'))
            prim=cube.GetPrim()
            for schema in box.GetAppliedSchemas():prim.AddAppliedSchema(schema)
            for attr in box.GetAttributes():
                if attr.GetName().startswith(('physics:','physx','newton:','mujoco:','mjc:')):
                    value=attr.Get()
                    if value is not None:prim.CreateAttribute(attr.GetName(),attr.GetTypeName(),attr.IsCustom()).Set(value)
            for rel in box.GetRelationships():prim.CreateRelationship(rel.GetName(),rel.IsCustom()).SetTargets(rel.GetTargets())
            cube.CreateSizeAttr(1.0);cube.CreatePurposeAttr('guide')
            xf=UsdGeom.Xformable(prim)
            xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
            xf.AddScaleOp().Set(Gf.Vec3f(*map(float,2*half)))
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        assert stage.RemovePrim(box.GetPath())
    stage.GetRootLayer().Save()
    return destination
