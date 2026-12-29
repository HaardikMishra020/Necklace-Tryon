import sys; sys.path.insert(0,"experiments/corner")
from corner import *; from mediapipe.tasks.python import vision
opt = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
with vision.ImageSegmenter.create_from_options(opt) as model:
    for n,k,s in (("p2",1,1),("w6",1,1),("p7",1,1),("p7",0,-1),("p5",0,-1),("w8",0,-1),("p4",0,-1),("p6",0,-1),("w2",0,-1)):
        im = rp.load(people()[n][0])[..., :3].copy(); face,_,eyes = rp.find_face(im); ppc=3.46*eyes/22; crop,at,lay=view(model,im,face[152],ppc); chin=face[152,:2]-at
        ys,lr=rows_of(solid_body(lay,ppc),chin,ppc); st=max(1,len(ys)//21); print(n,"LR"[k],"cm below chin: cm outwards from chin ->",[(round((y-chin[1])/ppc,1),round((x[k]-chin[0])*s/ppc,1)) for y,x in list(zip(ys,lr))[::st]])
