import torch, sys
R="output/editing/vse/mip360_kitchen/"
for p in [R+"s2/depth_warp/key/state.pt", R+"s3/x1/render_x0eval/fan_fit/state.pt", R+"s3/x1/render_x0eval/chain_fit/state.pt"]:
    st=torch.load(p,map_location="cpu",weights_only=False)
    print("==",p, type(st), list(st.keys()) if isinstance(st,dict) else "")
    for k,v in st.items():
        if isinstance(v,dict):
            print(" ",k,":")
            for kk,vv in v.items():
                if torch.is_tensor(vv): print("    ",kk,tuple(vv.shape),vv.dtype, (vv.float().mean().item() if vv.numel()<1e9 and vv.dtype!=torch.bool else vv.sum().item()))
                else: print("    ",kk,type(vv), (str(vv)[:200]))
        elif torch.is_tensor(v): print(" ",k,tuple(v.shape))
        else: print(" ",k,type(v),str(v)[:300])
