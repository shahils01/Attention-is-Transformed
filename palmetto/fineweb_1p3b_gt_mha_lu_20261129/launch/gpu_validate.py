"""Allocation-local BF16 correctness gate for the fused LU query kernel and full-size LU attention."""
import argparse
import copy
import json
from pathlib import Path
import torch
from lgma.lu_attention import LieGeneratedMetricAttention
from lgma.lu_kernel import fused_lu_queries

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
assert torch.cuda.is_available()
torch.manual_seed(719)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def layer(fuse):
    # One full-size 1.3B layer: width 2048, 16 heads of 128 in 4 bases, far from identity.
    return LieGeneratedMetricAttention(d_model=2048,num_heads=16,head_dim=128,num_generators=0,causal=True,
        base_dim=128,value_dim=128,metric_mode='lu',value_transform='none',num_base_heads=4,
        sdpa_gqa_mode='native',lu_init_scale=0.3,fuse_lu_queries=fuse).cuda().train()

model=layer(True)
reference=layer(False)
reference.load_state_dict(model.state_dict())
# The fused Triton kernel must actually run; a silent fallback would change speed, not correctness.
q_base=torch.randn(2,4,64,128,device='cuda',dtype=torch.bfloat16)
assert fused_lu_queries(q_base,model._compute_lu_nonanchor_metrics().to(torch.bfloat16)) is not None
x=torch.randn(2,512,2048,device='cuda',requires_grad=True)
xref=x.detach().clone().requires_grad_()
weight=torch.randn(2,512,2048,device='cuda')
with torch.autocast('cuda',dtype=torch.bfloat16):
    output=model(x)
loss=(output.float()*weight).sum()/output.numel()
loss.backward()
reference=reference.double()
expected=reference(xref.double())
((expected*weight.double()).sum()/expected.numel()).backward()
scale=expected.abs().max()
assert torch.isfinite(output).all()
output_error=float((output.double()-expected).abs().max()/scale)
assert output_error<0.03,output_error
input_error=float((x.grad.double()-xref.grad).norm()/xref.grad.norm())
assert input_error<0.08,input_error
relative_grad_errors={}
for (name,p),(other,q) in zip(model.named_parameters(),reference.named_parameters()):
    assert name==other and p.grad is not None and torch.isfinite(p.grad).all(),name
    error=float((p.grad.double()-q.grad).norm()/q.grad.norm().clamp_min(1e-12))
    assert error<0.08,(name,error)
    relative_grad_errors[name]=error
record={'passed':True,'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),
        'fused_lu_kernel_active':True,'bf16_forward_backward_finite':True,
        'max_relative_output_error_vs_fp64':output_error,'input_gradient_relative_error':input_error,
        'parameter_relative_gradient_errors':relative_grad_errors}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record),flush=True)
