import torch
from torch import nn
from gutmim.modeling import GutMIMModel

class Probe(GutMIMModel):
    def __init__(self):
        nn.Module.__init__(self)
    def forward(self, inputs):
        self.seen=inputs['abund_vals'].clone()
        return {'abundance_prediction':torch.zeros_like(self.seen)}

def test_visible_centering_and_reference_restoration():
    model=Probe().eval()
    abundance=torch.tensor([[-2.,0.,2.,0.]])
    inputs={'input_mask':torch.tensor([[True,True,True,False]]),'abund_vals':abundance}
    mask=torch.tensor([[True,False,False,False]])
    result=model.reconstruct(inputs,abundance_mask=mask)
    assert torch.equal(model.seen,torch.tensor([[0.,-1.,1.,0.]]))
    assert torch.equal(result['abundance_clr'],torch.tensor([1.]))
    assert torch.equal(abundance,torch.tensor([[-2.,0.,2.,0.]]))

def test_all_masked_sample_is_rejected():
    model=Probe().eval()
    inputs={'input_mask':torch.tensor([[True,True]]),'abund_vals':torch.tensor([[-1.,1.]])}
    try:model.reconstruct(inputs,abundance_mask=inputs['input_mask'])
    except ValueError as error:assert 'visible token' in str(error)
    else:raise AssertionError('all-masked abundance was accepted')

import unittest

class ReconstructionTests(unittest.TestCase):
    def test_centering(self): test_visible_centering_and_reference_restoration()
    def test_visible_context_required(self): test_all_masked_sample_is_rejected()

if __name__=='__main__':
    test_visible_centering_and_reference_restoration();test_all_masked_sample_is_rejected();print('visible_centering_and_reconstruction_checks=passed')
