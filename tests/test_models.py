import copy
import torch
import pytest
from pymatgen.core import Structure
from matdecision.models.decision_backbone import load_decision, tokenize_batch, encode_prompt, TinyTokenizer
from matdecision.models.fusion import MaterialDecision
from matdecision.models.gnn import CGTNetAdapter
from matdecision.data.graphs import graph_batch


def make_model(mode,task):
    decision=load_decision(dict(family='tiny_test',hidden_size=16,frozen=mode=='f2'),task['classes'])
    gnn=None if mode=='pure' else CGTNetAdapter(dict(hidden_dim=16,num_layers=1,num_heads=4,num_radial=8,cutoff=4.5))
    if gnn is not None: gnn.requires_grad_(False)
    return MaterialDecision(decision,mode,gnn,2,4,16)


def test_no_silent_truncation(task):
    with pytest.raises(ValueError,match='budget'):
        encode_prompt(TinyTokenizer(),'a'*600,task['question'],task['classes'],512)


@pytest.mark.parametrize('mode',['pure','f1','f2'])
def test_probabilities_gradients_and_padding(mode,row,task):
    torch.manual_seed(1)
    model=make_model(mode,task)
    batch=dict(tokens=tokenize_batch(model.decision.tokenizer,['NaCl','longer material state'],task,512))
    if mode!='pure': batch['graph']=graph_batch([row,row],cutoff=4.5)
    model.eval()
    logits=model(batch)
    one=dict(tokens=tokenize_batch(model.decision.tokenizer,['NaCl'],task,512))
    if mode!='pure': one['graph']=graph_batch([row],cutoff=4.5)
    torch.testing.assert_close(logits[0],model(one)[0],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(logits.softmax(-1).sum(-1),torch.ones(2))
    torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters() if p.requires_grad)
    if mode=='f2':
        assert model.projector.project[1].weight.grad.abs().sum()>0
        assert all(p.grad is None for p in model.decision.parameters())
    if mode=='pure':
        assert model.gnn is None
        assert not any('gnn' in n for n,_ in model.named_parameters())


@pytest.mark.parametrize('mode',['f1','f2'])
def test_graph_symmetries(mode,row,task):
    model=make_model(mode,task).eval()
    original=Structure.from_dict(row['structure'])
    variants=[]
    # Permutation, periodic translation, Cartesian rotation, equivalent supercell.
    variants.append(Structure(original.lattice, original.species[::-1],original.frac_coords[::-1]))
    shifted=original.copy(); shifted.translate_sites(range(len(shifted)),[.17,.2,.31],frac_coords=True,to_unit_cell=True); variants.append(shifted)
    rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]]).numpy()
    variants.append(Structure(original.lattice.matrix@rotation,original.species,original.frac_coords))
    supercell=original.copy(); supercell.make_supercell([2,1,1]); variants.append(supercell)
    def output(s):
        return model(dict(tokens=tokenize_batch(model.decision.tokenizer,['fixed composition'],task,512),graph=graph_batch([dict(structure=s.as_dict())],cutoff=4.5)))
    expected=output(original)
    for variant in variants:
        torch.testing.assert_close(output(variant),expected,atol=2e-5,rtol=2e-5)


def test_label_readout_mapping(task):
    model=load_decision(dict(family='tiny_test'),task['classes'])
    tokens=tokenize_batch(model.tokenizer,['NaCl'],task,512)
    hidden=model.hidden(tokens)
    expected=hidden@model.label_weights.T
    torch.testing.assert_close(model(tokens),expected)
    model.label_weights=model.label_weights.flip(0)
    torch.testing.assert_close(model(tokens),expected.flip(1))
