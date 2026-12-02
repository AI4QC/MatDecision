"""Real Transformers hybrid architecture with random tiny weights; no downloads."""
import torch
import pytest
from matdecision.models.decision_backbone import DecisionBackbone, TinyTokenizer, tokenize_batch


def test_hybrid_qwen_lora_and_frozen_connector_gradient(task):
    transformers=pytest.importorskip('transformers')
    peft=pytest.importorskip('peft')
    config=transformers.Qwen3_5TextConfig(vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=1, linear_num_value_heads=2, layer_types=['linear_attention','full_attention'], rope_parameters={'rope_type':'default','rope_theta':10000.0,'partial_rotary_factor':0.5,'mrope_section':[2,1,1]})
    lm=transformers.Qwen3_5ForCausalLM(config)
    tokenizer=TinyTokenizer()
    ids=[tokenizer.encode('A')[0],tokenizer.encode('B')[0]]
    model=DecisionBackbone(lm.model,tokenizer,lm.lm_head.weight[ids],ids)
    model.requires_grad_(False)
    tokens=tokenize_batch(tokenizer,['NaCl','longer NaCl state'],task,512)
    prefix=torch.randn(2,4,32,requires_grad=True)
    output=model(tokens,prefix)
    torch.nn.functional.cross_entropy(output,torch.tensor([0,1])).backward()
    assert prefix.grad is not None and prefix.grad.abs().sum()>0
    assert all(p.grad is None for p in model.parameters())
    model.eval()
    one=tokenize_batch(tokenizer,['NaCl'],task,512)
    torch.testing.assert_close(model(tokens)[0],model(one)[0],rtol=1e-4,atol=1e-5)
    targets=['q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj']
    model.backbone=peft.get_peft_model(model.backbone,peft.LoraConfig(r=2,lora_alpha=4,target_modules=targets))
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    torch.nn.functional.cross_entropy(model(tokens),torch.tensor([0,1])).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if 'lora_' in n)
