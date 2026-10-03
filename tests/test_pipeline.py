import copy
import numpy as np
import pytest
import torch
from conftest import tiny_config
from matdecision.train import run
from matdecision.runtime import load_checkpoint, load_dataset, loader, infer, build_model
from matdecision.evaluate import evaluate
from matdecision.io import read_json, write_json
from matdecision.metrics import probabilities, classification_metrics
from matdecision.calibrate import fit_temperature


@pytest.mark.parametrize('mode',['pure','gnn','f1','f2'])
def test_train_save_reload_calibrate(dataset,tmp_path,mode):
    config=tiny_config(dataset,mode)
    output=tmp_path/mode
    model,saved=run(config,output)
    partitions,task,_=load_dataset(config)
    first=infer(model,loader(partitions['test'],model,config,task),'cpu')[2]
    restored,_=load_checkpoint(output/'best.pt')
    second=infer(restored,loader(partitions['test'],restored,config,task),'cpu')[2]
    np.testing.assert_allclose(first,second,atol=1e-7)
    summary=evaluate(output/'best.pt',tmp_path/(mode+'-eval'))
    assert np.isfinite(summary['test']['calibrated']['nll'])
    cal=read_json(tmp_path/(mode+'-eval')/'calibration.json')
    assert cal['fitted_partition']=='cal' and cal['n_calibration']==4
    assert read_json(output/'history.json')[-1]['optimizer_steps']==4
    with pytest.raises(FileExistsError): run(config,output)


def test_task_without_target_kind_saves_checkpoint(dataset,tmp_path):
    task=read_json(dataset/'task.json')
    del task['target_kind']
    write_json(dataset/'task.json',task)
    config=tiny_config(dataset)
    config['train']['max_steps']=1
    run(config,tmp_path/'default-kind')
    assert (tmp_path/'default-kind'/'best.pt').is_file()


def test_prediction_fields_same_with_and_without_labels():
    from matdecision.calibrate import TemperatureCalibrator
    from matdecision.core.config import task_adapter
    objective=task_adapter(dict(id='t',question='Metal?',classes=['no','yes']))
    calibrator=TemperatureCalibrator()
    calibrator.temperature=2.0
    z=[[2.0,0.0]]
    unlabelled=objective.prediction_records(['a'],z,calibrator)[0]
    labelled=objective.prediction_records(['a'],z,calibrator,labels=[0])[0]
    for key in ('probabilities','calibrated_probabilities','prediction'):
        assert unlabelled[key]==labelled[key]
    np.testing.assert_allclose(unlabelled['probabilities'],probabilities(z)[0])
    np.testing.assert_allclose(unlabelled['calibrated_probabilities'],probabilities(z,2.0)[0])


def test_gnn_fold_warmstart_and_mismatch(dataset,tmp_path):
    config=tiny_config(dataset,'gnn')
    run(config,tmp_path/'gnn')
    fusion=tiny_config(dataset,'f1')
    fusion['graph']['checkpoint']=str(tmp_path/'gnn'/'best.pt')
    _,task,metadata=load_dataset(fusion)
    model=build_model(fusion,task,metadata)
    assert all(not p.requires_grad for p in model.gnn.parameters())
    metadata['split_hash']='wrong'
    with pytest.raises(ValueError,match='mismatch'): build_model(fusion,task,metadata)


def test_calibration_and_metric_definitions():
    z=np.array([[12.,0.],[12.,0.],[0.,12.],[0.,12.]])
    y=np.array([0,1,0,1])
    t=fit_temperature(z,y)
    assert t>1
    a=classification_metrics(y,probabilities(z))
    b=classification_metrics(y,probabilities(z,t))
    assert b['nll']<a['nll']
    p=np.array([[.5,.5],[.5,.5]])
    result=classification_metrics([0,1],p)
    assert result['brier']==.5
    assert len(result['risk_coverage'])==1


def test_bounded_pilot_and_zero_shot(dataset,tmp_path):
    config=tiny_config(dataset)
    config['train']['max_steps']=1
    run(config,tmp_path/'pilot')
    assert read_json(tmp_path/'pilot/training_profile.json')['optimizer_steps']==1
    config['train']['epochs']=0
    config['decision']['frozen']=True
    run(config,tmp_path/'zero')
    assert read_json(tmp_path/'zero/training_profile.json')['optimizer_steps']==0
