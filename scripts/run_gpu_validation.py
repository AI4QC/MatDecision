"""One Slurm allocation validates one model; pretrained model downloads happen beforehand."""
import argparse
import gc
import os
import platform
import subprocess
import time
from pathlib import Path
import torch
from matdecision.io import write_json, file_hash
from matdecision.runtime import load_config
from matdecision.train import run
from matdecision.evaluate import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('This validation requires a Slurm GPU allocation')
    config = load_config(args.config)
    output = Path(args.output)
    hardware = dict(job_id=os.environ['SLURM_JOB_ID'], host=platform.node(), torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), total_memory_bytes=torch.cuda.get_device_properties(0).total_memory, bf16_supported=torch.cuda.is_bf16_supported(), config_sha256=file_hash(args.config))
    print(hardware, flush=True)
    start = time.perf_counter()
    model, saved = run(config, output)
    del model, saved
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(output/'best.pt', output/'evaluation', 'cuda:0')
    hardware.update(elapsed_seconds=time.perf_counter()-start, completed=True, scope='real checkpoint and real small Matbench subset; bounded optimizer steps, checkpoint reload, cal/test inference; not converged benchmark')
    write_json(output/'gpu_validation.json', hardware)
    print(hardware, flush=True)


if __name__ == '__main__':
    main()
