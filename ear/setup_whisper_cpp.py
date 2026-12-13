"""Reproducible local CPU build; run on the target PC/Pi, not a cloud service."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess

ROOT=Path(__file__).resolve().parent
COMMIT='197887742188b0ca0368e350b6815e57a80e1375'
MODEL_SHA256='be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21'


def run(*args):subprocess.run([str(arg) for arg in args],check=True)


def main():
    source=ROOT/'vendor/whisper.cpp';model_dir=ROOT/'models';model=model_dir/'ggml-tiny.bin'
    if not source.exists():
        source.mkdir(parents=True)
        run('git','init',source)
        run('git','-C',source,'remote','add','origin','https://github.com/ggml-org/whisper.cpp.git')
        run('git','-C',source,'fetch','--depth','1','origin',COMMIT)
        run('git','-C',source,'checkout','--detach','FETCH_HEAD')
    actual=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if actual!=COMMIT:raise ValueError('Existing whisper.cpp checkout differs; preserve it and choose the pinned source explicitly')
    flags=['-DCMAKE_BUILD_TYPE=Release','-DGGML_CUDA=OFF','-DGGML_NATIVE=ON',
           '-DWHISPER_BUILD_TESTS=OFF','-DWHISPER_BUILD_SERVER=OFF','-DWHISPER_CURL=OFF']
    run('cmake','-S',source,'-B',source/'build',*flags)
    run('cmake','--build',source/'build','--target','whisper-cli','-j','4')
    model_dir.mkdir(exist_ok=True)
    if not model.exists():run('bash',source/'models/download-ggml-model.sh','tiny',model_dir)
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    if digest!=MODEL_SHA256:raise ValueError('Local tiny model checksum differs; do not silently use it')
    binary=source/'build/bin/whisper-cli'
    manifest={'source':'https://github.com/ggml-org/whisper.cpp','commit':COMMIT,'cpu_only':True,'architecture':platform.machine(),
              'model':'tiny multilingual','model_sha256':digest,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
              'cmake_flags':flags,'target_note':'CPU-specific build: rebuild on each target CPU, including a different Pi generation; keep matching shared libraries.'}
    (ROOT/'build_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
