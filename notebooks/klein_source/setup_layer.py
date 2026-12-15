
"""Private dependency layer. Never install into the notebook kernel."""
import os,sys,subprocess,tempfile,hashlib,shutil
from pathlib import Path
pins='lpips==0.1.4 diffusers==0.38.0 transformers==4.57.3 huggingface-hub==0.36.0 tokenizers==0.22.1 accelerate==1.12.0 safetensors==0.6.2 einops==0.8.1 httpx==0.28.1 httpcore==1.0.9 anyio==4.11.0 h11==0.16.0 sniffio==1.3.1'.split()
def setup(src,device):
    base=Path('/tmp')/('klein_guide_'+hashlib.sha256(str((pins,sys.version,sys.executable)).encode()).hexdigest()[:12])
    if not (base/'READY').exists():
        temp=Path(tempfile.mkdtemp(prefix='klein_install_'))
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-deps',
                        '--no-cache-dir','--only-binary=:all:','--target',str(temp),*pins],check=True)
        # Surface the installed GPU stack and scientific packages in a clean -S worker.
        # Do not import optional Kaggle packages (e.g. incompatible PEFT/torchao).
        allowed=set("""torch torchgen functorch torchvision torchaudio triton nvidia cuda nvidia_cudnn_cu12
            numpy scipy PIL pillow pillow.libs torchvision.libs numpy.libs scipy.libs regex yaml pyyaml
            packaging typing_extensions requests tqdm psutil fsspec filelock sympy mpmath jinja2 markupsafe
            networkx setuptools pkg_resources certifi idna urllib3 charset_normalizer importlib_metadata
            zipp six dateutil python_dateutil attrs attr wheel threadpoolctl typing_inspection
            importlib_resources platformdirs optree _distutils_hack""".lower().split())
        for root in map(Path,sys.path):
            if root.name not in ('site-packages','dist-packages') or not root.is_dir():continue
            for p in root.iterdir():
                name=p.name.lower().split('-')[0].removesuffix('.py')
                if name in allowed and not (temp/p.name).exists():(temp/p.name).symlink_to(p)
        temp.rename(base)
        (base/'READY').touch()
    env=dict(os.environ,PYTHONPATH=str(base)+os.pathsep+str(src),USE_TORCH='1',USE_TF='0',USE_FLAX='0',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_DOWNLOAD_TIMEOUT='180',HF_HUB_DISABLE_XET='1',
             XFORMERS_DISABLED='1',PYTHONNOUSERSITE='1')
    env.pop('FORCE_TF_AVAILABLE',None)
    cmd=[sys.executable,'-S','-u']

    test="""import torch, torchvision, lpips, diffusers, transformers, klein
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
from transformers import Qwen3ForCausalLM, Qwen2TokenizerFast
print('Torch',torch.__version__,'Diffusers',diffusers.__version__,'Transformers',transformers.__version__)
"""
    if device=='cuda':
        test+="assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=7, 'Select GPU T4 or newer'; print(torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')"
    subprocess.run(cmd+['-c',test],env=env,cwd=src,check=True)
    return cmd,env
