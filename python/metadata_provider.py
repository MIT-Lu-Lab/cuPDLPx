import os

CUDA_COMPONENTS = "cudart,cublas,cusparse,nvjitlink"


def dynamic_metadata(settings, project):
    dependencies = ["numpy>=1.21", "scipy>=1.8"]
    wheel_cuda = os.environ.get("CUPDLPX_WHEEL_CUDA")
    if wheel_cuda:
        major = int(wheel_cuda.split(".")[0])
        dependencies.append(f"cuda-toolkit[{CUDA_COMPONENTS}]>={major}.0,<{major + 1}")
    return {
        "dependencies": dependencies,
        "optional-dependencies": {
            "cu12": [f"cupdlpx-cu12=={project['version']}"],
            "test": ["pytest>=8", "pytest-cov>=4", "numpy", "scipy"],
        },
    }


def dynamic_wheel(settings):
    return {"dependencies": True}
