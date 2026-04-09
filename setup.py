"""
Setup script for SomnolentLLM.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Чтение README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

# Чтение requirements
requirements = []
req_path = this_directory / "requirements.txt"
if req_path.exists():
    with open(req_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                # Удаление комментариев
                line = line.split("#")[0].strip()
                if line:
                    requirements.append(line)

setup(
    name="somnolent-llm",
    version="3.0.0",
    author="SomnolentLLM Team",
    author_email="somnolent@example.com",
    description="SomnolentLLM для Qwen3.5 (2B/4B) с эмбриогенезом",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/somnolent-llm",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
            "mypy>=1.5.0",
        ],
        "quantization": [
            "bitsandbytes>=0.41.0",
        ],
        "performance": [
            "flash-attn>=2.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "somnolent-train=somnolent_llm.examples.train_local:main",
            "somnolent-birth=somnolent_llm.examples.birth_example:main",
        ],
    },
)
