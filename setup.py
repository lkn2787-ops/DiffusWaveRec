"""Setup script for the diffwave package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="diffwave",
    version="1.0.0",
    author="DiffusionWaveRec Contributors",
    description="Weakly-supervised PMT waveform simulation and reconstruction via bidirectional conditional diffusion networks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/diffwave",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "tensorflow>=2.11",
        "numpy>=1.21",
        "scipy>=1.7",
        "matplotlib>=3.5",
        "scikit-learn>=1.0",
        "seaborn>=0.12",
        "opencv-python>=4.5",
        "h5py>=3.7",
    ],
)
