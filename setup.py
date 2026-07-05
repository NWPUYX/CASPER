from setuptools import setup, find_packages

setup(
    name="casper",
    version="0.1.0",
    description="Causal Anti-interference Structured Perception and Event Reasoning",
    packages=find_packages("src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.21.0",
        "opencv-python>=4.5.0",
        "pyyaml>=5.4",
        "tqdm>=4.60",
    ],
)
