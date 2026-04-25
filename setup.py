from setuptools import find_packages, setup

setup(
    name="object-person-detection",
    version="2.2.0",
    description="YOLO v3 object & person detection (JNTUK Bachelor's project, 2020-2026)",
    author="Supriya Adapa",
    python_requires=">=3.8",
    packages=find_packages(exclude=["tests", "tests.*"]),
    install_requires=[
        "opencv-python>=4.5.0,<5.0.0",
        "numpy>=1.21.0",
        "flask>=2.2.0",
    ],
    entry_points={
        "console_scripts": [
            "yolo-detect=scripts.detect_cli:main",
        ],
    },
)
