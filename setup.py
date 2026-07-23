from setuptools import setup, find_packages

setup(
    name='chat-model',
    version='0.1.0',
    description='A simple language chat model for understanding LLM and distillation principles',
    packages=find_packages('src'),
    package_dir={'': 'src'},
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.24.0',
        'tqdm>=4.65.0',
    ],
    python_requires='>=3.8',
)