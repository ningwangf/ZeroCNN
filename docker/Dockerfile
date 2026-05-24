FROM nvcr.io/nvidia/tensorflow:24.09-tf2-py3

WORKDIR /workspace/ZeroCNN

# Minimal runtime deps used by scripts/notebooks
RUN pip install --no-cache-dir \
    matplotlib==3.10.6 \
    pandas==2.3.3 \
    scikit-image==0.25.2

ENV PYTHONUNBUFFERED=1

CMD ["bash"]
