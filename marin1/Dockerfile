ARG BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

WORKDIR /workspace/marin1
COPY . /workspace/marin1
RUN python -m pip install --no-deps --no-build-isolation -e /workspace/marin1

ENV PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1

CMD ["bash"]
