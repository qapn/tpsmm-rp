FROM madiator2011/better-pytorch:cuda12.4-torch2.6.0

RUN apt-get update && apt-get install -y cmake ffmpeg libgl1-mesa-glx libglib2.0-0 git && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model.git /tpsmm

RUN pip install pyyaml scipy scikit-image imageio imageio-ffmpeg \
    face-alignment tqdm runpod gdown --no-cache-dir

RUN mkdir -p /tpsmm/checkpoints && \
    gdown --folder "https://drive.google.com/drive/folders/1pNDo1ODQIb5HVObRtCmubqJikmR7VVLT" \
    -O /tpsmm/checkpoints/ && \
    mv /tpsmm/checkpoints/Thin-Plate-Spline-Motion-Model/ted.pth.tar /tpsmm/checkpoints/ted.pth.tar && \
    rm -rf /tpsmm/checkpoints/Thin-Plate-Spline-Motion-Model

COPY handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
