# PSB-DSN —— OCT Denoising Demo


This folder provides a minimal example for running inference of our proposed
OCT denoising method. The package includes only the inference script, pretrained
model weights, and a sample image for demonstration.


## Contents

- `infer_psb_dsn.py` – inference script
- `model_weight/model1.pt` – first-stage pretrained model
- `model_weight/model2.pt` – second-stage pretrained model
- `data/sample.BMP` – sample OCT input image


## Requirements

- Python 3.8+
- PyTorch
- OpenCV
- NumPy
- ONNX Runtime


Install dependencies via:
```bash
pip install opencv-python numpy torch onnxruntime
```


## Usage

Simply run the inference script:
```bash
python infer_psb_dsn.py
```

The script will:

1.Load the pretrained models (model1.pt and model2.pt)

2.Load the sample image (sample.BMP)

3.Preprocess the input using pixel shuffle–based reshaping

4.Perform two-stage denoising

5.Display the results using OpenCV


## Notes

- Input images must be grayscale.
- Ensure input image size is compatible with the models.
- The output images are returned as NumPy arrays with shape (height, width, 1)


## References

- ONNX Runtime: https://onnxruntime.ai/
- PyTorch: https://pytorch.org/
- OpenCV: https://opencv.org/
