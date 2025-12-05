import torch
import cv2
import numpy as np
import onnxruntime as ort


def resdfor(input_img, stride=2):
    input_tensor = torch.from_numpy(input_img)
    i_n, i_c, i_h, i_w = input_tensor.shape
    shuffle_img = torch.nn.functional.pixel_unshuffle(input_tensor, stride)
    fused_tensor = torch.zeros_like(input_tensor)
    for i_b in range(shuffle_img.shape[1]):
        bf_img = shuffle_img[:, i_b, :, :]
        out_channel = i_b // stride**2
        patch_num = i_b % stride**2
        row = patch_num // stride
        col = patch_num % stride
        ix = col * i_h//stride
        iy = row * i_w//stride
        fused_tensor[:, out_channel, ix:ix + i_h//stride, iy:iy + i_w//stride] = bf_img
    fused_img = fused_tensor.numpy()
    return fused_img


def resdback(input_img, stride=2):
    input_tensor = torch.from_numpy(input_img)
    i_n, i_c, i_h, i_w = input_tensor.shape
    num = stride**2
    bf_img = torch.zeros((i_n, i_c * num, i_h//stride, i_w//stride))
    for i_b in range(bf_img.shape[1]):
        out_channel = i_b // stride ** 2
        patch_num = i_b % stride ** 2
        row = patch_num // stride
        col = patch_num % stride
        ix = col * i_h//stride
        iy = row * i_w//stride
        bf_img[:, i_b, :, :] = input_tensor[:, out_channel, ix:ix + i_h//stride, iy:iy + i_w//stride]
    shuffle_img = torch.nn.functional.pixel_shuffle(bf_img, stride).numpy()
    return shuffle_img


class OctDenoise:
    def __init__(self, model_path1, model_path2):
        self.session1 = ort.InferenceSession(model_path1)
        self.input_name1 = self.session1.get_inputs()[0].name
        self.output_name1 = self.session1.get_outputs()[0].name

        self.session2 = ort.InferenceSession(model_path2)
        self.input_name2 = self.session2.get_inputs()[0].name
        self.output_name2 = self.session2.get_outputs()[0].name

    def run(self, input_image):
        try:
            h, w = input_image.shape[:2]
            norm_img = (input_image/255).reshape(1, 1, h, w).astype(np.float32)
            netin1 = resdfor(norm_img)
            pre_imgs = self.session1.run([self.output_name1], {self.input_name1: netin1})
            output_img1 = resdback(pre_imgs[0])
            output_img2 = self.session2.run([self.output_name2], {self.input_name2: output_img1})
            return output_img1.reshape(1024, 512, 1), output_img2[0].reshape(1024, 512, 1)

        except Exception as e:
            print(f"An error occurred: {str(e)}")
            return None, None  # 返回 None 表示失败


if __name__ == '__main__':
    onnx_path1 = r"D:\python project\PSB-DSN\model_weight\model1.onnx"
    onnx_path2 = r"D:\python project\PSB-DSN\model_weight\model2.onnx"
    od = OctDenoise(onnx_path1, onnx_path2)
    image = cv2.imread('./data/sample.BMP', 0)
    out_img1, out_img2 = od.run(image)
    cv2.imshow('input', image)
    cv2.imshow('output1', out_img1)
    cv2.imshow('output2', out_img2)
    cv2.waitKey()
