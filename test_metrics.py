import numpy as np
from skimage import data, transform
from harness.metrics import bit_accuracy, psnr, ssim

rng = np.random.default_rng(0)

# bit_accuracy sanity
a = np.array([0,1,1,0,1], np.uint8)
print("bit_accuracy identical :", bit_accuracy(a, a))                 # 1.0
print("bit_accuracy 1 flip    :", bit_accuracy(a, np.array([1,1,1,0,1],np.uint8)))  # 0.8

# psnr/ssim on identical 
img = np.clip(transform.resize(data.astronaut(),(256,256),preserve_range=True),0,255).astype(np.uint8)
print("psnr identical         :", psnr(img, img))                    # inf
print("ssim identical         :", ssim(img, img))                    # 1.0


mse_target = 40.0  # per-pixel squared error target
noise = rng.normal(0, np.sqrt(mse_target), img.shape)
corrupt_noise = np.clip(img + noise, 0, 255).astype(np.uint8)

corrupt_struct = img.astype(float).copy()

# dump all the error budget into one visible patch
patch = int(np.sqrt(mse_target * img.size / (3*40*40))) 
corrupt_struct[100:140, 100:140] += 60                  
corrupt_struct = np.clip(corrupt_struct, 0, 255).astype(np.uint8)

print("\nsame-ish energy, different structure:")
print(f"  scattered noise  : PSNR={psnr(img,corrupt_noise):5.1f} dB  SSIM={ssim(img,corrupt_noise):.3f}")
print(f"  structured block : PSNR={psnr(img,corrupt_struct):5.1f} dB  SSIM={ssim(img,corrupt_struct):.3f}")