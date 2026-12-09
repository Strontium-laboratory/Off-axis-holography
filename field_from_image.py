from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import scipy
import numpy.fft as fft
import matplotlib.animation as animation


def field_from_image(image):
    image = image.astype(np.float32)
    ny, nx = image.shape
    img_center = np.asarray((ny//2, nx//2))
    
    mask_radius = int((np.sqrt(17)-1)*ny/16)
    mask_center = np.asarray((0,int(ny - mask_radius)))
    
    mask = np.zeros_like(image)
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    mask[(X - img_center[1])**2 + (Y - img_center[0])**2 <= mask_radius**2] = 1
    fft_image = np.fft.fftshift(np.fft.fft2(image))
    fft_image_rolled = np.roll(fft_image, int(mask_center[0]-img_center[0]), axis=1)
    fft_image_rolled = np.roll(fft_image_rolled, int(mask_center[1]-img_center[1]), axis=0)
    
    masked_fft = fft_image_rolled*mask
    masked_fft = masked_fft[ny//2-mask_radius:ny//2+mask_radius, nx//2-mask_radius:nx//2+mask_radius]
    
    crop_slice_y = slice(ny//2 - mask_radius, ny//2 + mask_radius)
    crop_slice_x = slice(nx//2 - mask_radius, nx//2 + mask_radius)
    
    E_0 = np.fft.ifft2(np.fft.ifftshift(masked_fft))
    
    ny_E0, nx_E0 = E_0.shape
    intensity = np.abs(E_0)**2
    phase = np.angle(E_0)
    
    fig, axs = plt.subplots(1, 5, figsize=(18,6))
    divider0 = make_axes_locatable(axs[0])
    cax0 = divider0.append_axes("right", size="5%", pad=0.05)
    im0 = axs[0].imshow(image, cmap='viridis',
                norm=colors.Normalize(vmin=0, vmax=255))
    fig.colorbar(im0, cax=cax0)
    axs[0].set_title("Input")

    divider1 = make_axes_locatable(axs[1])
    cax1 = divider1.append_axes("right", size="5%", pad=0.05)
    im1 = axs[1].imshow(np.log10(np.maximum(np.abs(fft_image), 1e-12)), cmap='viridis',norm=colors.Normalize(vmin=3, vmax=6))
    fig.colorbar(im1, cax=cax1)
    circle1 = plt.Circle(mask_center, mask_radius, color='b', fill=False)
    plt.gca().add_patch(circle1)
    circle2 = plt.Circle(mask_center, mask_radius/10, color='b', fill=False, linewidth=0.5)
    plt.gca().add_patch(circle2)
    axs[1].set_title("FFT magnitude (log scale)")
    
    divider2 = make_axes_locatable(axs[2])
    cax2 = divider2.append_axes("right", size="5%", pad=0.05)
    im2 = axs[2].imshow(np.log10(np.maximum(np.abs(masked_fft), 1e-12)), cmap='viridis',norm=colors.Normalize(vmin=3, vmax=6))
    fig.colorbar(im2, cax=cax2)
    axs[2].set_title("Masked and shifted FFT magnitude (log scale)")
    
    divider3 = make_axes_locatable(axs[3])
    cax3 = divider3.append_axes("right", size="5%", pad=0.05)
    im3 = axs[3].imshow(abs(E_0)**2, cmap='viridis',
                norm=colors.Normalize(vmin=0, vmax=np.max(abs(E_0)**2)))
    fig.colorbar(im3, cax=cax3)
    axs[3].set_title("E-field intensity")
    
    divider4 = make_axes_locatable(axs[4])
    cax4 = divider4.append_axes("right", size="5%", pad=0.05)
    im4 = axs[4].imshow(np.angle(E_0), interpolation='none', cmap='twilight',
                norm=colors.Normalize(vmin=-np.pi, vmax=np.pi))
    fig.colorbar(im4, cax=cax4)
    axs[4].set_title("E-field phase")
