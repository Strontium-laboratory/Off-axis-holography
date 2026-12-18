from fileinput import filename

from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import scipy
import numpy.fft as fft
import matplotlib.animation as animation
from PIL import Image
import subprocess
import os
import io

def grab_image():
    env_dir = r"C:\Users\PC1 SrLab\anaconda3\envs\flycam"
    script  = r"C:\Experiments\Sr1 Data\codes\Off-axis-holography\grab_image_from_Chameleon.py"

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([
        env_dir,
        env_dir + r"\Library\mingw-w64\bin",
        env_dir + r"\Library\usr\bin",
        env_dir + r"\Library\bin",
        env_dir + r"\Scripts",
        r"C:\Program Files\Point Grey Research\FlyCapture2\bin64",
        env["PATH"],
    ])

    r = subprocess.run([env_dir + r"\python.exe", script],
                       env=env, capture_output=True)   # bytes, not text
    if r.returncode != 0:
        raise RuntimeError("Camera capture failed:\n" + r.stderr.decode(errors="replace"))

    return np.load(io.BytesIO(r.stdout))


def field_from_image_live():

    image = grab_image()
    image = image.astype(np.float32)
    ny, nx = image.shape
    img_center = np.asarray((ny//2, nx//2))
    
    mask_radius = int((np.sqrt(17)-1)*ny/16)
    mask_center = np.asarray((int(mask_radius), 0))
    circle_center = np.asarray((nx, ny-int(mask_radius)))
    
    mask = np.zeros_like(image)
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    mask[(X - img_center[1])**2 + (Y - img_center[0])**2 <= mask_radius**2] = 1
    fft_image = np.fft.fftshift(np.fft.fft2(image))
    
    fft_image_rolled = np.roll(fft_image, int(mask_center[1]-img_center[1]), axis=1)
    fft_image_rolled = np.roll(fft_image_rolled, int(mask_center[0]-img_center[0]), axis=0)
    
    masked_fft = fft_image_rolled*mask
    masked_fft = masked_fft[ny//2-mask_radius:ny//2+mask_radius, nx//2-mask_radius:nx//2+mask_radius]
    
    crop_slice_y = slice(ny//2 - mask_radius, ny//2 + mask_radius)
    crop_slice_x = slice(nx//2 - mask_radius, nx//2 + mask_radius)
    
    E_0 = np.fft.ifft2(np.fft.ifftshift(masked_fft))
    
    ny_fft, nx_fft = masked_fft.shape
    
    fig, axs = plt.subplots(2, 3, figsize=(18,12))
    divider0 = make_axes_locatable(axs[0, 0])
    cax0 = divider0.append_axes("right", size="5%", pad=0.05)
    im0 = axs[0, 0].imshow(image, cmap='viridis',
                norm=colors.Normalize(vmin=0, vmax=65535))
    fig.colorbar(im0, cax=cax0)
    axs[0, 0].set_title("Input")

    divider1 = make_axes_locatable(axs[0, 1])
    cax1 = divider1.append_axes("right", size="5%", pad=0.05)
    mag = np.log10(np.maximum(np.abs(fft_image), 1e-12))
    vmin, vmax = np.percentile(mag, [50, 99.9])   # ajuste esses valores

    im1 = axs[0, 1].imshow(mag, cmap='viridis',
                    norm=colors.Normalize(vmin=vmin, vmax=vmax))
    
    fig.colorbar(im1, cax=cax1)
    circle1 = plt.Circle(circle_center, mask_radius, color='w', fill=False, linewidth=1)
    axs[0, 1].add_patch(circle1)
    circle2 = plt.Circle(circle_center, mask_radius/10, color='w', fill=False, linewidth=1)
    axs[0, 1].add_patch(circle2)
    axs[0, 1].set_title("FFT magnitude (log scale)")
    
    divider2 = make_axes_locatable(axs[1, 0])
    cax2 = divider2.append_axes("right", size="5%", pad=0.05)
    mag = np.log10(np.maximum(np.abs(fft_image), 1e-12))
    vmin, vmax = np.percentile(mag, [50, 99.9])   # ajuste esses valores
    im2 = axs[1, 0].imshow(np.log10(np.maximum(np.abs(masked_fft), 1e-12)), cmap='viridis',norm=colors.Normalize(vmin=vmin, vmax=vmax))
    fig.colorbar(im2, cax=cax2)
    circle3 = plt.Circle((ny_fft//2, nx_fft//2), ny_fft//20, color='w', fill=False, linewidth=1)
    axs[1, 0].add_patch(circle3)
    axs[1, 0].set_title("Masked and shifted FFT magnitude (log scale)")
    
    divider3 = make_axes_locatable(axs[1, 1])
    cax3 = divider3.append_axes("right", size="5%", pad=0.05)
    im3 = axs[1, 1].imshow(abs(E_0)**2, cmap='viridis',
                norm=colors.Normalize(vmin=0, vmax=np.max(abs(E_0)**2)))
    fig.colorbar(im3, cax=cax3)
    axs[1, 1].set_title("E-field intensity")
    
    divider4 = make_axes_locatable(axs[1, 2])
    cax4 = divider4.append_axes("right", size="5%", pad=0.05)
    im4 = axs[1, 2].imshow(np.angle(E_0), interpolation='none', cmap='twilight',
                norm=colors.Normalize(vmin=-np.pi, vmax=np.pi))
    fig.colorbar(im4, cax=cax4)
    axs[1, 2].set_title("E-field phase")

    def animate(i):
        """Animation function for the window
        Args:
            i (int): Counter from the animate function
        """
        image = grab_image()
        image = image.astype(np.float32)
            
        fft_image = np.fft.fftshift(np.fft.fft2(image))
            
        fft_image_rolled = np.roll(fft_image, int(mask_center[1]-img_center[1]), axis=1)
        fft_image_rolled = np.roll(fft_image_rolled, int(mask_center[0]-img_center[0]), axis=0)
            
        masked_fft = fft_image_rolled*mask
        masked_fft = masked_fft[ny//2-mask_radius:ny//2+mask_radius, nx//2-mask_radius:nx//2+mask_radius]
            
        E_0 = np.fft.ifft2(np.fft.ifftshift(masked_fft))
            
        intensity = np.abs(E_0)**2
        phase = np.angle(E_0)

        im0.set_data(image)
        im1.set_data(np.log10(np.maximum(np.abs(fft_image), 1e-12)))
        im2.set_data(np.log10(np.maximum(np.abs(masked_fft), 1e-12)))
        im3.set_data(abs(E_0)**2)
        im3.set_clim(0, np.nanmax(abs(E_0)**2))
        im4.set_data(np.angle(E_0))
        return im0, im1, im2, im3, im4
    anim = animation.FuncAnimation(fig, animate,
                                       interval=33)  # , blit=True)
    plt.tight_layout()
    plt.show(block=True)

def field_from_image_taken(image):

    image = image.astype(np.float32)
    ny, nx = image.shape
    img_center = np.asarray((ny//2, nx//2))
    
    mask_radius = int((np.sqrt(17)-1)*ny/16)
    mask_center = np.asarray((int(mask_radius), 0))
    circle_center = np.asarray((nx, ny-int(mask_radius)))
    
    mask = np.zeros_like(image)
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    mask[(X - img_center[1])**2 + (Y - img_center[0])**2 <= mask_radius**2] = 1
    fft_image = np.fft.fftshift(np.fft.fft2(image))
    
    fft_image_rolled = np.roll(fft_image, int(mask_center[1]-img_center[1]), axis=1)
    fft_image_rolled = np.roll(fft_image_rolled, int(mask_center[0]-img_center[0]), axis=0)
    
    masked_fft = fft_image_rolled*mask
    masked_fft = masked_fft[ny//2-mask_radius:ny//2+mask_radius, nx//2-mask_radius:nx//2+mask_radius]
    
    crop_slice_y = slice(ny//2 - mask_radius, ny//2 + mask_radius)
    crop_slice_x = slice(nx//2 - mask_radius, nx//2 + mask_radius)
    
    E_0 = np.fft.ifft2(np.fft.ifftshift(masked_fft))

    return E_0


def field_plot(initial_shot, final_shot, xmin, xmax, ymin, ymax, filefolder):
    # Makes the average of the optical density and phase from a series of images taken with the run manager sequence.
    # The images must be named as 'ShotX_Atoms.pgm' and 'ShotX_Probe.pgm', where X is the shot number.
    # Saves it in the folder 'Data\year\month\day\' as 'initial_shot-final_shot-OD.npy' and 'initial_shot-final_shot-phase.npy'.

    # initial_shot: first shot number
    # final_shot: last shot number
    # xmin, xmax, ymin, ymax: coordinates of the region of interest

    
    shot_vector = np.arange(initial_shot, final_shot+1)
    
    for shot in shot_vector:
        print('Processing shot', shot)
        filename_atoms = filefolder + 'Shot' + str(shot) + '_Atoms.pgm'
        with Image.open(filename_atoms) as image:
            image = np.array(image)
            image = image[ymin:ymax, xmin:xmax]  # Crop the image to the desired region
            E0_atoms = field_from_image_taken(image)
        filename_probe = filefolder + 'Shot' + str(shot) + '_Probe.pgm'    
        with Image.open(filename_probe) as image:
            image = np.array(image)
            image = image[ymin:ymax, xmin:xmax]  # Crop the image to the desired region
            E0_probe = field_from_image_taken(image)

        if shot == initial_shot:
            E0_atoms_average = E0_atoms
            intensity_atoms_average = np.abs(E0_atoms)**2
            intensity_probe_average = np.abs(E0_probe)**2
            E0_probe_average = E0_probe
            OD_average = np.log(np.abs(E0_probe)**2/np.abs(E0_atoms)**2)
            phase_average = np.angle(E0_atoms * np.conj(E0_probe))
            E0_product = E0_atoms * np.conj(E0_probe)
            E0_product_average = E0_product
            E0_product_crop = E0_product[0:ymin, :]
            ref = E0_product_crop.sum(axis=(0, 1), keepdims=True)
            E0_product_corrected = E0_product * np.exp(-1j * np.angle(ref))
            E0_product_average2 = E0_product_corrected
            E0_atoms_average = E0_atoms_average.astype(np.complex128)
            E0_probe_average = E0_probe_average.astype(np.complex128)
            E0_product_average = E0_product_average.astype(np.complex128)
            E0_product_average2 = E0_product_average2.astype(np.complex128)

        else:
            E0_atoms_average += E0_atoms
            E0_probe_average += E0_probe
            intensity_atoms_average += np.abs(E0_atoms)**2
            intensity_probe_average += np.abs(E0_probe)**2
            E0_product = E0_atoms * np.conj(E0_probe)
            E0_product_average += E0_product
            OD_average += np.log(np.abs(E0_probe)**2/np.abs(E0_atoms)**2)
            phase_average += np.angle(E0_atoms * np.conj(E0_probe))
            E0_product_crop = E0_product[0:ymin, :]
            ref = E0_product_crop.sum(axis=(0, 1), keepdims=True)
            E0_product_corrected = E0_product * np.exp(-1j * np.angle(ref))
            E0_product_average2 += E0_product_corrected

    E0_atoms_average /= len(shot_vector)
    E0_probe_average /= len(shot_vector)
    E0_product_average /= len(shot_vector)
    E0_product_average2 /= len(shot_vector)
    OD_average /= len(shot_vector)
    phase_average /= len(shot_vector)

    OD = np.log(np.abs(E0_probe_average)**2/np.abs(E0_atoms_average)**2)
    OD_average_2 = np.log(intensity_probe_average/intensity_atoms_average)
    phase1 = np.angle(E0_product_average)
    phase2 = np.angle(E0_product_average2)
    phase3 = np.angle(E0_atoms_average * np.conj(E0_probe_average))

    sigma = 2.0

    E0_atoms_average_smooth = scipy.ndimage.gaussian_filter(E0_atoms_average, sigma=sigma)
    E0_probe_average_smooth = scipy.ndimage.gaussian_filter(E0_probe_average, sigma=sigma)
    phase4 = np.angle(E0_atoms_average_smooth * np.conj(E0_probe_average_smooth))

    year = filefolder[-11:-7]
    month = filefolder[-6:-4]
    day = filefolder[-3:-1]

    folder_name = 'Data\\'+year+'\\'+year+'-'+month+'\\'+year+'-'+month+'-'+day 
    print(folder_name)
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    np.save(folder_name+'\\'+'OD-'+str(initial_shot)+'-'+str(final_shot)+'.npy', OD)
    np.save(folder_name+'\\'+'phase1-'+str(initial_shot)+'-'+str(final_shot)+'.npy', phase1)
    np.save(folder_name+'\\'+'phase2-'+str(initial_shot)+'-'+str(final_shot)+'.npy', phase2)
    np.save(folder_name+'\\'+'phase3-'+str(initial_shot)+'-'+str(final_shot)+'.npy', phase3)
    np.save(folder_name+'\\'+'phase4-'+str(initial_shot)+'-'+str(final_shot)+'.npy', phase4)
    np.save(folder_name+'\\'+'OD_average-'+str(initial_shot)+'-'+str(final_shot)+'.npy', OD_average)
    np.save(folder_name+'\\'+'OD_average_2-'+str(initial_shot)+'-'+str(final_shot)+'.npy', OD_average_2)
    np.save(folder_name+'\\'+'phase_average-'+str(initial_shot)+'-'+str(final_shot)+'.npy', phase_average)

    plt.figure(figsize=(18, 10))
    plt.subplot(2, 4, 1)
    plt.imshow(OD, cmap='viridis')
    plt.colorbar(label='Optical Density')
    plt.clim(0, 0.5)
    plt.title('Average Optical Density')
    plt.subplot(2, 4, 2)
    plt.imshow(phase1, cmap='twilight')
    plt.colorbar(label='Phase (radians)')
    plt.clim(-0.5, 0.5)
    plt.title('Average Phase')
    plt.subplot(2, 4, 3)
    plt.imshow(phase2, cmap='twilight')
    plt.colorbar(label='Phase (radians)')
    plt.clim(-0.5, 0.5)
    plt.title('Average Phase 2')
    plt.subplot(2, 4, 4)
    plt.imshow(phase3, cmap='twilight')
    plt.colorbar(label='Phase (radians)')
    plt.clim(-0.5, 0.5)
    plt.title('Average Phase 3')
    plt.subplot(2, 4, 5)
    plt.imshow(OD_average, cmap='viridis')
    plt.colorbar(label='Optical Density')
    plt.clim(0, 0.5)
    plt.title('Average Optical Density')
    plt.subplot(2, 4, 6)
    plt.imshow(OD_average_2, cmap='viridis')
    plt.colorbar(label='Optical Density')
    plt.clim(0, 0.5)
    plt.title('Average Optical Density 2')
    plt.subplot(2, 4, 7)
    plt.imshow(phase_average, cmap='twilight')
    plt.colorbar(label='Phase (radians)')
    plt.clim(-0.2, 0.2)
    plt.title('Phase Average')
    plt.subplot(2, 4, 8)
    plt.imshow(phase4, cmap='twilight')
    plt.colorbar(label='Phase (radians)')
    plt.clim(-1.0, 1.0)
    plt.title('Phase Average 4')
    plt.tight_layout()
    plt.show()


def main():

    # Uncomment the line below if you want to work witgh the camera live
    # field_from_image_live()


    # Uncomment the line below if you will work with images taken with the run manager sequence

    filefolder = 'C:\\Experiments\\Sr1 Data\\Data\\2026\\2026-12\\2026-12-16\\'
    initial_shot = 8871
    final_shot = 10260
    # xmin = 400
    # xmax = 1000
    # ymin = 300
    # ymax = 700

    xmin = 0
    xmax = 1280-1
    ymin = 0
    ymax = 960-1

    field_plot(initial_shot, final_shot, xmin, xmax, ymin, ymax, filefolder)




if __name__ == "__main__":
    main()