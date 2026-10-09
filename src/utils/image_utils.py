from typing import List, Tuple,Optional,Union
import os
import cv2
import json
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.utils import make_grid, save_image



def save_reconstructed_grid(
    images, 
    do_normalize=False,
    save_dir="./reconstructed_temp", 
    filename="reconstructed_grid.png"
    ):
    """
    Save image tensor into grid image.
    Args:
        images (torch.Tensor): shape [B, 3, H, W], range from -1 to 1
        save_dir (str): save directory
        filename (str): save filename
        nrow (int): number of images in each row
    """
    os.makedirs(save_dir, exist_ok=True)

    if do_normalize:
        # mapping into [0,1]
        images = (images + 1) / 2
        images = images.clamp(0, 1)

    # make grid
    grid = make_grid(images, padding=2)

    # save image
    save_path = os.path.join(save_dir, filename)
    save_image(grid, save_path)
    print(f"✅ Reconstructed grid saved to: {save_path}")



def merge_grid_pil_images(
    pil_images:List[Image.Image],
    image_size:Tuple[int, int]=None,
    columns: int=None, 
    rows: int=None,
    paddings: Union[int, Tuple[int, int]]=0,
    padding_value: Tuple[int, int, int]=(255, 255, 255),
    save_path: str = None
    ) -> Image.Image:
    '''
    Merge a list of PIL images into a grid image.
    Args:
        pil_images (List[Image.Image]): List of PIL images to merge.
        image_size (Tuple[int, int], optional): Size to resize images to. If None, use the size of the first image. Defaults to None.
        columns (int, optional): Number of columns in the grid. If None, it will be calculated based on the number of images. Defaults to None.
        rows (int, optional): Number of rows in the grid. If None, it will be calculated based on the number of images. Defaults to None.
        paddings (Union[int, Tuple[int, int]], optional): Padding between images. If an int, it will be used for both horizontal and vertical padding. If a tuple, it should be (horizontal_padding, vertical_padding). Defaults to 0.
        padding_value (Tuple[int, int, int], optional): RGB value for the padding area. Defaults to (255, 255, 255).
        save_path (str, optional): Path to save the merged image. If None, the image will not be saved. Defaults to None.
    Returns:
        Image.Image: Merged grid image.

    Example:
        >>> from PIL import Image
        >>> from my_utils.image_utils import merge_grid_pil_images
        >>> images = [Image.open('image1.jpg'), Image.open('image2.jpg')]
        >>> merged_image = merge_grid_pil_images(images, image_size=(100, 100), columns=2, paddings=5, padding_value=(255, 255, 255))
        >>> merged_image.show()
        >>> merged_image.save('merged_image.jpg')
    '''
    
    image_count = len(pil_images)
    
    if image_size is not None:
        pil_images = [img.resize(image_size) for img in pil_images]
    else:
        # use the size of the first image
        image_size = pil_images[0].size
        pil_images = [img.resize(image_size) for img in pil_images]
    
    
    if columns is None and rows is None:
        columns = int(np.ceil(np.sqrt(image_count)))
        rows = int(np.ceil(image_count / columns))
    elif columns is None:
        columns = int(np.ceil(image_count / rows))
    elif rows is None:
        rows = int(np.ceil(image_count / columns))
    
    assert rows * columns >= image_count, "rows * columns must be great than or equal to the number of images"
    
    if isinstance(paddings, int):
        paddings = (paddings, paddings)
    assert len(paddings) == 2, "paddings must be an int or a tuple of two ints"
    
    merged_image = Image.new(
        'RGB',
        (columns * pil_images[0].width + paddings[0] * (columns - 1),
         rows * pil_images[0].height + paddings[1] * (rows - 1)),
        padding_value
        )

    for idx, img in enumerate(pil_images):
        if idx >= rows * columns:
            break
        x = (idx % columns) * (img.width + paddings[0])
        y = (idx // columns) * (img.height + paddings[1])
        merged_image.paste(img, (x, y))

    if save_path is not None:
        merged_image.save(save_path)


    return merged_image



def pil_images_to_mp4(
    frames: List[Image.Image],
    output_path: str = 'output.mp4',
    size: Optional[Tuple[int, int]] = None,
    fps: int = 16
    ):
    '''Create a video from a list of PIL images.
    Args:
        frames (List[Image.Image]): List of PIL images to include in the video.
        output_path (str): Path to save the output video file.
        size (Optional[Tuple[int, int]]): Size to resize the frames to. If None, use the original size. Defaults to None.
        fps (int): Frames per second for the output video. Defaults to 16.
    Raises:
        ValueError: If no frames are provided.
    '''
    
    
    if not frames:
        raise ValueError("No frames provided to create video.")
    
    if size is not None:
        if isintance(size, int):
            size = (size, size)
        elif not isinstance(size, tuple) or len(size) != 2:
            raise ValueError("Size must be an int or a tuple of two ints (width, height).")
        # Resize frames
        frames = [img.resize(size) for img in frames]
    
    
    # Get the size of the first frame
    width, height = frames[0].size

    # Initialize the video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for pil_img in frames:
        pil_img = pil_img.convert('RGB')
        frame = np.array(pil_img)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    out.release()
    

def mp4_to_pil_images(video_path):
    '''
    Convert a video file to a list of PIL images.
    Args:
        video_path (str): Path to the video file.
    Returns:
        List[Image.Image]: List of PIL images extracted from the video.
    Example:
        >>> pil_images = mp4_to_pil_images('video.mp4')
        >>> print(len(pil_images))  # Number of frames in the video
    '''
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    
    cap = cv2.VideoCapture(video_path)
    pil_images = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # OpenCV reads images in BGR format, we need to convert it to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create a PIL Image from the NumPy array
        img = Image.fromarray(frame_rgb)
        pil_images.append(img)

    cap.release()
    return pil_images


def groundingdino_image_preprocess(
    images: torch.Tensor,
    image_mean=[0.485, 0.456, 0.406],
    image_std=[0.229, 0.224, 0.225],
):
    """
    In case of using groundingdino processor for image preprocessing only.
    """

    # resize to 800x800
    images = F.interpolate(images, size=(800, 800), mode="bilinear", align_corners=False)
    
    # do normalize
    mean = torch.tensor(image_mean).view(1, -1, 1, 1).to(images.device, dtype=images.dtype)
    std = torch.tensor(image_std).view(1, -1, 1, 1).to(images.device, dtype=images.dtype)
    images = (images - mean) / std
    
    return images
    
    
    
    
    
    
