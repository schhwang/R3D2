from PIL import Image

def combine_images_side_by_side(
        image1: Image,
        image2: Image,
        spacing: int = 0
    ) -> Image:
    """
    Combine two PIL images side by side into a single image.
    
    Parameters:
    image1 (PIL.Image): First image to place on the left
    image2 (PIL.Image): Second image to place on the right
    spacing (int): Optional spacing between images in pixels
    
    Returns:
    PIL.Image: A new image with both input images side by side
    """
    # Get dimensions
    width1, height1 = image1.size
    width2, height2 = image2.size
    
    # Determine the size of the combined image
    combined_width = width1 + width2 + spacing
    combined_height = max(height1, height2)
    
    # Create a new blank image with appropriate size
    combined_image = Image.new('RGB', (combined_width, combined_height), color=(255, 255, 255))
    
    # Paste the first image on the left
    combined_image.paste(image1, (0, 0))
    
    # Paste the second image on the right (with spacing)
    combined_image.paste(image2, (width1 + spacing, 0))
    
    return combined_image
