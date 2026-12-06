### CITATION
# Used google + claude to research methods and libraries that I am unifmailair with like skimage. Also used it for syntax help
###
import numpy as np
from PIL import Image
from skimage.measure import label
from skimage.filters import threshold_otsu
from scipy.ndimage import binary_fill_holes
from skimage.morphology import remove_small_objects, binary_closing, disk

def _as_image(image):
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        if image.dtype == bool or (image.size and image.min() >= 0 and image.max() <= 1):
            image = (image * 255).astype(np.uint8)
        return Image.fromarray(image)
    with Image.open(image) as loaded:
        return loaded.copy()

# load tumor mask as True/False (True = tumor), with specks under 20 pixels removed
def load_tumor_mask(mask_path):
    mask = np.array(_as_image(mask_path).convert("L")) > 127 #convert to grayscale and  if over 127 mark as tumor
    return remove_small_objects(mask, connectivity=2, min_size=20) #remove specks of under 20 pixels if not connected either diagonally, upwards, downwards, left or right

# keep only the biggest blob in a True/False image
def largest_component(binary):
    labeled, n = label(binary, connectivity=2, return_num=True)
    if n == 0:
        return binary                                # nothing to keep
    sizes = np.bincount(labeled.ravel())[1:]         # pixel count per blob (skip background)
    return labeled == (np.argmax(sizes) + 1)         # True only on the biggest blob

# build a solid True/False mask of the whole head from the MRI
def load_head_mask(image_path):
    img = np.array(_as_image(image_path).convert("L"))
    head = img > threshold_otsu(img) * 0.3           # low threshold: keep dim brain tissue, drop black background
    head = binary_closing(head, disk(5))             # close small gaps in the head outline
    head = binary_fill_holes(head)                   # fill the inside of the head
    return largest_component(head)                   # keep only the head, drop specks/lines

# METRIC 1: SIZE
def compute_size(tumor, head):
    tumor_area = tumor.sum()                              # number of tumor pixels
    head_area = head.sum()                                # number of head pixels

    if head_area > 0:
        tumor_to_head_ratio = tumor_area / head_area      # how much of the head is tumor
    else:
        tumor_to_head_ratio = np.nan                      # no head found -> can't compute

    return tumor_area, head_area, tumor_to_head_ratio


# METRIC 2: COUNT
def compute_count(tumor):
    blobs, number_of_blobs = label(tumor, connectivity=2, return_num=True)
    return number_of_blobs                                # number of separate tumor pieces


# METRIC 3: LOCATION
def compute_location(tumor):
    # no tumor left -> no location
    if tumor.sum() == 0:
        return np.nan, np.nan

    height, width = tumor.shape
    rows, columns = np.nonzero(tumor)                     # row and column of every tumor pixel

    center_x = columns.mean() / width                     # 0 = left edge, 1 = right edge
    center_y = rows.mean() / height                       # 0 = top edge,  1 = bottom edge
    return center_x, center_y


# ALL METRICS FOR ONE IMAGE
def extract_features(image_path, mask_path):
    tumor = load_tumor_mask(mask_path)
    head = load_head_mask(image_path)

    tumor_area, head_area, tumor_to_head_ratio = compute_size(tumor, head)
    tumor_blob_count = compute_count(tumor)
    tumor_center_x, tumor_center_y = compute_location(tumor)

    # put all the results in one dictionary (one row of the final table)
    results = {
        "tumor_area": tumor_area,
        "head_area": head_area,
        "tumor_to_head_ratio": tumor_to_head_ratio,
        "tumor_blob_count": tumor_blob_count,
        "tumor_center_x": tumor_center_x,
        "tumor_center_y": tumor_center_y,
    }
    return results



class GeometricProperties:
    load_tumor_mask = staticmethod(load_tumor_mask)
    largest_component = staticmethod(largest_component)
    load_head_mask = staticmethod(load_head_mask)
    compute_size = staticmethod(compute_size)
    compute_count = staticmethod(compute_count)
    compute_location = staticmethod(compute_location)
    extract_features = staticmethod(extract_features)

    def predict(self, image, mask):
        if _as_image(image).size != _as_image(mask).size:
            raise ValueError("Image and mask must use the same pixel grid.")
        return self.extract_features(image, mask)
