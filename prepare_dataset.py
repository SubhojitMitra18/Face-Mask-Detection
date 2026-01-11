import os   # file and folder handling
import cv2  # image reading and cropping
import xml.etree.ElementTree as ET    # xml file reading

# Directory structure variables
BASE_DIR = "face-mask-detection"   
IMAGE_DIR = os.path.join(BASE_DIR, "images")
ANNOT_DIR = os.path.join(BASE_DIR, "annotations")
OUTPUT_DIR = "dataset"

# types of images
VALID_CLASSES = ["with_mask", "without_mask"]

# make the folders with typenames
for cls in VALID_CLASSES:
    os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)


print("[INFO] Preparing dataset...")
count = 0

# Loops through all xml files
for xml_file in os.listdir(ANNOT_DIR):
    if not xml_file.endswith('.xml'):
        continue
    
    xml_path = os.path.join(ANNOT_DIR, xml_file)
    tree = ET.parse(xml_path)   # Used ElementTree to parse XML
    root = tree.getroot()
    
    # read the image file corressponding to the XML
    # 
    filename = root.find('filename').text
    image_path = os.path.join(IMAGE_DIR, filename)

    image = cv2.imread(image_path)
    # skip if image is not found
    if image is None:
        continue

    height, width, _ = image.shape
    # Loops through the objects in XML
    # object(face), each XML has multiple faces
    # if we get a xml that has no objects of type wm or wom
    for obj in root.findall('object'):
        label = obj.find('name').text   # with_mask/ without_mask
        # if we get a xml that has no objects of type wm or wom
        if label not in VALID_CLASSES:
            continue
        
        # bndbox: gets the bounding coordinates
        # 
        bndbox = obj.find('bndbox')
        xmin = max(0, int(bndbox.find('xmin').text))
        ymin = max(0, int(bndbox.find('ymin').text))
        xmax = min(width, int(bndbox.find('xmax').text))
        ymax = min(height, int(bndbox.find('ymax').text))
        
        # crop the face
        face = image[ymin:ymax, xmin:xmax]
        if face.size == 0: # skip if the face is not there
            continue
        
        save_name = f"{label}_{count}.jpg"   # with_mask1.jpg
        save_path = os.path.join(OUTPUT_DIR, label, save_name)   # with_mask---> with_mask1.jpg
        cv2.imwrite(save_path, face)
        count += 1

print(f"[SUCCESS] Dataset prepared with {count} face images")
