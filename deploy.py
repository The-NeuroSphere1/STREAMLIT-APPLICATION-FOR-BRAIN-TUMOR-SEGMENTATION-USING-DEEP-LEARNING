
import os
import numpy as np
import nibabel as nib
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
 
# Function to preprocess a new NIfTI file


def preprocess_npy(file_path, patch_size=(96, 96, 96)):
    # Load the preprocessed 4-channel image
    image = np.load(file_path).astype(np.float32)

    # Check that the input has 4 channels
    if image.ndim != 4 or image.shape[-1] != 4:
        raise ValueError(
            f"Expected image shape (H, W, D, 4), but got {image.shape}"
        )

    # Center crop to 96 × 96 × 96
    start_x = (image.shape[0] - patch_size[0]) // 2
    start_y = (image.shape[1] - patch_size[1]) // 2
    start_z = (image.shape[2] - patch_size[2]) // 2

    image = image[
        start_x:start_x + patch_size[0],
        start_y:start_y + patch_size[1],
        start_z:start_z + patch_size[2],
        :
    ]

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return image

# TEST INPUT
image_path = r"C:\BT Segmentation\glioma\images\image_0.npy"

image = preprocess_npy(image_path)

print("Input shape:", image.shape)

# Function to run segmentation and save results
def run_segmentation(model, input_file, output_folder):
    # Preprocess the input file
    input_image = preprocess_npy(input_file)
  
    # Run segmentation
    prediction = model.predict(input_image)
    prediction_argmax = np.argmax(prediction, axis=4)[0, :, :, :]
  
    # Save the segmentation result
    output_file = os.path.join(output_folder), os.path.basename(input_file).replace('.nii.gz', '_segmentation.nii.gz')
    prediction_argmax = prediction_argmax.astype(np.uint8); nib.save(nib.Nifti1Image(prediction_argmax, np.eye(4)), output_file)
    print(f"Segmentation saved to {output_file}")
 

# Load the trained model
my_model = tf.keras.models.load_model(
    "saved_model/3D_unet_100_epochs_2_batch_patch_training.keras",
    compile=False
)


input_file = r"C:\BT Segmentation\glioma\images\image_0.npy"

output_folder = r"C:\BT Segmentation\output"

run_segmentation(my_model, input_file, output_folder)