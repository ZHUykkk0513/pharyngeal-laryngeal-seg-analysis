import cv2
import numpy as np
import os
from pathlib import Path
import logging

# -------------------------- Log Configuration (for debugging and result tracing) --------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('frame_filter.log', encoding='utf-8'),  # Log file
        logging.StreamHandler()  # Console output
    ]
)
logger = logging.getLogger(__name__)


# -------------------------- Core Functionality --------------------------
def calculate_laplacian_variance(image):
    """
    Calculate Laplacian gradient variance of an image (core indicator for blur detection)
    Args:
        image: Input grayscale image (np.array), single-channel 8-bit grayscale image
    Returns:
        float: Variance of Laplacian gradient (smaller value means more blurred image)
    Raises:
        ValueError: Raised when input image is not a single-channel grayscale image
    """
    if len(image.shape) != 2:
        raise ValueError("Input image must be a single-channel grayscale image!")

    # Laplacian operator (second derivative) to calculate image gradient, CV_64F preserves floating-point precision
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    # Calculate gradient variance
    variance = np.var(laplacian)
    return variance


def analyze_gray_histogram(image):
    """
    Analyze grayscale histogram to calculate average grayscale and highlight pixel ratio
    Args:
        image: Input grayscale image (np.array), single-channel 8-bit grayscale image
    Returns:
        avg_gray: Average grayscale value (float), range 0-255
        highlight_ratio: Highlight pixel ratio (pixels with grayscale > 200 / total pixels) (float), range 0-1
    """
    # Calculate grayscale histogram (256 bins for 0-255)
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    hist = hist.flatten()  # Flatten to 1D array for easy calculation

    # Calculate average grayscale
    total_pixels = image.size
    avg_gray = np.sum(np.arange(256) * hist) / total_pixels

    # Calculate highlight pixel (grayscale > 200) ratio
    highlight_pixels = np.sum(hist[201:])  # 201-255 is highlight range
    highlight_ratio = highlight_pixels / total_pixels

    return round(avg_gray, 2), round(highlight_ratio, 4)


def filter_single_frame(image,
                        blur_thresh=100,
                        dark_thresh=50,
                        overexpose_gray_thresh=200,
                        overexpose_ratio_thresh=0.1):
    """
    Single frame filtering: Remove blurred frames, dark frames, and locally overexposed frames
    Args:
        image: Input image (np.array), supports BGR color image (OpenCV default) or grayscale image
        blur_thresh: Blur judgment threshold (frame is blurred if Laplacian variance < this value), default 100
        dark_thresh: Dark frame judgment threshold (frame is dark if average grayscale < this value), default 50
        overexpose_gray_thresh: Overexposure grayscale threshold, default 200
        overexpose_ratio_thresh: Overexposure ratio threshold, default 0.1 (10%)
    Returns:
        is_valid: Whether the frame is valid (bool)
        reason: Reason for removal (empty string means valid) (str)
        metrics: Key frame metrics (variance, average grayscale, highlight ratio) (dict)
    """
    # 1. Convert to grayscale uniformly
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 2:
        gray = image.copy()
    else:
        raise ValueError(f"Unsupported image dimension: {image.shape}, only 2D (grayscale) or 3D (color) are supported")

    # 2. Blur detection
    laplacian_var = round(calculate_laplacian_variance(gray), 2)
    if laplacian_var < blur_thresh:
        reason = f"Blurred frame (Laplacian variance={laplacian_var}<{blur_thresh})"
        logger.warning(reason)
        return False, reason, {"laplacian_var": laplacian_var, "avg_gray": None, "highlight_ratio": None}

    # 3. Brightness and overexposure detection
    avg_gray, highlight_ratio = analyze_gray_histogram(gray)

    # 3.1 Dark frame detection
    if avg_gray < dark_thresh:
        reason = f"Dark frame (Average grayscale={avg_gray}<{dark_thresh})"
        logger.warning(reason)
        return False, reason, {"laplacian_var": laplacian_var, "avg_gray": avg_gray, "highlight_ratio": highlight_ratio}

    # 3.2 Local overexposure detection
    if avg_gray > overexpose_gray_thresh and highlight_ratio > overexpose_ratio_thresh:
        reason = f"Locally overexposed frame (Average grayscale={avg_gray}>{overexpose_gray_thresh}, Highlight ratio={highlight_ratio * 100:.2f}%>{overexpose_ratio_thresh * 100}%)"
        logger.warning(reason)
        return False, reason, {"laplacian_var": laplacian_var, "avg_gray": avg_gray, "highlight_ratio": highlight_ratio}

    # 4. Valid frame
    logger.info(
        f"Valid frame (Laplacian variance={laplacian_var}, Average grayscale={avg_gray}, Highlight ratio={highlight_ratio * 100:.2f}%)")
    return True, "", {"laplacian_var": laplacian_var, "avg_gray": avg_gray, "highlight_ratio": highlight_ratio}


def batch_filter_frames(input_dir,
                        output_dir,
                        ext_list=['jpg', 'png', 'jpeg', 'bmp'],
                        blur_thresh=100,
                        dark_thresh=50,
                        overexpose_gray_thresh=200,
                        overexpose_ratio_thresh=0.1):
    """
    Batch filter image frames, save valid frames to output directory, and generate filter report
    Args:
        input_dir: Input image directory (str/Path)
        output_dir: Output directory for valid frames (str/Path)
        ext_list: List of supported image formats, default ['jpg', 'png', 'jpeg', 'bmp']
        blur_thresh: Blur judgment threshold, default 100
        dark_thresh: Dark frame judgment threshold, default 50
        overexpose_gray_thresh: Overexposure grayscale threshold, default 200
        overexpose_ratio_thresh: Overexposure ratio threshold, default 0.1
    Returns:
        filter_summary: Filter statistics result (dict)
    """
    # Path processing
    input_path = Path(input_dir).resolve()
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True,
                      exist_ok=True)  # Automatically create output directory (including parent directories)

    # Initialize statistical indicators
    stats = {
        "total_frames": 0,
        "valid_frames": 0,
        "invalid_frames": 0,
        "blur_frames": 0,
        "dark_frames": 0,
        "overexpose_frames": 0,
        "unread_frames": 0,
        "valid_frame_list": [],
        "invalid_frame_list": []
    }

    # Traverse all image files
    logger.info(f"Start batch filtering, input directory: {input_path}, output directory: {output_path}")
    for ext in ext_list:
        for img_file in input_path.glob(f'*.{ext.lower()}'):
            stats["total_frames"] += 1
            file_name = img_file.name

            # Read image (ignore corrupted files)
            try:
                image = cv2.imread(str(img_file))
                if image is None:
                    logger.error(f"Failed to read image: {file_name} (corrupted file/unsupported format)")
                    stats["unread_frames"] += 1
                    stats["invalid_frame_list"].append(
                        {"file": file_name, "reason": "Corrupted file/Unsupported format"})
                    continue
            except Exception as e:
                logger.error(f"Failed to read image {file_name}: {str(e)}")
                stats["unread_frames"] += 1
                stats["invalid_frame_list"].append({"file": file_name, "reason": f"Read failed: {str(e)}"})
                continue

            # Single frame filtering
            try:
                is_valid, reason, _ = filter_single_frame(
                    image, blur_thresh, dark_thresh, overexpose_gray_thresh, overexpose_ratio_thresh
                )
            except Exception as e:
                logger.error(f"Failed to filter image {file_name}: {str(e)}")
                stats["invalid_frames"] += 1
                stats["invalid_frame_list"].append({"file": file_name, "reason": f"Filter failed: {str(e)}"})
                continue

            # Process filter results
            if is_valid:
                # Save valid frame
                output_file = output_path / file_name
                cv2.imwrite(str(output_file), image)
                stats["valid_frames"] += 1
                stats["valid_frame_list"].append(file_name)
            else:
                stats["invalid_frames"] += 1
                stats["invalid_frame_list"].append({"file": file_name, "reason": reason})
                # Count removal types
                if "Blurred frame" in reason:
                    stats["blur_frames"] += 1
                elif "Dark frame" in reason:
                    stats["dark_frames"] += 1
                elif "Locally overexposed frame" in reason:
                    stats["overexpose_frames"] += 1

    # Generate final statistical report
    filter_summary = {
        "Total Frames": stats["total_frames"],
        "Valid Frames": stats["valid_frames"],
        "Invalid Frames": stats["invalid_frames"],
        "Blurred Frames Count": stats["blur_frames"],
        "Dark Frames Count": stats["dark_frames"],
        "Locally Overexposed Frames Count": stats["overexpose_frames"],
        "Unreadable Frames Count": stats["unread_frames"],
        "Valid Rate": f"{stats['valid_frames'] / stats['total_frames'] * 100:.2f}%" if stats[
                                                                                           "total_frames"] > 0 else "0.00%",
        "Valid Frame List": stats["valid_frame_list"],
        "Invalid Frame Details": stats["invalid_frame_list"]
    }

    # Print and record statistical report
    logger.info("\n=== Image Frame Filter Report ===")
    for key, value in filter_summary.items():
        if key not in ["Valid Frame List", "Invalid Frame Details"]:
            logger.info(f"{key}: {value}")

    return filter_summary


# -------------------------- Main Function (Example Execution) --------------------------
if __name__ == "__main__":
    # Configuration parameters (modify according to actual needs)
    INPUT_DIRECTORY = r"D:\medical_images\raw_frames"  # Raw image directory
    OUTPUT_DIRECTORY = r"D:\medical_images\filtered_frames"  # Filtered image directory

    # Execute batch filtering
    try:
        summary = batch_filter_frames(
            input_dir=INPUT_DIRECTORY,
            output_dir=OUTPUT_DIRECTORY,
            blur_thresh=100,
            dark_thresh=50,
            overexpose_gray_thresh=200,
            overexpose_ratio_thresh=0.1
        )

        # Print final results to console
        print("\n=== Final Filter Results ===")
        for k, v in summary.items():
            if isinstance(v, (int, float, str)):
                print(f"{k}: {v}")
    except Exception as e:
        logger.error(f"Batch filtering execution failed: {str(e)}")
        print(f"Execution failed: {str(e)}")