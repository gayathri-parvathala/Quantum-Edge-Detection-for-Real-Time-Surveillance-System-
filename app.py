import cv2
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT
from qiskit.quantum_info import Statevector

# ===============================================================
#  Quantum Data Preparation
# ===============================================================
def normalize_to_quantum_state(patch):
    """Normalize pixel intensities to unit L2 norm (quantum amplitude form)."""
    flat = patch.flatten().astype(np.float64)
    norm = np.linalg.norm(flat)
    if norm == 0:
        return flat
    return flat / norm  # corrected division

# ===============================================================
# Apply Hadamard + QFT on each patch
# ===============================================================
def apply_qft_to_patch(patch):
    """Apply Hadamard + QFT to a small patch using Qiskit simulation."""
    n_qubits = int(np.log2(patch.size))
    if 2 ** n_qubits != patch.size:
        raise ValueError("Patch size must be a power of 2 for QFT simulation")

    # 1 Normalize pixel block → quantum state vector
    state = normalize_to_quantum_state(patch)
    sv = Statevector(state)

    # 2 Create quantum circuit
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))  # Apply Hadamard superposition
    qc.append(QFT(n_qubits, do_swaps=True), range(n_qubits))  # Apply Quantum Fourier Transform

    # 3 Evolve the statevector through the circuit
    qft_sv = sv.evolve(qc)

    # 4 Convert back to classical magnitude for visualization
    transformed = np.abs(qft_sv.data)
    return transformed.reshape(patch.shape)

# ===============================================================
# Apply QFT across the entire image in patches
# ===============================================================
def quantum_qft_transform(gray):
    """Apply QFT in small 4×4 blocks across the image."""
    h, w = gray.shape
    block_size = 4  # 4x4 patch → 16 pixels → 4 qubits
    transformed = np.zeros_like(gray, dtype=np.float64)

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            patch = gray[y:y+block_size, x:x+block_size]
            if patch.shape != (block_size, block_size):
                continue  # Skip incomplete edges
            qft_patch = apply_qft_to_patch(patch)
            transformed[y:y+block_size, x:x+block_size] = qft_patch

    transformed = cv2.normalize(transformed, None, 0, 255, cv2.NORM_MINMAX)
    return transformed.astype(np.uint8)

# ===============================================================
# Automatic Image Enhancement
# ===============================================================
def measure_blur(image):
    """Measure blur using variance of Laplacian."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def enhance_image(image):
    """Automatically enhance image clarity and reduce noise."""
    blur_level = measure_blur(image)
    print(f"🔍 Detected blur level: {blur_level:.2f}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if blur_level < 150:
        print("Heavy blur detected → applying deblurring and denoising...")
        image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply CLAHE for local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Apply sharpening
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, sharpen_kernel)
    return enhanced

# ===============================================================
# Quantum Edge Detection (QFT-based)
# ===============================================================
def quantum_edge_detection_qft(image):
    """Quantum edge detection using Hadamard + QFT simulation on small patches."""
    print("⚛️ Applying Quantum Fourier Transform (QFT) on image patches...")

    # Handle both grayscale and color inputs
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    # 1 Quantum QFT Transformation
    qft_output = quantum_qft_transform(gray)

    # 2 Sobel Edge Detection
    sobelx = cv2.Sobel(qft_output, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(qft_output, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(sobelx, sobely)

    # 3 Normalize and Colorize
    edge_norm = cv2.normalize(edge_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored_edges = cv2.applyColorMap(edge_norm, cv2.COLORMAP_TURBO)

    # 4 Blend with original
    image_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image
    fused = cv2.addWeighted(image_bgr, 0.6, colored_edges, 0.7, 0)
    return fused

# ===============================================================
# MAIN EXECUTION
# ===============================================================
if __name__ == "__main__":
    print("\nQuantum Edge Detection (Hadamard + QFT) with Auto Enhancement Initialized")
    path = input("Enter image path (e.g. C:/Users/poojith/Downloads/img.jpg): ").strip()

    image = cv2.imread(path)
    if image is None:
        print("Error: Could not load image. Check the path and try again.")
        exit()

    # Step 1: Enhance image quality
    enhanced = enhance_image(image)

    # Step 2: Apply Quantum Edge Detection (Hadamard + QFT)
    result = quantum_edge_detection_qft(enhanced)

    # Step 3: Display results
    cv2.imshow("Original Image", image)
    cv2.imshow("Enhanced Image", enhanced)
    cv2.imshow("Quantum QFT Edge Detection", result)

    # ---------------------------
    # Combined Performance Charts (Two Graphs Side by Side)
    # ---------------------------
    blur_before = measure_blur(image)
    blur_after = measure_blur(enhanced)

    gray_original = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_qft = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

    mean_edge_original = np.mean(np.sqrt(cv2.Sobel(gray_original, cv2.CV_64F,1,0,ksize=3)**2 + 
                                         cv2.Sobel(gray_original, cv2.CV_64F,0,1,ksize=3)**2))
    mean_edge_qft = np.mean(np.sqrt(cv2.Sobel(gray_qft, cv2.CV_64F,1,0,ksize=3)**2 + 
                                    cv2.Sobel(gray_qft, cv2.CV_64F,0,1,ksize=3)**2))

    # Create side-by-side figure
    fig, axes = plt.subplots(1, 2, figsize=(12,5))

    # Graph 1: Blur vs Enhancement
    axes[0].bar(['Before Enhancement','After Enhancement'], [blur_before, blur_after], color=['red','green'])
    axes[0].set_ylabel('Variance of Laplacian (Blur Measure)')
    axes[0].set_title('Image Enhancement Performance')

    # Graph 2: Edge Detection Magnitude
    axes[1].bar(['Original Image','QFT Edge Detection'], [mean_edge_original, mean_edge_qft], color=['blue','orange'])
    axes[1].set_ylabel('Mean Edge Magnitude')
    axes[1].set_title('Quantum Edge Detection Performance')

    plt.tight_layout()
    plt.show()

    print("✅ Done! Press any key to close image windows.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
