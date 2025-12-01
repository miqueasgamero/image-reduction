import cv2
import numpy as np
from datetime import datetime, timezone
from astropy.io import fits
import os
from pathlib import Path
import ccdproc as ccdp
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt

#!/usr/bin/env python3
"""
Register astronomy frames using astroalign.

Example:
    python3 register.py --prefix mix_ngc7793_r_

This will find files like:
    mix_ngc7793_r_*.fits
    mix_ngc7793_r_*.fit
    mix_ngc7793_r_*.fz

and write registered outputs next to them as:
    <basename>_registered.fits
"""

import argparse
import glob
import os
import sys
from datetime import datetime, timezone

import numpy as np
from astropy.io import fits
import astroalign as aa
from pathlib import Path

def sort_rgb(files):
    sorted_by_filter = {}
    order = ['r', 'g', 'b']
    i=0
    while len(sorted_by_filter) < 3: 
        for ccd, file_name in files.ccds(
                    OPT='TRUE',
                    ccd_kwargs={'unit': 'adu'},  
                    return_fname=True
                ):
            f = ccd.header['FILTERS']
            if order[i] in f:
                i += 1
                print(f'Filter is {f}')
                    
def find_files(science_files: ccdp.ImageFileCollection):
    """
    Return sorted list of files matching the prefix with common FITS extensions,
    excluding files with 'registered' in the filename. Searches inside search_path.
    """
    by_filter = {}
    to_process = science_files.files_filtered(OPT='TRUE') 
    for ccd, file_name in tqdm(
            science_files.ccds(
                OPT='TRUE',
                ccd_kwargs={'unit': 'adu'},  
                return_fname=True
            ),
            total=len(to_process),
            desc="Reducing science images",
            leave=True
        ):
        f = ccd.header['FILTERS']
        if f not in by_filter:
            full_path = str(Path(science_files.location) / file_name)
            by_filter[f] = [full_path]
        elif f in by_filter:
            full_path = str(Path(science_files.location) / file_name)
            by_filter[f].append(full_path)

    return by_filter

def load_fits_array(path: str):
    """
    Load primary image array from a FITS (including .fz). Returns (data, header, hdulist if open).
    Data is converted to float32; NaNs are preserved.
    """
    hdul = fits.open(path, memmap=True)
    # Prefer the first IMAGE HDU (skip tables if any)
    img_hdu = None
    for h in hdul:
        if isinstance(h, fits.ImageHDU) or isinstance(h, fits.PrimaryHDU):
            if h.data is not None:
                img_hdu = h
                break
    if img_hdu is None:
        hdul.close()
        raise ValueError(f"No image data found in {path}")
    data = img_hdu.data.astype(np.float32, copy=False)
    header = img_hdu.header.copy()
    return data, header, hdul

def save_registered(output_path: str, data: np.ndarray, header: fits.Header, rgb):
    """Save registered data into a single-image FITS with updated header."""
    h = header.copy()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hist_msg = f"Registered with astroalign on {now}"
    h.add_history(hist_msg)
    h.append(('REGIS', 'TRUE', 'Source of registration'))
    h.append(('ORIGIN', 'astroalign', 'Source of registration'))
    if rgb:
        h.append(('RGB', 'TRUE', 'Ready for RGB stacking'))
    # It's safest to write a new PrimaryHDU
    hdu = fits.PrimaryHDU(data=data, header=h)
    # Some stacks can get NaNs; tell FITS writer not to scale/quantize
    hdu.scale('float32')
    hdu.writeto(output_path, overwrite=True)
    return output_path

def make_output_name(reduced_path, input_path):
    """Return '<stem>_registered.fits' in the same directory."""
    base = os.path.basename(input_path)
    # Strip only the last extension (handles .fits, .fit, .fz)
    stem = base.split('.', 1)[0] if base.startswith('.') else os.path.splitext(base)[0]
    # return os.path.join(reduced_path, f"{stem}_registered.fits")
    return reduced_path /  f"{stem}_registered.fits"

def register_images(files, reduced_path, ref_index: int = 0, max_cp: int = None, min_matches: int = 3, sigma = 1.5, rgb=False):
    """
    Register all images that start with 'prefix'. The image at ref_index is the reference.
    Saves '<basename>_registered.fits' for each non-reference frame.
    """
    # Load reference
    ref_path = files[ref_index]
    ref_data, ref_header, ref_hdul = load_fits_array(ref_path)
    print("\033[92m----------------------------------------------------\033[0m")
    print(f"\nReference: \033[92m{ref_path}\033[0m")

    # Normalize reference (astroalign is robust, but normalization helps)
    ref = ref_data

    # Close the ref HDUList (data is now a numpy array)
    ref_hdul.close()

    # Process each target
    failures = 0
    for i, tgt_path in enumerate(files):
        if i == ref_index:

            # Still write a copy of reference with _registered for consistent outputs
            out_ref = make_output_name(reduced_path, tgt_path)
            if not os.path.exists(out_ref):
                save_registered(out_ref, ref, ref_header, rgb)
                print(f"Saved reference copy: {out_ref}")
            else:
                print(f"Exists, skipping reference copy: {out_ref}")
            continue

        print(f"\nRegistering: {tgt_path}")
        tgt_data, tgt_header, tgt_hdul = load_fits_array(tgt_path)
        tgt = tgt_data

        try:
            # Perform alignment (returns registered image and footprint mask)
            if max_cp is not None:
                registered, footprint = aa.register(tgt, ref, max_control_points = max_cp, detection_sigma=sigma, min_area=min_matches)
            else:
                registered, footprint = aa.register(tgt, ref, detection_sigma=sigma, min_area=min_matches)
        except aa.MaxIterError as e:
            print(f"\033[91m  FAILED: Max iterations reached for {tgt_path}: {e}\033[0m", file=sys.stderr)
            failures += 1
            tgt_hdul.close()
            continue
        
        tgt_hdul.close()

        out_path = make_output_name(reduced_path, tgt_path)
        save_registered(out_path, registered.astype(np.float32), tgt_header, rgb)
        print(f"  Saved: {out_path}")

    if failures:
        print(f"\nDone with {failures} failure(s).", file=sys.stderr)
        return 1
    else:
        print("\nDone.")
        return 0

# ---------- Helpers ----------

def _ecc_preprocess(img: np.ndarray, sigma: float | None) -> np.ndarray:
    """
    Prepare image for ECC:
    - float32, replace NaNs/Infs
    - robust normalize (median/MAD) to comparable contrast
    - optional gentle Gaussian blur
    - normalize to [0,1] for stability
    """
    arr = np.asarray(img, dtype=np.float32)
    # Replace non-finite with median (or 0 if needed)
    if not np.isfinite(arr).all():
        med = np.nanmedian(arr)
        med = med if np.isfinite(med) else 0.0
        arr[~np.isfinite(arr)] = med

    # Center & scale (robust)
    med = np.median(arr)
    arr -= med
    mad = np.median(np.abs(arr)) * 1.4826 # Using MAD to avoid outliers
    scale = mad if mad > 0 else (arr.std() if arr.std() > 0 else 1.0)
    arr /= scale

    # # Optional smoothing (helps ECC with noisy stars)
    if sigma and sigma > 0:
        k = max(3, int(round(sigma * 6)) | 1)  # odd kernel
        arr = cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)

    # Normalize dynamic range roughly to [0,1]
    p1, p99 = np.percentile(arr, [1, 99])
    if p99 > p1:
        arr = (arr - p1) / (p99 - p1)
    else:
        arr = cv2.normalize(arr, None, 0, 1, cv2.NORM_MINMAX)

    return arr.astype(np.float32, copy=False)


def _ecc_align(tgt: np.ndarray, ref: np.ndarray, *,
               motion: str = 'affine', iterations: int,
               epsilon: float, sigma: float):
    """
    Compute ECC transform from tgt -> ref and return registered image + warp matrix.
    If shapes differ, tgt is resized to ref's shape.
    """
    ref_p = _ecc_preprocess(ref, sigma)
    tgt_p = _ecc_preprocess(tgt, sigma)

    h, w = ref_p.shape
    if tgt_p.shape != ref_p.shape:
        print(f"\tWarning: Resizing target image!")
        # Resize target to reference size for ECC
        tgt_p = cv2.resize(tgt_p, (w, h), interpolation=cv2.INTER_LINEAR)
        tgt_for_warp = cv2.resize(tgt.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        tgt_for_warp = tgt.astype(np.float32)

    #====================================
    # ---- Build mask from reference ----
    mask = np.zeros_like(ref_p, dtype=np.uint8)
    thresh = np.mean(ref_p) + 1.20*np.std(ref_p)
    mask[ref_p > thresh] = 1
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(ref_p, cmap="gray", origin="lower")
    ax[0].set_title("Reference (preprocessed)")
    ax[1].imshow(mask, cmap="gray", origin="lower")
    ax[1].set_title("ECC mask")
    # plt.show()
    #====================================

    # Select motion model
    if motion == 'translation':
        warp_mode = cv2.MOTION_TRANSLATION
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    elif motion == 'euclidean':
        warp_mode = cv2.MOTION_EUCLIDEAN
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    elif motion == 'affine':
        warp_mode = cv2.MOTION_AFFINE
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    elif motion == 'homography':
        warp_mode = cv2.MOTION_HOMOGRAPHY
        warp_matrix = np.eye(3, 3, dtype=np.float32)
    else:
        raise ValueError("motion must be one of: 'translation', 'euclidean', 'affine', 'homography'")

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, epsilon)

    # Estimate transform
    cc, warp_matrix = cv2.findTransformECC(ref_p, tgt_p, warp_matrix, warp_mode, criteria)

    # Apply warp to the *original* target (float32), output has ref size
    if warp_mode == cv2.MOTION_HOMOGRAPHY:
        registered = cv2.warpPerspective(
            tgt_for_warp, warp_matrix, (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
    else:
        registered = cv2.warpAffine(
            tgt_for_warp, warp_matrix, (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

    return registered, warp_matrix

# ---------- Main entry (API-mirrors astroalign) ----------

def register_images_ecc(files, reduced_path, *,
                        ref_index: int = 2,
                        sigma: float = 0.8,              # Gaussian blur sigma for stability (0.8–1.5 is typical)
                        motion: str = 'affine',
                        iterations: int = 500000,
                        epsilon: float = 1e-9,
                        rgb: bool = False):
    """
    ECC-based registration that mirrors reg.register_images(...) usage.

    Parameters
    ----------
    files : list[str]
        List of FITS paths (all same field), already filtered by you (e.g., per band).
    reduced_path : Path-like
        Output directory (same as you pass today).
    ref_index : int
        Which file is the reference (kept as-is; we still write a *_registered copy).
    min_matches : int | None
        Ignored; present only to keep the call signature similar to astroalign.
    sigma : float
        Gaussian blur sigma (in pixels) used in ECC preprocessing to reduce noise.
    motion : str
        'translation' | 'euclidean' | 'affine' (default) | 'homography'.
    iterations : int
        ECC convergence threshold.
        Max ECC iterations.
    epsilon : float
    rgb : bool
        If True, tag header 'RGB=TRUE' (for your later filters).
    """
    reduced_path = Path(reduced_path)
    reduced_path.mkdir(parents=True, exist_ok=True)

    if len(files) == 1:
        print(f"Warning: Only one file available!")

    # Load reference
    ref_path = files[ref_index]
    ref_data, ref_header, ref_hdul = load_fits_array(ref_path)
    print("\033[92m----------------------------------------------------\033[0m")
    print(f"ECC reference: \033[92m{ref_path}\033[0m")
    ref_hdul.close()

    failures = 0
    for i, tgt_path in enumerate(files):
        out_path = make_output_name(reduced_path, tgt_path)  # same *_registered.fits suffix
        if i == ref_index:
            # Save a copy for consistency
            if not os.path.exists(out_path):
                h = ref_header.copy()
                now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                h.add_history(f"Registered (reference copy) ECC on {now}")
                h['REGIS']   = ('TRUE', 'Source of registration')
                h['ORIGIN']  = ('opencv-ecc', 'Source of registration')
                h['ECCMODE'] = (motion, 'ECC motion model')
                if rgb: h['RGB'] = ('TRUE', 'Ready for RGB stacking')
                fits.PrimaryHDU(data=ref_data.astype(np.float32), header=h).writeto(out_path, overwrite=True)
                print(f"Saved reference copy: {out_path}")
            else:
                print(f"Exists, skipping reference copy: {out_path}")
            continue

        print(f"\nECC registering: {tgt_path}")
        tgt_data, tgt_header, tgt_hdul = load_fits_array(tgt_path)

        try:
            registered, warp = _ecc_align(
                tgt_data, ref_data,
                motion=motion, iterations=iterations, epsilon=epsilon, sigma=sigma
            )
        except cv2.error as e:
            print(f"\033[91m  FAILED ECC (OpenCV) on {tgt_path}: {e}\033[0m", file=sys.stderr)
            failures += 1
            tgt_hdul.close()
            continue
        except Exception as e:
            print(f"\033[91m  FAILED ECC on {tgt_path}: {e}\033[0m", file=sys.stderr)
            failures += 1
            tgt_hdul.close()
            continue
        finally:
            tgt_hdul.close()

        # Save with ECC provenance
        h = tgt_header.copy()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        h.add_history(f"Registered with OpenCV ECC ({motion}) on {now}")
        h['REGIS']   = ('TRUE', 'Source of registration')
        h['ORIGIN']  = ('opencv-ecc', 'Source of registration')
        h['ECCMODE'] = (motion, 'ECC motion model')
        h['ECCNIT']  = (iterations, 'ECC max iterations')
        h['ECCEPS']  = (epsilon, 'ECC epsilon')
        if rgb:
            h['RGB'] = ('TRUE', 'Ready for RGB stacking')

        fits.PrimaryHDU(data=registered.astype(np.float32), header=h).writeto(out_path, overwrite=True)
        print(f"  Saved: {out_path}")

    if failures:
        print(f"\nDone with {failures} failure(s).", file=sys.stderr)
        return 1
    else:
        print("\nDone.")
        return 0

def main():
    parser = argparse.ArgumentParser(description="Register astronomy frames using astroalign.")
    parser.add_argument("-ref","--ref-index", type=int, default=0, help="Index of the reference image in the sorted file list (default: 0)")
    parser.add_argument("-min", "--min-matches", type=int, default=3, help="Minimum star matches required for alignment (default: 3; increase for crowded fields)")
    args = parser.parse_args()

    files = ['mix_ngc7793_r_0201_sort.fits', 'mix_ngc7793_r_0204_sort.fits', 'mix_ngc7793_r_0207_sort.fits']
    files = ['master_r', 'master_ov', 'master_b']
    files = ['mix_saturn_0294_r.fits']#, 'mix_saturn_0295_r.fits', 'mix_saturn_0296_r.fits', 'mix_saturn_0297_r.fits', 'mix_saturn_0298_r.fits']
             
             #
             #'mix_saturn_0293_ov.fits', 'mix_saturn_0294_r.fits', 'mix_saturn_0295_r.fits', 'mix_saturn_0296_r.fits']

    rc = register_images_ecc(files, './', ref_index=args.ref_index, motion='euclidean', iterations=50000, epsilon=1e-8)

    # register_images(files, reduced_path, ref_index: int = 0, min_matches: int = 3, sigma = 1.5, rgb=False)
    # rp = Path("./")
    # rc = register_images(files, reduced_path=rp, ref_index=args.ref_index)
    sys.exit(rc)


if __name__ == "__main__":
    main()
