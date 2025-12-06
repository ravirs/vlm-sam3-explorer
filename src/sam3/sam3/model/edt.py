# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Triton kernel for euclidean distance transform (EDT)"""

import torch
import warnings

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    # warnings.warn("Triton not found. Using slower CPU/Torch fallback for EDT.")

def edt_triton(data: torch.Tensor):
    """
    Computes the Euclidean Distance Transform (EDT) of a batch of binary images.

    Args:
        data: A tensor of shape (B, H, W) representing a batch of binary images.

    Returns:
        A tensor of the same shape as data containing the EDT.
        It should be equivalent to a batched version of cv2.distanceTransform(input, cv2.DIST_L2, 0)
    """
    if HAS_TRITON and data.is_cuda:
        return _edt_triton_impl(data)
    else:
        return _edt_fallback(data)

def _edt_fallback(data: torch.Tensor):
    # Fallback using scipy.ndimage.distance_transform_edt
    # This is much slower but works on CPU/Mac
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    
    device = data.device
    data_np = data.cpu().numpy()
    output_np = np.zeros_like(data_np, dtype=np.float32)
    
    for i in range(data_np.shape[0]):
        # distance_transform_edt computes distance to background (0)
        # Input data: 0 is background? 
        # The triton code says: "L2 distance to the closest zero pixel"
        # So we want distance to 0.
        # scipy computes distance to non-zero. So we invert.
        # Wait, triton says: "input[i,k]==0 else +infinity"
        # So we want distance to nearest 0.
        
        # scipy.ndimage.distance_transform_edt:
        # "Calculates the exact euclidean distance transform of the input, by replacing each foreground (non-zero) element with its distance to the nearest background (zero) element."
        # So if we pass the data directly (where 0 is target), it should work?
        # Let's verify: "replacing each foreground (non-zero) element".
        # If we have 1s and 0s. 0s are background. 1s get distance to nearest 0.
        # This matches "distance to the closest zero pixel".
        
        # However, data might be boolean or float.
        # We need to ensure it's treated correctly.
        img = data_np[i]
        # Ensure it's binary for scipy if needed, but usually it takes any input where 0 is bg.
        dist = distance_transform_edt(img)
        output_np[i] = dist
        
    return torch.from_numpy(output_np).to(device)

if HAS_TRITON:
    @triton.jit
    def edt_kernel(inputs_ptr, outputs_ptr, v, z, height, width, horizontal: tl.constexpr):
        # This is a somewhat verbatim implementation of the efficient 1D EDT algorithm described above
        # It can be applied horizontally or vertically depending if we're doing the first or second stage.
        # It's parallelized across batch+row (or batch+col if horizontal=False)
        # TODO: perhaps the implementation can be revisited if/when local gather/scatter become available in triton
        batch_id = tl.program_id(axis=0)
        if horizontal:
            row_id = tl.program_id(axis=1)
            block_start = (batch_id * height * width) + row_id * width
            length = width
            stride = 1
        else:
            col_id = tl.program_id(axis=1)
            block_start = (batch_id * height * width) + col_id
            length = height
            stride = width
    
        # This will be the index of the right most parabola in the envelope ("the top of the stack")
        k = 0
        for q in range(1, length):
            # Read the function value at the current location. Note that we're doing a singular read, not very efficient
            cur_input = tl.load(inputs_ptr + block_start + (q * stride))
            # location of the parabola on top of the stack
            r = tl.load(v + block_start + (k * stride))
            # associated boundary
            z_k = tl.load(z + block_start + (k * stride))
            # value of the function at the parabola location
            previous_input = tl.load(inputs_ptr + block_start + (r * stride))
            # intersection between the two parabolas
            s = (cur_input - previous_input + q * q - r * r) / (q - r) / 2
    
            # we'll pop as many parabolas as required
            while s <= z_k and k - 1 >= 0:
                k = k - 1
                r = tl.load(v + block_start + (k * stride))
                z_k = tl.load(z + block_start + (k * stride))
                previous_input = tl.load(inputs_ptr + block_start + (r * stride))
                s = (cur_input - previous_input + q * q - r * r) / (q - r) / 2
    
            # Store the new one
            k = k + 1
            tl.store(v + block_start + (k * stride), q)
            tl.store(z + block_start + (k * stride), s)
            if k + 1 < length:
                tl.store(z + block_start + ((k + 1) * stride), 1e9)
    
        # Last step, we read the envelope to find the min in every location
        k = 0
        for q in range(length):
            while (
                k + 1 < length
                and tl.load(
                    z + block_start + ((k + 1) * stride), mask=(k + 1) < length, other=q
                )
                < q
            ):
                k += 1
            r = tl.load(v + block_start + (k * stride))
            d = q - r
            old_value = tl.load(inputs_ptr + block_start + (r * stride))
            tl.store(outputs_ptr + block_start + (q * stride), old_value + d * d)
    
    
    def _edt_triton_impl(data: torch.Tensor):
        assert data.dim() == 3
        assert data.is_cuda
        B, H, W = data.shape
        data = data.contiguous()
    
        # Allocate the "function" tensor. Implicitly the function is 0 if data[i,j]==0 else +infinity
        output = torch.where(data, 1e18, 0.0)
        assert output.is_contiguous()
    
        # Scratch tensors for the parabola stacks
        parabola_loc = torch.zeros(B, H, W, dtype=torch.uint32, device=data.device)
        parabola_inter = torch.empty(B, H, W, dtype=torch.float, device=data.device)
        parabola_inter[:, :, 0] = -1e18
        parabola_inter[:, :, 1] = 1e18
    
        # Grid size (number of blocks)
        grid = (B, H)
    
        # Launch initialization kernel
        edt_kernel[grid](
            output.clone(),
            output,
            parabola_loc,
            parabola_inter,
            H,
            W,
            horizontal=True,
        )
    
        # reset the parabola stacks
        parabola_loc.zero_()
        parabola_inter[:, :, 0] = -1e18
        parabola_inter[:, :, 1] = 1e18
    
        grid = (B, W)
        edt_kernel[grid](
            output.clone(),
            output,
            parabola_loc,
            parabola_inter,
            H,
            W,
            horizontal=False,
        )
        # don't forget to take sqrt at the end
        return output.sqrt()
