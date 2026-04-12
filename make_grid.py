import torch
import torch.nn.functional as F
import logging


class MakeGridFromBatch:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "images": ("IMAGE",),
            "grid_width": ("INT", {"default": 3, "min": 1, "max": 255, "step": 1}),
            "grid_height": ("INT", {"default": 3, "min": 1, "max": 255, "step": 1}),
            "square_grid": ("BOOLEAN", {"default": False}),
            "max_resolution": ("INT", {"default": 4096, "min": 64, "max": 16384, "step": 1}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "make_grid"
    CATEGORY = "Gasdyueer/image"
    DESCRIPTION = """
Arranges images from a batch into a grid with specified columns and rows.
When square_grid is enabled, grid_height is overridden by grid_width to form a square grid.
Images beyond the grid capacity are truncated; empty cells are filled with black.
"""

    def make_grid(self, images, grid_width, grid_height, square_grid, max_resolution):
        if square_grid:
            grid_height = grid_width

        batch_size, height, width, channels = images.shape
        total_cells = grid_width * grid_height

        logging.info(
            f"MakeGridFromBatch: batch={batch_size}, grid={grid_width}x{grid_height}, "
            f"image_size={width}x{height}, max_res={max_resolution}"
        )

        # Calculate grid pixel dimensions before scaling
        grid_pixel_h = grid_height * height
        grid_pixel_w = grid_width * width

        # Scale factor to keep grid within max_resolution
        scale_factor = min(max_resolution / grid_pixel_h, max_resolution / grid_pixel_w, 1.0)

        # Apply scale to single cell dimensions
        scaled_h = height * scale_factor
        scaled_w = width * scale_factor

        # Round to nearest multiple of 8
        cell_h = max(1, int(round(scaled_h / 8) * 8))
        cell_w = max(1, int(round(scaled_w / 8) * 8))

        # Adjust rounding if off by more than 4 pixels
        if abs(scaled_h - cell_h) > 4:
            cell_h = max(1, int(round((scaled_h + 4) / 8) * 8))
        if abs(scaled_w - cell_w) > 4:
            cell_w = max(1, int(round((scaled_w + 4) / 8) * 8))

        logging.info(
            f"MakeGridFromBatch: scale={scale_factor:.3f}, cell_size={cell_w}x{cell_h}"
        )

        # Build the grid
        grid = torch.zeros((grid_height * cell_h, grid_width * cell_w, channels), dtype=images.dtype)

        for idx in range(min(batch_size, total_cells)):
            image = images[idx]
            resized = F.interpolate(
                image.unsqueeze(0).permute(0, 3, 1, 2),
                size=(cell_h, cell_w),
                mode="bilinear",
            ).squeeze().permute(1, 2, 0)
            row = idx // grid_width
            col = idx % grid_width
            grid[row * cell_h:(row + 1) * cell_h, col * cell_w:(col + 1) * cell_w, :] = resized

        return (grid.unsqueeze(0),)


NODE_CLASS_MAPPINGS = {"MakeGridFromBatch": MakeGridFromBatch}
NODE_DISPLAY_NAME_MAPPINGS = {"MakeGridFromBatch": "Make Grid From Batch"}
NODE_DESCRIPTION = "将批量图像排列成网格"
