def norm_to_ref(x, y, box=(0, 0, 1536, 1024)):
    """Qwen-VL returns coordinates on a 0-1000 grid over the image it was shown.
    Map them into reference client coordinates of the crop `box` that was sent."""
    x0, y0, x1, y1 = box
    return (round(x0 + float(x) / 1000.0 * (x1 - x0)), round(y0 + float(y) / 1000.0 * (y1 - y0)))
