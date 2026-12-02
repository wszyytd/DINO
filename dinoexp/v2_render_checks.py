"""Pixel tests for CARLA v2. Unconfirmed pixels never enter an encoder mask."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def difference(a, b):
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("expected aligned RGB images")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("expected uint8 RGB")
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)


def visibility(full, empty, restored, empty_repeat, mask, cfg, *, source=None, stationary=None):
    """Same camera, fixed actors and weather. Compare both counterfactual captures."""
    if mask.shape != full.shape[:2] or mask.dtype != bool:
        raise ValueError("invalid instance mask")
    outside = ~mask
    if not mask.any() or outside.sum() < cfg["min_background_pixels"]:
        return np.zeros_like(mask), {"status": "inconclusive", "reason": "too few control pixels"}

    def differences(a, b, c, d, background):
        signal = np.minimum(difference(a, b), difference(c, d))
        noise = np.maximum(difference(a, c), difference(b, d))
        return (
            signal,
            noise,
            float(np.percentile(signal[background], 95)),
            float(np.percentile(noise[mask], 95)),
        )

    signal, noise, bg_drift, repeat_noise = differences(
        full, empty, restored, empty_repeat, outside
    )
    audit = {}
    support = mask
    if source is not None:
        # A near-time control certifies the vehicle, but the mask will be applied to
        # the published station RGB. Require contrast at that same original pixel.
        support = mask & (difference(source, empty) > cfg["delta_floor"])
        support &= difference(source, empty_repeat) > cfg["delta_floor"]
    if (
        cfg.get("noise_filter") == "box3_on_unstable_controls"
        and max(bg_drift, repeat_noise) > cfg["max_control_p95"]
    ):
        # Smoothing can spread a neighbour's contrast onto an unchanged banner pixel.
        # Require counterfactual contrast at the same original pixel as well.
        support = support & (signal > cfg["delta_floor"])
        audit.update(filter="box3", raw_background_p95=bg_drift, raw_repeat_p95=repeat_noise)
        images = (
            np.asarray(Image.fromarray(x).filter(ImageFilter.BoxBlur(1)))
            for x in (full, empty, restored, empty_repeat)
        )
        # The entire filter footprint must be background in a noise control.
        background = (
            np.asarray(Image.fromarray(outside.astype(np.uint8)).filter(ImageFilter.MinFilter(3)))
            > 0
        )
        if background.sum() < cfg["min_background_pixels"]:
            return np.zeros_like(mask), dict(
                status="inconclusive", reason="too few filtered control pixels", **audit
            )
        signal, noise, bg_drift, repeat_noise = differences(*images, background=background)
    threshold = max(cfg["delta_floor"], bg_drift + 2)
    confirmed = support & (noise <= cfg["max_control_p95"]) & (signal > noise + threshold)
    unknown = 1 - float(confirmed.sum() / mask.sum())
    stable = max(bg_drift, repeat_noise) <= cfg["max_control_p95"]
    if stationary is not None:
        # Use the same box filter for all three independent frame-level controls.
        # The per-pixel support above remains identical to the archived protocol.
        def quantile(a, b, percentile):
            pair = [np.asarray(Image.fromarray(im).filter(ImageFilter.BoxBlur(1))) for im in (a, b)]
            return float(np.percentile(difference(*pair)[mask], percentile))

        audit.update(
            static_p95=quantile(*stationary, 95),
            empty_p95=quantile(empty, empty_repeat, 95),
            restore_p85=quantile(full, restored, 85),
        )
        stable = max(bg_drift, audit["static_p95"], audit["empty_p95"], audit["restore_p85"]) <= 15
    status = "inconclusive"
    if stable:
        status = "rejected" if unknown > cfg["max_unconfirmed_fraction"] else "passed"
    return confirmed if stable else np.zeros_like(mask), dict(
        status=status,
        raw_pixels=int(mask.sum()),
        supported_pixels=int(confirmed.sum()),
        unconfirmed_fraction=unknown,
        background_p95=bg_drift,
        repeat_p95=repeat_noise,
        min_delta=threshold,
        **audit,
    )


def can_reuse_restored(audit):
    # Optical uncertainty alone does not imply that the actor failed to return.
    return audit.get("restore_iou", 0) >= 0.99 and not audit.get("reason")


def paint_response(samples, cfg):
    masks = [samples[k][1] for k in ("white", "white_repeat", "red", "blue")]
    overlap = np.logical_and.reduce(masks)
    n = int(overlap.sum())
    iou = n / max(1, int(np.logical_or.reduce(masks).sum()))
    result = dict(overlap_pixels=n, iou=iou, status="unverified")
    if n < cfg["min_overlap_pixels"] or iou < cfg["min_iou"]:
        return result

    def chroma(label, channel):
        rgb = samples[label][0][overlap].astype(float)
        return rgb[:, channel] - (rgb[:, (channel + 1) % 3] + rgb[:, (channel + 2) % 3]) / 2

    change = difference(samples["white"][0], samples["white_repeat"][0])
    control = float((change[overlap] > cfg["min_chroma_gain"]).mean())
    result["control_fraction"] = control
    if control > cfg["max_control_fraction"]:
        return result
    response = []
    for label, channel in (("red", 0), ("blue", 2)):
        gain = chroma(label, channel) - chroma("white", channel)
        ratio = float((gain > cfg["min_chroma_gain"]).mean())
        result[label + "_fraction"] = ratio
        response.append(ratio)
    if min(response) >= cfg["min_fraction"]:
        result["status"] = "verified"
    elif max(response) <= cfg["max_control_fraction"]:
        result["status"] = "no_measured_response"
    return result


def contact_sheet(path, tiles, width=260):
    """tiles = [(caption, RGB array / PIL image), ...]. Use ASCII for headless Linux."""
    cols = min(4, len(tiles))
    canvas = Image.new(
        "RGB", (cols * width, ((len(tiles) + cols - 1) // cols) * (width + 25)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    for i, (label, image) in enumerate(tiles):
        thumb = Image.fromarray(image) if isinstance(image, np.ndarray) else image.copy()
        thumb.thumbnail((width, width))
        x, y = i % cols * width, i // cols * (width + 25)
        canvas.paste(thumb.convert("RGB"), (x, y + 20))
        draw.text((x + 3, y + 2), label, fill="black")
    canvas.save(path)
