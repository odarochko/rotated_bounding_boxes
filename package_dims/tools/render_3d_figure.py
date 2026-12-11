"""Draw the detected package as a projected 3D cuboid with its measured L x W x H."""
import json, sys
from pathlib import Path

import numpy as np, cv2

ROOT = str(Path(__file__).resolve().parents[1])
RUN = f"{ROOT}/predictions/real_eval_v567tta_opt2"
SHARD = f"{ROOT}/datasets/REAL_CAM_000CDF0AD90F/shard_00000000"

GREEN, DIM, VERT = (90, 255, 120), (160, 190, 90), (255, 210, 60)


def panel(frame):
    meta = json.load(open(f"{SHARD}/{frame}.json"))
    res = json.load(open(f"{RUN}/results.json"))[frame]
    K, pose, gt = meta["camera_intrinsics"], meta["camera_pose"], meta["ground_truth"]
    d = res["detections"][res["package_index"]]
    fx, fy, cx, cy, hcam = K["fx"], K["fy"], K["cx"], K["cy"], pose["height_m"]
    L, W, H = d["L_meas_cm"], d["W_meas_cm"], d["H_meas_cm"]

    top = np.array(d["box_2d_px"], float)                      # detected top face, px
    z_top = hcam - H / 100.0
    XY = np.c_[(top[:, 0] - cx) / fx, (top[:, 1] - cy) / fy] * z_top   # metres, camera frame
    bot = np.c_[XY[:, 0] / hcam * fx + cx, XY[:, 1] / hcam * fy + cy]  # same footprint on the floor

    im = cv2.cvtColor(cv2.imread(f"{SHARD}/{frame}.gray.png", cv2.IMREAD_GRAYSCALE)[:1024], cv2.COLOR_GRAY2BGR)
    im = cv2.convertScaleAbs(im, alpha=1.35, beta=18)          # the frames are dark

    ov = im.copy()
    cv2.fillPoly(ov, [np.int32(top)], (60, 150, 60))
    im = cv2.addWeighted(ov, 0.22, im, 0.78, 0)
    cv2.polylines(im, [np.int32(bot)], True, DIM, 2, cv2.LINE_AA)
    for i in range(4):
        cv2.line(im, tuple(np.int32(bot[i])), tuple(np.int32(top[i])), VERT, 2, cv2.LINE_AA)
    cv2.polylines(im, [np.int32(top)], True, GREEN, 3, cv2.LINE_AA)

    def tag(p, text, col, scale=0.85):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        x, y = int(p[0] - tw / 2), int(p[1] + th / 2)
        cv2.rectangle(im, (x - 8, y - th - 8), (x + tw + 8, y + 10), (25, 25, 25), -1)
        cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, col, 2, cv2.LINE_AA)

    e = [np.linalg.norm(top[i] - top[(i + 1) % 4]) for i in range(4)]
    long_i = int(np.argmax([e[0] + e[2], e[1] + e[3]]))        # 0: edges 0-1/2-3 are the long ones
    c = top.mean(0)
    for i in range(4):
        mid = (top[i] + top[(i + 1) % 4]) / 2
        if (i % 2) != long_i:
            continue
        tag(mid + (mid - c) * 0.22, f"L {L:.0f} cm", GREEN)
        break
    for i in range(4):
        mid = (top[i] + top[(i + 1) % 4]) / 2
        if (i % 2) == long_i:
            continue
        tag(mid + (mid - c) * 0.28, f"W {W:.0f} cm", GREEN)
        break
    k = int(np.argmax([np.linalg.norm(bot[i] - top[i]) for i in range(4)]))
    tag((bot[k] + top[k]) / 2, f"H {H:.0f} cm", VERT)

    x0, y0 = np.floor(np.minimum(top.min(0), bot.min(0))).astype(int)
    x1, y1 = np.ceil(np.maximum(top.max(0), bot.max(0))).astype(int)
    m = 120
    x0, y0 = max(x0 - m, 0), max(y0 - m, 0)
    x1, y1 = min(x1 + m, im.shape[1]), min(y1 + m, im.shape[0])
    im = im[y0:y1, x0:x1]

    head = [f"package {gt['package']}:  measured  L {L:.0f} x W {W:.0f} x H {H:.0f} cm",
            f"tape measure:  L {100 * gt['L_m']:.0f} x W {100 * gt['W_m']:.0f} x H {100 * gt['H_m']:.0f} cm"]
    bar = np.full((78, im.shape[1], 3), 20, np.uint8)
    for j, t in enumerate(head):
        cv2.putText(bar, t, (16, 32 + 32 * j), cv2.FONT_HERSHEY_DUPLEX, 0.7 if j else 0.78,
                    (255, 255, 255) if j == 0 else (175, 175, 175), 2 if j == 0 else 1, cv2.LINE_AA)
    return np.vstack([bar, im])


if __name__ == "__main__":
    frames = sys.argv[1:-1]
    out = sys.argv[-1]
    ps = [panel(f) for f in frames]
    h = max(p.shape[0] for p in ps)
    ps = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=(20, 20, 20)) for p in ps]
    cv2.imwrite(out, np.hstack(ps), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(out, np.hstack(ps).shape)
