import sys
import jetson_inference as ji
import jetson_utils as ju

if len(sys.argv) < 2:
    print("Usage: python3 my-detection.py <img1> [img2 ...]")
    sys.exit(1)

net = ji.detectNet("ssd-mobilenet-v2", threshold=0.5)

for i, p in enumerate(sys.argv[1:], 1):
    img = ju.loadImage(p)
    dets = net.Detect(img)
    for d in dets:
        print(f"--ClassID:{d.ClassID}\n--Confidence:{d.Confidence:.3f}\n "
              f"--Left:{d.Left:.1f}\n--Top:{d.Top:.1f}\n--Right:{d.Right:.1f}\n--Bottom:{d.Bottom:.1f}\n"
              f"--Width:{d.Width:.1f}\n--Height:{d.Height:.1f}\n--Area:{d.Area:.0f}\n "
              f"--Center:({d.Center[0]:.1f},{d.Center[1]:.1f})\n")
    ju.saveImage(f"det_out_{i}.jpg", img)
