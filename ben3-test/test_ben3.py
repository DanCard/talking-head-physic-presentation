import time
from ben3 import BEN3

print("Loading PramaLLC/BEN3 on CPU...")
t0 = time.time()
model = BEN3.from_pretrained("PramaLLC/BEN3", device="cpu")
print(f"Model loaded in {time.time() - t0:.2f}s")

print("Running segment_video on test_webcam.mp4...")
t1 = time.time()
model.segment_video(
    "test_webcam.mp4",
    output_path="test_webcam_nobg.mp4",
    batch=4,
    rgb_value=(0, 255, 0),
)
print(f"Video processed in {time.time() - t1:.2f}s -> test_webcam_nobg.mp4")
