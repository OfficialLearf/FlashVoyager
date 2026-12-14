import io
import math
import random
import time
from inference_sdk import InferenceConfiguration, InferenceHTTPClient
import mss
from PIL import Image
import pyautogui


pyautogui.FAILSAFE = True


import os

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com/mako-daniel/workflows/metin2-gyilkossag-kove-detector",
    api_key=os.environ["ROBOFLOW_API_KEY"],
).configure(InferenceConfiguration(api_key_transport="header"))

WORKSPACE_NAME = "mako-daniel"
WORKFLOW_ID = "metin2-stone-flagging-1788858720044"



def bezier_point(p0, p1, p2, p3, t):

    u = 1.0 - t
    return (
        (u ** 3) * p0[0] + 3 * (u ** 2) * t * p1[0] + 3 * u * (t ** 2) * p2[0] + (t ** 3) * p3[0],
        (u ** 3) * p0[1] + 3 * (u ** 2) * t * p1[1] + 3 * u * (t ** 2) * p2[1] + (t ** 3) * p3[1],
    )


def ease_in_out(t):

    return 2 * t * t if t < 0.5 else 1 - math.pow(-2 * t + 2, 2) / 2


def human_move_and_click(target_x, target_y, target_width=0, target_height=0):

    start_x, start_y = pyautogui.position()


    if target_width > 0 and target_height > 0:
        offset_x = random.gauss(0, target_width / 6)
        offset_y = random.gauss(0, target_height / 6)
        dest_x = target_x + max(-target_width / 2.5, min(target_width / 2.5, offset_x))
        dest_y = target_y + max(-target_height / 2.5, min(target_height / 2.5, offset_y))
    else:
        dest_x, dest_y = target_x, target_y

    distance = math.hypot(dest_x - start_x, dest_y - start_y)
    deviation = max(25.0, distance * 0.22)


    ctrl1 = (
        start_x + (dest_x - start_x) * random.uniform(0.2, 0.4) + random.uniform(-deviation, deviation),
        start_y + (dest_y - start_y) * random.uniform(0.2, 0.4) + random.uniform(-deviation, deviation),
    )
    ctrl2 = (
        start_x + (dest_x - start_x) * random.uniform(0.6, 0.8) + random.uniform(-deviation, deviation),
        start_y + (dest_y - start_y) * random.uniform(0.6, 0.8) + random.uniform(-deviation, deviation),
    )


    steps = max(20, int(distance / 14))
    duration = random.uniform(0.35, 0.65) * (distance / 450) ** 0.5
    duration = max(0.18, min(duration, 0.95))
    step_delay = duration / steps


    for i in range(steps):
        t = ease_in_out(i / float(steps - 1))
        px, py = bezier_point((start_x, start_y), ctrl1, ctrl2, (dest_x, dest_y), t)

        # Sub-pixel muscular tremor
        px += random.gauss(0, 0.5)
        py += random.gauss(0, 0.5)

        pyautogui.moveTo(round(px), round(py))
        time.sleep(step_delay)


    time.sleep(random.uniform(0.03, 0.09))


    down_up_delay = max(0.045, min(random.lognormvariate(math.log(0.075), 0.2), 0.18))
    pyautogui.mouseDown()
    time.sleep(down_up_delay)
    pyautogui.mouseUp()



def capture_frame_in_memory():

    with mss.mss() as sct:
        monitor = sct.monitors[1]
        raw_screenshot = sct.grab(monitor)

        img = Image.frombytes("RGB", raw_screenshot.size, raw_screenshot.bgra, "raw", "BGRX")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)

        return buf.getvalue(), monitor["left"], monitor["top"]


def run_pipeline():
    print("Capturing frame and running inference...")
    image_bytes, screen_offset_x, screen_offset_y = capture_frame_in_memory()

    response = client.run_workflow(
        workspace_name=WORKSPACE_NAME,
        workflow_id=WORKFLOW_ID,
        images={"image": image_bytes},
        use_cache=False,
    )


    data = response[0] if isinstance(response, list) else response
    predictions = data.get("predictions", [])
    if isinstance(predictions, dict):
        predictions = predictions.get("predictions", [])

    if not predictions:
        print("No target detected.")
        return


    target = max(predictions, key=lambda p: p.get("confidence", 0.0))
    if target.get("confidence", 0.0) < 0.5:
        print(f"Candidate confidence below threshold ({target.get('confidence', 0):.2f}).")
        return


    abs_center_x = screen_offset_x + target["x"]
    abs_center_y = screen_offset_y + target["y"]
    box_w = target.get("width", 0)
    box_h = target.get("height", 0)

    print(f"Target located at ({abs_center_x:.1f}, {abs_center_y:.1f}). Executing human-like click...")
    human_move_and_click(
        target_x=abs_center_x,
        target_y=abs_center_y,
        target_width=box_w,
        target_height=box_h,
    )


if __name__ == "__main__":
    print("Starting in 3 seconds (switch to target window)...")
    time.sleep(3)
    run_pipeline()
