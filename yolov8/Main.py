import pydirectinput # used for additional keys like 'a w s d'
import subprocess
import sys
from Detect import detect_frames
from pathlib import Path
from threading import Event, Thread

pydirectinput.PAUSE = 0
movement_key = None

#change path to wherever Mario Level 1 master is stored
GAME_DIR = Path(
    r"C:\Users\chris\PycharmProjects\YOLOGameController\Mario-Level-1-master"
)


# function for mapping the detected frame to keybind though looking at each frame result
def run_vision():


    held_keys = set()

    for result in detect_frames():
        #if stop_event.is_set():
           # break

        #Return detected classes for each frame as long as confidence is above or equal to thresh
        detected_classes = {
            result.names[int(class_id)]
            for class_id, confidence in zip(result.boxes.cls, result.boxes.conf)
            if float(confidence) >= 0.25

        }
        #shows stream of detected classes
        print("Detected:", detected_classes, flush=True)

        #sets right and left as var to better control horizontal movements
        movement_keys = set()
        right = "3" in detected_classes or "like" in detected_classes
        left = "1" in detected_classes or "dislike" in detected_classes

        if right and not left:
            movement_keys.add("right")
        elif left and not right:
            movement_keys.add("left")

        if "6" in detected_classes or "peace" in detected_classes:
            movement_keys.add("a")  # jump
        if "8" in detected_classes or "stop" in detected_classes:
            movement_keys.add("s")  # shoot fireballs

        #held_keys that are not movement_keys get unpressed
        for key in held_keys - movement_keys:
            pydirectinput.keyUp(key)

        #movement keys not held down get pressed
        for key in movement_keys - held_keys:
            pydirectinput.keyDown(key)

        #update movement
        held_keys = movement_keys


def main():
    #create stop event
   # stop_event = Event()
    #launch the game running in tandem with Main.py
    game = subprocess.Popen(
        [sys.executable, str(GAME_DIR / "mario_level_1.py")],
        cwd=GAME_DIR,
    )
   #Process images during the game
    vision_thread = Thread(
        target=run_vision,
        #args=(stop_event,),
        daemon=True,
    )
    #start vision processing
    vision_thread.start()

    #wait for game to finish
    try:
        game.wait()

    #Ctrl+C stops game
    except KeyboardInterrupt:
         game.terminate()

    finally:
        #stop_event.set()
        # waits 2 seconds to close vision thread after game has closed
        vision_thread.join(timeout=2)
        # ensure game process has stopped
        if game.poll() is None:
            game.terminate()
            game.wait()

if __name__ == "__main__":
    main()
