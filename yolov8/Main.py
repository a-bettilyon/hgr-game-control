
import pydirectinput # used for additional keys like 'a w s d'
import subprocess
import sys
from Detect import detect_frames
from pathlib import Path
from threading import Event, Thread

#change path to wherever Mario Level 1 master is stored
GAME_DIR = Path(
    r"C:\Users\chris\PycharmProjects\YOLOGameController\Mario-Level-1-master"
)



# function for mapping the detected frame to keybind
def run_vision(stop_event):

    held_key=None
    movement_key=None

    for result in detect_frames():
        if stop_event.is_set():
            break

        detected_classes = {
            result.names[int(class_id)]
            for class_id in result.boxes.cls

        }

        print("Detected:", detected_classes, flush=True)

        if "peace" in detected_classes: # jump
            movement_key = 'a'
        elif "like" in detected_classes: #move right
            movement_key ='right'
        elif "dislike" in detected_classes: # move left
            movement_key ='left'
        elif "stop" in detected_classes: # move stop
            movement_key ='stop'
        else:
            movement_key =None

    #
        if movement_key != held_key: #control block which changes input with gesture
            if held_key is not None:
                pydirectinput.keyUp(held_key)
            if movement_key is not None:
                pydirectinput.keyDown(movement_key)
            held_key = movement_key




def main():
    #create stop event
    stop_event = Event()
    #launch the game running in tandem with Main.py
    game = subprocess.Popen(
        [sys.executable, str(GAME_DIR / "mario_level_1.py")],
        cwd=GAME_DIR,
    )
   #Process images during the game
    vision_thread = Thread(
        target=run_vision,
        args=(stop_event,),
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
    #waits 2 seconds to close vision thread after game has closed
    finally:
        stop_event.set()
        vision_thread.join(timeout=2)
        # ensure game process has stopped
        if game.poll() is None:
            game.terminate()
            game.wait()

if __name__ == "__main__":
    main()
