from config import DRY_RUN


def stop_robot():
    print("[ROBOT] STOP")


def pick_and_place(position):
    if DRY_RUN:
        print(f"[DRY RUN] pick_and_place at {position}")
        return "DONE"
    raise NotImplementedError("Person 1: implement with LeRobot SO-101")


def apply_safe_correction(correction):
    if not correction["safe"]:
        stop_robot()
        return False
    print(f"[ROBOT] correction dx={correction['dx']} dy={correction['dy']}")
    return True